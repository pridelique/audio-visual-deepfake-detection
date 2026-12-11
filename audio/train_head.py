"""Train heads on frozen XLS-R features and score test sets.

Heads are trained on ASVspoof 2019 LA train. Every choice (layer, epoch,
threshold) is made on the --val set, never on a test set:
  lr  - logistic regression on one layer; the layer is picked by val EER
  mlp - learned softmax weighting over all layers + small MLP

The default val set is asvspoof19_la_heldout: LA eval clips with attacks unseen
in training. LA dev shares train's attacks and saturates at ~0% EER, so it
cannot tell heads apart (see audio/manifests.py).

    python -m audio.train_head --feats /tmp/feats --head mlp --seed 0 \
        --run runs/xlsr_mlp_s0 --score itw

Writes <run>/scores_<set>.csv (id,label,score; higher = more fake) and
<run>/meta.json with the val EER and the val-EER threshold to pass to eval.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audio.ssl_features import iter_shards, load_all, shard_layers
from common.metrics import eer

# name -> (feature subdir, split csv, split name)
SETS = {
    "asvspoof19_la_train": ("asvspoof19_la/train", "splits/asvspoof19_la.csv", "train"),
    "asvspoof19_la_dev": ("asvspoof19_la/dev", "splits/asvspoof19_la.csv", "dev"),
    "asvspoof19_la_eval": ("asvspoof19_la/test", "splits/asvspoof19_la.csv", "test"),
    "asvspoof19_la_heldout": ("asvspoof19_la/heldout", "splits/asvspoof19_la_heldout.csv", "val"),
    "itw": ("itw/test", "splits/itw.csv", "test"),
}


def labels_for(name: str, ids: np.ndarray) -> np.ndarray:
    _, csv, split = SETS[name]
    df = pd.read_csv(csv, dtype={"id": str})
    df = df[df["split"] == split]
    lab = dict(zip(df["id"], df["label"]))
    missing = [i for i in ids if i not in lab]
    if missing:
        raise ValueError(f"{len(missing)} feature ids not in {csv}:{split}, e.g. {missing[0]}")
    if len(ids) != len(df) or len(set(ids)) != len(ids):
        raise ValueError(f"features cover {len(ids)} clips but {csv}:{split} has {len(df)}")
    return np.array([lab[i] for i in ids], dtype=np.int64)


def load_set(feats_root: Path, name: str):
    ids, X = load_all(feats_root / SETS[name][0])
    return ids, X, labels_for(name, ids)


# ---------------- heads ----------------

def fit_lr_sweep(Xtr, ytr, Xdev, ydev, layers=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    best = None
    for l in layers if layers is not None else range(Xtr.shape[1]):
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, max_iter=2000, class_weight="balanced"))
        clf.fit(Xtr[:, l].astype(np.float32), ytr)
        d = eer(ydev, clf.decision_function(Xdev[:, l].astype(np.float32)))[0]
        print(f"layer {l:2d}  val EER {d:.4f}", flush=True)
        if best is None or d < best[2]:
            best = (l, clf, d)
    return best  # layer, model, val_eer


def _torch_head(L, D, hidden=256, p=0.3):
    import torch
    from torch import nn

    class LayerWeightedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.zeros(L, D))
            self.register_buffer("sd", torch.ones(L, D))
            self.w = nn.Parameter(torch.zeros(L))
            self.mlp = nn.Sequential(nn.LayerNorm(D), nn.Dropout(p), nn.Linear(D, hidden),
                                     nn.GELU(), nn.Dropout(p), nn.Linear(hidden, 1))

        def forward(self, x):  # B, L, D
            x = (x.float() - self.mu) / self.sd
            x = (torch.softmax(self.w, 0)[None, :, None] * x).sum(1)
            return self.mlp(x).squeeze(-1)

    return LayerWeightedHead()


def mlp_scores(model, X, batch=1024):
    import torch
    dev = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def fit_mlp(Xtr, ytr, Xdev, ydev, seed=0, epochs=40, patience=6, lr=1e-3, batch=256):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, L, D = Xtr.shape
    model = _torch_head(L, D).to(device)
    xt = torch.from_numpy(Xtr).to(device)
    # per-layer standardisation stats, in chunks so fp32 copies stay small on the GPU
    s = torch.zeros(L, D, device=device)
    s2 = torch.zeros(L, D, device=device)
    for c in xt.split(2048):
        c = c.float()
        s += c.sum(0)
        s2 += (c * c).sum(0)
    mu = s / len(xt)
    model.mu.copy_(mu)
    model.sd.copy_((s2 / len(xt) - mu * mu).clamp_min(0).sqrt() + 1e-5)
    yt = torch.from_numpy(ytr).float().to(device)
    pos_weight = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # The softmax layer weights start uniform, which dilutes the useful layers.
    # With the MLP's small lr and weight decay they barely move, so they get a
    # 10x lr and no decay (decay would pull them back to uniform).
    head_params = [p for n, p in model.named_parameters() if n != "w"]
    opt = torch.optim.AdamW([
        {"params": head_params, "lr": lr, "weight_decay": 1e-2},
        {"params": [model.w], "lr": lr * 10, "weight_decay": 0.0},
    ])
    g = torch.Generator(device="cpu").manual_seed(seed)

    best_eer, best_state, bad = 1.0, None, 0
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(xt), generator=g).split(batch):
            idx = idx.to(device)
            opt.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
        d = eer(ydev, mlp_scores(model, Xdev))[0]
        print(f"epoch {ep:2d}  val EER {d:.4f}", flush=True)
        if d < best_eer:
            best_eer, bad = d, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_eer


# ---------------- CLI ----------------

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--feats", required=True, type=Path)
    p.add_argument("--head", required=True, choices=["lr", "mlp"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--val", default="asvspoof19_la_heldout", choices=list(SETS),
                   help="set used for every model choice; never a test set")
    p.add_argument("--score", nargs="*", default=["itw"], choices=list(SETS))
    a = p.parse_args(argv)
    if a.val in a.score:
        raise SystemExit(f"--val {a.val} is also in --score: a set used for selection is not a test")
    a.run.mkdir(parents=True, exist_ok=True)

    layers = shard_layers(a.feats / SETS["asvspoof19_la_train"][0])
    for name in [a.val, *a.score]:
        if shard_layers(a.feats / SETS[name][0]) != layers:
            raise ValueError(f"{name} features were extracted with different --layers than train")

    _, Xtr, ytr = load_set(a.feats, "asvspoof19_la_train")
    _, Xval, yval = load_set(a.feats, a.val)
    print(f"train {Xtr.shape} fake={ytr.mean():.2f}  val[{a.val}] {Xval.shape} fake={yval.mean():.2f}")

    if a.head == "lr":
        layer, clf, val_eer = fit_lr_sweep(Xtr, ytr, Xval, yval)
        score_fn = lambda X: clf.decision_function(X[:, layer].astype(np.float32))  # noqa: E731
        meta = {"head": "lr", "layer": int(layers[layer])}  # XLS-R hidden-state index
        import joblib
        joblib.dump({"layer": layer, "clf": clf}, a.run / "model.joblib")
    else:
        import torch
        model, val_eer = fit_mlp(Xtr, ytr, Xval, yval, seed=a.seed)
        score_fn = lambda X: mlp_scores(model, X)  # noqa: E731
        w = torch.softmax(model.w, 0).detach().cpu().numpy()
        meta = {"head": "mlp", "seed": a.seed,
                "layer_weights": {int(l): round(float(v), 4) for l, v in zip(layers, w)}}
        torch.save(model.state_dict(), a.run / "model.pt")
    del Xtr

    val_thr = eer(yval, score_fn(Xval))[1]
    meta.update({"layers_available": layers, "val_set": a.val, "val_eer": val_eer,
                 "val_eer_threshold": float(val_thr), "model_id": "facebook/wav2vec2-xls-r-300m"})
    (a.run / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    for name in a.score:
        ids_all, scores = [], []
        for ids, X in iter_shards(a.feats / SETS[name][0]):  # shard by shard: test sets are big
            ids_all.append(ids)
            scores.append(score_fn(X))
        ids_all = np.concatenate(ids_all)
        out = pd.DataFrame({"id": ids_all, "label": labels_for(name, ids_all),
                            "score": np.concatenate(scores)})
        out.to_csv(a.run / f"scores_{name}.csv", index=False)
        print(f"wrote {a.run / f'scores_{name}.csv'} ({len(out)} rows)")


if __name__ == "__main__":
    main()
