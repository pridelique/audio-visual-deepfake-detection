"""Baseline: EfficientNet-B4 (ImageNet init) fine-tuned end to end on face crops.

Same data as the CLIP head: Celeb-DF train frames, epoch chosen by
video-level EER on Celeb-DF val, video score = mean frame logit.
Class imbalance (about 6 fake frames per real one) is handled with
pos_weight in the loss.

    python -m video.effnet_baseline --faces /tmp/faces --run runs/effnet_b4_s0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common.metrics import auc, eer
from video.frames import SETS, faces_for, load_videos, video_scores

ARCH = "efficientnet_b4"
SIZE = 256


def _loader(frames, train: bool, batch: int):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                    T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.1),
                    T.ToTensor(), norm]) if train else \
        T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), norm])

    class Crops(Dataset):
        def __len__(self):
            return len(frames)

        def __getitem__(self, i):
            r = frames.iloc[i]
            return tf(Image.open(r["path"]).convert("RGB")), torch.tensor(float(r["label"]))

    return DataLoader(Crops(), batch_size=batch, shuffle=train, num_workers=4,
                      drop_last=train, pin_memory=True, persistent_workers=True)


def predict(model, loader, dev):
    import torch
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for x, _ in loader:
            out.append(model(x.to(dev, non_blocking=True)).float().squeeze(1).cpu().numpy())
    return np.concatenate(out)


def main(argv=None):
    import timm
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--faces", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--score", nargs="+", default=["celebdf_test", "dfdc_sample"],
                   choices=[s for s in SETS if s not in ("celebdf_train", "celebdf_val")])
    a = p.parse_args(argv)
    a.run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr, va = faces_for(a.faces, "celebdf_train"), faces_for(a.faces, "celebdf_val")
    val_videos = load_videos("celebdf_val")
    n_fake = int(tr["label"].sum())
    pos_weight = (len(tr) - n_fake) / n_fake
    print(f"train {len(tr)} crops (fake {n_fake}), val {len(va)} crops, pos_weight {pos_weight:.3f}")

    model = timm.create_model(ARCH, pretrained=True, num_classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    train_dl = _loader(tr, True, a.batch)
    val_dl = _loader(va, False, a.batch * 2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(train_dl),
                                                pct_start=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    best, bad, history = None, 0, []
    for ep in range(a.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in train_dl:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = loss_fn(model(x.to(dev, non_blocking=True)).squeeze(1), y.to(dev))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        v = video_scores(va["id"], predict(model, val_dl, dev), val_videos, fill=0.0)
        v = v[~v["no_face"]]
        e, thr = eer(v["label"], v["score"])
        history.append({"epoch": ep + 1, "loss": total / len(train_dl), "val_eer": float(e),
                        "val_auc": float(auc(v["label"], v["score"]))})
        print(f"epoch {ep + 1}  loss {history[-1]['loss']:.4f}  val EER {e:.4f}  "
              f"AUC {history[-1]['val_auc']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if best is None or e < best[1]:
            best, bad = (ep + 1, e, thr), 0
            torch.save(model.state_dict(), a.run / "model.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop")
                break

    model.load_state_dict(torch.load(a.run / "model.pt", map_location=dev))
    best_ep, val_eer, val_thr = best
    meta = {"head": ARCH, "seed": a.seed, "input_size": SIZE, "best_epoch": best_ep,
            "val_set": "celebdf_val", "val_eer": float(val_eer), "val_eer_threshold": float(val_thr),
            "history": history, "no_face": {}}
    for name in a.score:
        fr = faces_for(a.faces, name)
        s = video_scores(fr["id"], predict(model, _loader(fr, False, a.batch * 2), dev),
                         load_videos(name), fill=val_thr)
        s.to_csv(a.run / f"scores_{name}.csv", index=False)
        meta["no_face"][name] = int(s["no_face"].sum())
        print(f"wrote scores_{name}.csv ({len(s)} videos)")
    (a.run / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
