"""Frozen CLIP ViT-L/14 image features + logistic regression, per face crop.

Every face crop gets the CLIP image embedding (projected CLS, 768-d). A
logistic regression is trained on Celeb-DF train frames; its C is picked by
video-level EER on Celeb-DF val (identity-disjoint from train). A video's
score is the mean frame logit.

    python -m video.clip_head --faces /tmp/faces --feats /tmp/vfeats \
        --run runs/clip_lr --score celebdf_test dfdc_sample

Writes <run>/scores_<set>.csv (id,label,score,no_face), <run>/meta.json and
<run>/model.joblib (the scaler + regression, a few kB).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.metrics import auc, eer
from video.frames import SETS, faces_for, load_videos, video_scores

MODEL_ID = "openai/clip-vit-large-patch14"
C_GRID = [1e-3, 1e-2, 1e-1, 1.0]


def extract(frames: pd.DataFrame, path: Path, batch: int = 64) -> np.ndarray:
    """CLIP features for every crop in `frames` (cached at `path`)."""
    if path.exists():
        with np.load(path) as z:
            if z["paths"].astype(str).tolist() == frames["path"].tolist():
                return z["feats"]
        raise RuntimeError(f"{path} holds features for other frames; delete it")
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    proc = CLIPImageProcessor.from_pretrained(MODEL_ID)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL_ID).to(dev).eval()

    class Crops(Dataset):
        def __len__(self):
            return len(frames)

        def __getitem__(self, i):
            img = Image.open(frames["path"].iloc[i]).convert("RGB")
            return proc(images=img, return_tensors="pt")["pixel_values"][0]

    out = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for x in DataLoader(Crops(), batch_size=batch, num_workers=4):
            out.append(model(pixel_values=x.to(dev)).image_embeds.float().cpu().numpy())
    feats = np.concatenate(out).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, paths=np.array(frames["path"].tolist()), feats=feats)
    return feats


def main(argv=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = argparse.ArgumentParser()
    p.add_argument("--faces", required=True, type=Path)
    p.add_argument("--feats", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--score", nargs="+", default=["celebdf_test", "dfdc_sample"],
                   choices=[s for s in SETS if s not in ("celebdf_train", "celebdf_val")])
    a = p.parse_args(argv)
    a.run.mkdir(parents=True, exist_ok=True)

    def load(name):
        fr = faces_for(a.faces, name)
        print(f"{name}: {fr['id'].nunique()} videos with faces, {len(fr)} crops", flush=True)
        return fr, extract(fr, a.feats / f"{name}.npz").astype(np.float32)

    tr, Xtr = load("celebdf_train")
    va, Xva = load("celebdf_val")
    ytr = tr["label"].to_numpy()
    val_videos = load_videos("celebdf_val")

    best = None
    for C in C_GRID:
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=C, max_iter=3000, class_weight="balanced"))
        clf.fit(Xtr, ytr)
        v = video_scores(va["id"], clf.decision_function(Xva), val_videos, fill=0.0)
        v = v[~v["no_face"]]
        e, thr = eer(v["label"], v["score"])
        print(f"C={C:g}  val EER {e:.4f}  AUC {auc(v['label'], v['score']):.4f}", flush=True)
        if best is None or e < best[1]:
            best = (C, e, thr, clf, auc(v["label"], v["score"]))
    C, val_eer, val_thr, clf, val_auc = best

    import joblib
    joblib.dump(clf, a.run / "model.joblib")
    meta = {"head": "clip_lr", "model_id": MODEL_ID, "C": C, "val_set": "celebdf_val",
            "val_eer": float(val_eer), "val_auc": float(val_auc),
            "val_eer_threshold": float(val_thr), "no_face": {}}
    for name in a.score:
        fr, X = load(name)
        s = video_scores(fr["id"], clf.decision_function(X), load_videos(name), fill=val_thr)
        s.to_csv(a.run / f"scores_{name}.csv", index=False)
        meta["no_face"][name] = int(s["no_face"].sum())
        print(f"wrote scores_{name}.csv ({len(s)} videos, {s['no_face'].sum()} without a face)")
    (a.run / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
