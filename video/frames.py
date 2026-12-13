"""Face crops on disk, and turning frame scores into video scores.

Layout: <faces>/<video id>/<k>.jpg plus <faces>/<video id>/done (frame count).
A video where no face was found has a `done` file and no jpgs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# name -> (split csv, split name, faces subdir)
SETS = {
    "celebdf_train": ("splits/celebdf_v2.csv", "train", "celebdf"),
    "celebdf_val": ("splits/celebdf_v2.csv", "val", "celebdf"),
    "celebdf_test": ("splits/celebdf_v2.csv", "test", "celebdf"),
    "dfdc_sample": ("splits/dfdc_sample.csv", "test", "dfdc"),
}


def load_videos(name: str) -> pd.DataFrame:
    csv, split, _ = SETS[name]
    df = pd.read_csv(csv, dtype={"id": str})
    return df[df["split"] == split].reset_index(drop=True)


def faces_for(faces_root: str | Path, name: str) -> pd.DataFrame:
    return frame_table(Path(faces_root) / SETS[name][2], load_videos(name))


def sample_indices(n_frames: int, k: int) -> list[int]:
    """k frame indices spread evenly over the video (centres of k equal segments)."""
    if n_frames <= 0:
        return []
    k = min(k, n_frames)
    return sorted({int((i + 0.5) * n_frames / k) for i in range(k)})


def square_box(x0, y0, x1, y1, scale: float, w: int, h: int) -> tuple[int, int, int, int]:
    """Square box around a detection, enlarged by `scale`, clipped to the image."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * scale
    side = min(side, w, h)
    nx0 = int(round(min(max(cx - side / 2, 0), w - side)))
    ny0 = int(round(min(max(cy - side / 2, 0), h - side)))
    s = int(round(side))
    return nx0, ny0, nx0 + s, ny0 + s


def frame_table(faces_dir: str | Path, videos: pd.DataFrame) -> pd.DataFrame:
    """One row per face crop: id (video), label, path. Fails if a video was not processed."""
    faces_dir = Path(faces_dir)
    rows, todo = [], []
    for vid, label in zip(videos["id"], videos["label"]):
        d = faces_dir / vid
        if not (d / "done").exists():
            todo.append(vid)
            continue
        rows += [{"id": vid, "label": int(label), "path": str(p)} for p in sorted(d.glob("*.jpg"))]
    if todo:
        raise FileNotFoundError(f"{len(todo)} videos have no face crops yet, e.g. {todo[0]}")
    return pd.DataFrame(rows, columns=["id", "label", "path"])


def video_scores(frame_ids, frame_scores, videos: pd.DataFrame, fill: float) -> pd.DataFrame:
    """Mean frame score per video. Videos with no face get `fill` (the val threshold,
    i.e. undecided) and are flagged, so every video in the split gets a score."""
    s = pd.Series(np.asarray(frame_scores, dtype=np.float64)).groupby(np.asarray(frame_ids)).mean()
    out = pd.DataFrame({"id": videos["id"].values, "label": videos["label"].values})
    out["score"] = out["id"].map(s)
    out["no_face"] = out["score"].isna()
    out["score"] = out["score"].fillna(fill)
    return out
