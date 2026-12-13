"""Detect and crop faces from evenly spaced frames of each video.

Detector: OpenCV's ResNet-10 SSD face detector (ships with OpenCV's samples).
Per frame the most confident face above --conf is kept, enlarged 1.3x to a
square and resized to --size px. Resumable: finished videos are skipped.

    python -m video.faces --split splits/celebdf_v2.csv --split-name train \
        --out /tmp/faces/celebdf --frames 8
"""
from __future__ import annotations

import argparse
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from video.frames import sample_indices, square_box

DETECTOR = {
    "deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
}
SCALE = 1.3

_net = None
_cfg = None


def fetch_detector(cache: str | Path = "/tmp/face_detector") -> Path:
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in DETECTOR.items():
        if not (cache / name).exists():
            urllib.request.urlretrieve(url, cache / f"{name}.part")
            (cache / f"{name}.part").rename(cache / name)
    return cache


def _init(detector_dir: str, cfg: dict):
    global _net, _cfg
    import cv2
    cv2.setNumThreads(1)
    d = Path(detector_dir)
    _net = cv2.dnn.readNetFromCaffe(str(d / "deploy.prototxt"),
                                    str(d / "res10_300x300_ssd_iter_140000.caffemodel"))
    _cfg = cfg


def _read_frames(path: str, k: int):
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(sample_indices(n, k))
    frames = []
    for i in range(max(want, default=-1) + 1):
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                frames.append(f)
    cap.release()
    return frames


def _best_face(img, conf: float):
    import cv2
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    _net.setInput(blob)
    det = _net.forward()[0, 0]
    det = det[det[:, 2] >= conf]
    if len(det) == 0:
        return None
    x0, y0, x1, y1 = (det[det[:, 2].argmax(), 3:7] * [w, h, w, h]).tolist()
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return square_box(x0, y0, x1, y1, SCALE, w, h)


def crop_faces(path: str, frames: int, size: int = 256, conf: float = 0.5):
    """[(frame number, BGR face crop)] for the sampled frames where a face was found.
    Loads the detector on first use; the same code makes the training crops."""
    import cv2
    if _net is None:
        _init(str(fetch_detector()), _cfg or {})
    out = []
    for k, img in enumerate(_read_frames(path, frames)):
        box = _best_face(img, conf)
        if box is not None:
            x0, y0, x1, y1 = box
            out.append((k, cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)))
    return out


def _process(job) -> int:
    import cv2
    vid, path = job
    out = Path(_cfg["out"]) / vid
    if (out / "done").exists():
        return -1
    out.mkdir(parents=True, exist_ok=True)
    faces = crop_faces(path, _cfg["frames"], _cfg["size"], _cfg["conf"])
    for k, face in faces:
        cv2.imwrite(str(out / f"{k:02d}.jpg"), face, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (out / "done").write_text(str(len(faces)))
    return len(faces)


def main(argv=None):
    import os
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--split-name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--limit", type=int)
    a = p.parse_args(argv)
    df = pd.read_csv(a.split, dtype={"id": str})
    df = df[df["split"] == a.split_name]
    if a.limit:
        df = df.head(a.limit)
    det = fetch_detector()
    cfg = {"out": a.out, "frames": a.frames, "size": a.size, "conf": a.conf}
    counts = []
    with Pool(a.workers, initializer=_init, initargs=(str(det), cfg)) as pool:
        for i, n in enumerate(pool.imap_unordered(_process, zip(df["id"], df["path"]), chunksize=4)):
            counts.append(n)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(df)} videos", flush=True)
    new = [c for c in counts if c >= 0]
    print(f"{a.split_name}: {len(df)} videos, {len(df) - len(new)} already done, "
          f"{sum(c == 0 for c in new)} with no face, {sum(new)} crops written")


if __name__ == "__main__":
    main()
