"""Video manifests: one row per video with id, path, label, split, identities.

Celeb-DF v2
  Celeb-real/idX_NNNN.mp4        real, identity X
  YouTube-real/NNNNN.mp4         real, no identity given
  Celeb-synthesis/idX_idY_NNNN.mp4  fake, involves identities X and Y
  List_of_testing_videos.txt     the official 518-video test list

  split = "test" for the official list. The rest is divided by identity:
  a fixed, seeded set of identities goes to "val"; a video goes to val only
  if every identity it involves is a val identity, to train only if none is,
  and otherwise to "unused" (a face swap between a train and a val person
  would leak one of them). YouTube-real videos have no identity label and
  are assigned at random with the same fraction.

DFDC (Kaggle competition, train_sample_videos/metadata.json)
  The 400 labelled sample videos. Used only as a cross-dataset test set.

    python -m video.manifests celebdf <root> splits/celebdf_v2.csv
    python -m video.manifests dfdc <root> splits/dfdc_sample.csv
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.splits import lock_split

CDF_TEST_LIST = "List_of_testing_videos.txt"
VAL_FRACTION = 0.15


def find_file(base: str | Path, name: str) -> Path:
    for root, _, files in os.walk(base, followlinks=True):
        if name in files:
            return Path(root) / name
    raise FileNotFoundError(f"{name} not found under {base}")


def _cdf_identities(folder: str, stem: str) -> list[str]:
    if folder == "YouTube-real":
        return []
    ids = re.findall(r"id\d+", stem)
    if not ids:
        raise ValueError(f"no identity in {folder}/{stem}")
    return ids


def celebdf(root: str | Path, seed: int = 0, val_fraction: float = VAL_FRACTION) -> pd.DataFrame:
    root = find_file(root, CDF_TEST_LIST).parent
    rows = []
    for folder, label in [("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)]:
        for p in sorted((root / folder).glob("*.mp4")):
            rows.append({"id": f"cdf_{folder}_{p.stem}", "path": str(p), "label": label,
                         "rel": f"{folder}/{p.name}",
                         "identities": " ".join(_cdf_identities(folder, p.stem))})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"no videos under {root}")

    # official test list: "<flag> <folder>/<file>.mp4"; check its flag against our labels
    test = [l.split() for l in (root / CDF_TEST_LIST).read_text().splitlines() if l.strip()]
    flag = {rel: int(f) for f, rel in test}
    missing = set(flag) - set(df["rel"])
    if missing:
        raise FileNotFoundError(f"{len(missing)} test-list videos missing, e.g. {sorted(missing)[0]}")
    t = df[df["rel"].isin(flag)]
    agree = (t["rel"].map(flag) == t["label"]).mean()
    if agree not in (0.0, 1.0):  # the list marks real as 1; either way it must be consistent
        raise ValueError(f"test-list labels agree with folder labels on only {agree:.1%} of videos")

    rng = np.random.default_rng(seed)
    people = sorted({i for s in df["identities"] for i in s.split()})
    val_people = set(rng.choice(people, size=max(1, round(len(people) * val_fraction)),
                                replace=False))

    def assign(row) -> str:
        if row["rel"] in flag:
            return "test"
        ids = set(row["identities"].split())
        if not ids:
            return "val" if rng.random() < val_fraction else "train"
        if ids <= val_people:
            return "val"
        if not ids & val_people:
            return "train"
        return "unused"

    df["split"] = [assign(r) for _, r in df.iterrows()]
    return df.drop(columns="rel")


def dfdc_sample(root: str | Path) -> pd.DataFrame:
    meta_path = find_file(root, "metadata.json")
    meta = json.loads(meta_path.read_text())
    rows = []
    for name, m in sorted(meta.items()):
        p = meta_path.parent / name
        if p.exists():
            rows.append({"id": f"dfdc_{Path(name).stem}", "path": str(p),
                         "label": int(m["label"] == "FAKE"), "split": "test",
                         "identities": ""})
    if len(rows) != len(meta):
        raise FileNotFoundError(f"{len(meta) - len(rows)} videos in metadata.json are missing")
    return pd.DataFrame(rows)


def check_disjoint(df: pd.DataFrame) -> None:
    """No identity may appear in both train and val."""
    def people(s):
        return {i for x in df.loc[df["split"] == s, "identities"] for i in str(x).split()}
    both = people("train") & people("val")
    if both:
        raise AssertionError(f"identities in both train and val: {sorted(both)}")


def main(argv=None):
    argv = argv or sys.argv[1:]
    kind, root, out = argv
    df = celebdf(root) if kind == "celebdf" else dfdc_sample(root)
    if kind == "celebdf":
        check_disjoint(df)
    df["identities"] = df["identities"].fillna("")
    sha = lock_split(df, out)
    print(df.groupby(["split", "label"]).size().to_string())
    print(f"locked {out}  sha={sha[:12]}")


if __name__ == "__main__":
    main()
