"""Results log: one small CSV per (model, test set) under results/rows/.

Each notebook runs on its own Colab VM, and Google Drive does not merge
concurrent writes to one file: two VMs appending to a shared results.csv can
silently drop rows. Writing one file per result avoids that, and re-running an
evaluation simply replaces its own file.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

COLUMNS = [
    "time_utc", "model", "modality", "train_set", "test_set", "split_sha",
    "n", "n_fake", "auc", "eer", "acc", "acc_threshold_source", "notes",
]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name)


def row_path(results_dir: str | Path, model: str, test_set: str) -> Path:
    return Path(results_dir) / "rows" / f"{_safe(model)}__{_safe(test_set)}.csv"


def log_result(results_dir: str | Path, *, model: str, modality: str, train_set: str,
               test_set: str, metrics: dict, split_sha: str = "", notes: str = "") -> dict:
    row = {
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model": model, "modality": modality,
        "train_set": train_set, "test_set": test_set, "split_sha": split_sha[:12],
        "n": metrics["n"], "n_fake": metrics["n_fake"],
        "auc": round(metrics["auc"], 4), "eer": round(metrics["eer"], 4),
        "acc": round(metrics["acc"], 4),
        "acc_threshold_source": metrics.get("acc_threshold_source", ""),
        "notes": notes,
    }
    path = row_path(results_dir, model, test_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame([row], columns=COLUMNS).to_csv(tmp, index=False)
    tmp.replace(path)
    return row


def load_results(results_dir: str | Path = "results") -> pd.DataFrame:
    """All logged results, latest per (model, test set), sorted by time.

    Also reads a legacy results/results.csv if one is present.
    """
    results_dir = Path(results_dir)
    frames = [pd.read_csv(p) for p in sorted((results_dir / "rows").glob("*.csv"))]
    legacy = results_dir / "results.csv"
    if legacy.exists():
        frames.append(pd.read_csv(legacy))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True).sort_values("time_utc")
    return df.drop_duplicates(["model", "test_set"], keep="last").reset_index(drop=True)
