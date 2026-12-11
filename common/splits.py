"""Write a split once, refuse to overwrite it, and fingerprint it.

A split CSV has at least columns: id, label, split.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REQUIRED = ("id", "label", "split")


def fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 over sorted (id, label, split) rows; independent of row order."""
    rows = df.loc[:, list(REQUIRED)].astype(str).sort_values(list(REQUIRED))
    payload = "\n".join(",".join(r) for r in rows.itertuples(index=False, name=None))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def lock_split(df: pd.DataFrame, path: str | Path) -> str:
    """Save df to path unless a different split is already there. Returns the fingerprint."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"split is missing columns {missing}")
    if df["id"].duplicated().any():
        raise ValueError("split has duplicate ids")
    path = Path(path)
    fp = fingerprint(df)
    if path.exists():
        old = fingerprint(pd.read_csv(path, dtype={"id": str}))
        if old != fp:
            raise FileExistsError(
                f"{path} already holds a different split ({old[:12]} vs {fp[:12]}). "
                "Splits are locked; delete the file by hand only if you mean to change it."
            )
        return fp
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return fp


def load_split(path: str | Path) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(path, dtype={"id": str})
    return df, fingerprint(df)


def subsample(df: pd.DataFrame, n_per_class: int, seed: int = 0) -> pd.DataFrame:
    """Balanced, seeded subset, for when the full set is too big for a 1-week run."""
    parts = []
    for _, g in df.groupby("label"):
        parts.append(g.sample(n=min(n_per_class, len(g)), random_state=seed))
    return pd.concat(parts).sort_values("id").reset_index(drop=True)
