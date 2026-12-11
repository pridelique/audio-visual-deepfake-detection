"""Extract frozen XLS-R 300M features once, so heads train in minutes.

For each clip and each kept hidden state (XLS-R has 25: CNN output + 24
transformer layers) we store the mean and std over time: [n, L, 2048], fp16.
--layers keeps a subset to save disk: "all" (25, ~102 KB/clip), "::2" (13),
"::4" (7), or an explicit list "0,6,12". Adjacent layers are highly correlated,
so thinning loses little. The kept indices are stored in every shard.
Written in shards of --shard rows; finished shards are skipped, so a Colab
disconnect only loses the shard in progress.

    python -m audio.ssl_features --split splits/itw.csv --split-name test \
        --out /content/drive/MyDrive/deepfake-av-feats/itw/test --layers ::2
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_ID = "facebook/wav2vec2-xls-r-300m"
N_HIDDEN = 25


def parse_layers(spec: str, n: int = N_HIDDEN) -> list[int]:
    """"all", a slice like "::2" or "4:20:4", or a list like "0,6,12"."""
    spec = spec.strip()
    if spec == "all":
        return list(range(n))
    if ":" in spec:
        parts = [int(x) if x else None for x in spec.split(":")]
        out = list(range(n))[slice(*parts)]
    else:
        out = sorted({int(x) for x in spec.split(",")})
    if not out or out[0] < 0 or out[-1] >= n:
        raise ValueError(f"bad --layers {spec!r}: need indices in 0..{n - 1}")
    return out


# ---------- shard storage (numpy only, used by training too) ----------

def shard_paths(out_dir: str | Path) -> list[Path]:
    return sorted(Path(out_dir).glob("shard_*.npz"))


def save_shard(path: Path, ids, feats: np.ndarray, layers=None) -> None:
    layers = list(range(feats.shape[1])) if layers is None else list(layers)
    if len(layers) != feats.shape[1]:
        raise ValueError(f"{len(layers)} layer indices for {feats.shape[1]} layers")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.asarray(ids, dtype=str), feats=feats.astype(np.float16),
                 layers=np.asarray(layers, dtype=np.int16))
    os.replace(tmp, path)


def iter_shards(out_dir: str | Path):
    for p in shard_paths(out_dir):
        with np.load(p) as z:
            yield z["ids"].astype(str), z["feats"]


def load_all(out_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    parts = list(iter_shards(out_dir))
    if not parts:
        raise FileNotFoundError(f"no shard_*.npz in {out_dir}")
    ids, feats = zip(*parts)
    return np.concatenate(ids), np.concatenate(feats)


def shard_layers(out_dir: str | Path) -> list[int]:
    """Hidden-state indices stored in out_dir (all shards must agree)."""
    found = set()
    for p in shard_paths(out_dir):
        with np.load(p) as z:
            found.add(tuple(z["layers"].tolist()) if "layers" in z.files
                      else tuple(range(z["feats"].shape[1])))
    if len(found) != 1:
        raise ValueError(f"{out_dir}: shards disagree on layers or none exist: {found}")
    return list(found.pop())


# ---------- extraction (needs torch + transformers) ----------

def _pool(hidden_states) -> "torch.Tensor":
    import torch
    h = torch.stack(hidden_states, 1).float()  # B, L, T, D
    return torch.cat([h.mean(2), h.std(2)], -1)  # B, L, 2D


def extract(df: pd.DataFrame, out_dir: str | Path, layers: list[int], shard: int = 2000,
            batch: int = 32, workers: int = 2) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import Wav2Vec2Model

    from audio.io import load_wave

    class Clips(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            x = load_wave(self.paths[i])
            return torch.from_numpy((x - x.mean()) / np.sqrt(x.var() + 1e-7))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2Model.from_pretrained(MODEL_ID).to(device).eval()

    n_shards = (len(df) + shard - 1) // shard
    for k in range(n_shards):
        path = out_dir / f"shard_{k:05d}.npz"
        part = df.iloc[k * shard:(k + 1) * shard]
        if path.exists():
            with np.load(path) as z:
                if z["ids"].astype(str).tolist() != part["id"].tolist():
                    raise RuntimeError(
                        f"{path} holds different clips (a --limit smoke run or another "
                        "split?). Use a fresh --out directory.")
                if "layers" in z.files and z["layers"].tolist() != layers:
                    raise RuntimeError(f"{path} was written with other --layers. "
                                       "Use a fresh --out directory.")
            continue
        loader = DataLoader(Clips(part["path"].tolist()), batch_size=batch, num_workers=workers)
        feats = []
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            for x in loader:
                hs = model(x.to(device), output_hidden_states=True).hidden_states
                feats.append(_pool(hs)[:, layers].cpu().numpy())
        save_shard(path, part["id"].tolist(), np.concatenate(feats), layers)
        print(f"shard {k + 1}/{n_shards} done", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--split-name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--layers", default="all", help='"all", "::2", "::4" or "0,6,12"')
    p.add_argument("--limit", type=int, help="first N rows only (smoke test)")
    a = p.parse_args(argv)
    df = pd.read_csv(a.split, dtype={"id": str})
    df = df[df["split"] == a.split_name].reset_index(drop=True)
    if a.limit:
        df = df.head(a.limit)
    extract(df, a.out, parse_layers(a.layers), shard=a.shard, batch=a.batch)


if __name__ == "__main__":
    main()
