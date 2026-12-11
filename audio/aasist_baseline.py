"""Score any audio split with the pretrained AASIST from github.com/clovaai/aasist.

Preprocessing follows that repo's eval: 16 kHz, first 64600 samples (~4 s),
shorter clips tiled to length. AASIST's score is the bona fide logit
(higher = real), so we write its negative to keep "higher = more fake".

    git clone https://github.com/clovaai/aasist /content/aasist
    python -m audio.aasist_baseline --aasist-dir /content/aasist \
        --split splits/itw.csv --out out/aasist_itw.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audio.io import load_wave


def build_model(aasist_dir: Path, device: str):
    sys.path.insert(0, str(aasist_dir))
    from models.AASIST import Model  # noqa: E402  (from the cloned repo)
    conf = json.loads((aasist_dir / "config" / "AASIST.conf").read_text())
    model = Model(conf["model_config"]).to(device)
    state = torch.load(aasist_dir / "models" / "weights" / "AASIST.pth", map_location=device)
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def score(model, paths, device: str, batch: int = 32):
    out = []
    for i in range(0, len(paths), batch):
        x = torch.from_numpy(np.stack([load_wave(p) for p in paths[i:i + batch]])).to(device)
        _, logits = model(x)
        out.append((-logits[:, 1]).float().cpu().numpy())
        if (i // batch) % 50 == 0:
            print(f"{i + len(x)}/{len(paths)}", flush=True)
    return np.concatenate(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--aasist-dir", required=True, type=Path)
    p.add_argument("--split", required=True, help="locked split CSV from audio.manifests")
    p.add_argument("--split-name", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="score only the first N rows (smoke test)")
    a = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.split, dtype={"id": str})
    df = df[df["split"] == a.split_name].reset_index(drop=True)
    if a.limit:
        df = df.head(a.limit)
    model = build_model(a.aasist_dir, device)
    df["score"] = score(model, df["path"].tolist(), device)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df[["id", "label", "score"]].to_csv(a.out, index=False)
    print(f"wrote {len(df)} scores to {a.out}")


if __name__ == "__main__":
    main()
