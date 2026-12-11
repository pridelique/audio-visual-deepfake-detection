"""Build split CSVs (id, label, split, path, attack) for the audio datasets.

ASVspoof 2019 LA layout (as unzipped from LA.zip):
    <root>/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt
    <root>/ASVspoof2019_LA_{train,dev,eval}/flac/<id>.flac
    protocol line: "<speaker> <id> - <attack or -> <bonafide|spoof>"

In-the-Wild layout (release_in_the_wild.zip):
    <root>/meta.csv   columns: file, speaker, label  (label: "bona-fide" | "spoof")
    <root>/<file>
In-the-Wild is test-only: we never train or tune on it.

    python -m audio.manifests asvspoof19 /content/data/LA splits/asvspoof19_la.csv
    python -m audio.manifests itw /content/data/release_in_the_wild splits/itw.csv
    python -m audio.manifests heldout splits/asvspoof19_la.csv splits/asvspoof19_la_heldout.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from common.splits import lock_split

_LA_PARTS = {"train": "train.trn", "dev": "dev.trl", "test": "eval.trl"}
_LA_DIRS = {"train": "train", "dev": "dev", "test": "eval"}


def asvspoof19_la(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for split, suffix in _LA_PARTS.items():
        proto = root / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{suffix}.txt"
        audio_dir = root / f"ASVspoof2019_LA_{_LA_DIRS[split]}" / "flac"
        for line in proto.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            _, utt, _, attack, key = parts
            if key not in ("bonafide", "spoof"):
                raise ValueError(f"unexpected key {key!r} in {proto}")
            rows.append({
                "id": utt, "label": int(key == "spoof"), "split": split,
                "path": str(audio_dir / f"{utt}.flac"),
                "attack": "bonafide" if attack == "-" else attack,
            })
    return pd.DataFrame(rows)


def in_the_wild(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    meta = pd.read_csv(root / "meta.csv")
    norm = meta["label"].str.lower().str.replace("-", "", regex=False)
    bad = ~norm.isin(["bonafide", "spoof"])
    if bad.any():
        raise ValueError(f"unexpected labels: {sorted(meta.loc[bad, 'label'].unique())}")
    return pd.DataFrame({
        "id": "itw_" + meta["file"].astype(str).str.rsplit(".", n=1).str[0],
        "label": (norm == "spoof").astype(int),
        "split": "test",
        "path": [str(root / f) for f in meta["file"]],
        "attack": norm.where(norm == "bonafide", "spoof"),
    })


# A16 and A19 in LA eval reuse the training algorithms A04 and A06, so they are
# not unseen attacks and are left out of the held-out validation set.
HELDOUT_EXCLUDE = {"A16", "A19"}


def asvspoof19_la_heldout(la_split: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Validation set for model selection: LA eval clips whose attacks were not
    seen in training (A07-A15, A17, A18) plus all LA eval bona fide clips.

    Spoof clips are sampled evenly per attack so their total matches the number
    of bona fide clips. LA train/dev (attacks A01-A06) saturate at ~0% EER and
    cannot rank models by how well they generalise; this set can.
    """
    ev = la_split[la_split["split"] == "test"]
    bona = ev[ev["label"] == 0]
    spoof = ev[(ev["label"] == 1) & ~ev["attack"].isin(HELDOUT_EXCLUDE)]
    attacks = sorted(spoof["attack"].unique())
    per = -(-len(bona) // len(attacks))  # ceil
    parts = [g.sample(n=min(per, len(g)), random_state=seed) for _, g in spoof.groupby("attack")]
    out = pd.concat([bona, *parts]).sort_values("id").copy()
    out["split"] = "val"
    return out.reset_index(drop=True)


def check_files(df: pd.DataFrame, sample: int = 200) -> None:
    """Fail early if audio paths are wrong (checks a sample, all would be slow on Drive)."""
    probe = df.sample(n=min(sample, len(df)), random_state=0)
    missing = [p for p in probe["path"] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)}/{len(probe)} sampled files missing, e.g. {missing[0]}")


if __name__ == "__main__":
    kind, src, out = sys.argv[1:4]
    if kind == "heldout":  # src is the locked LA split CSV
        df = asvspoof19_la_heldout(pd.read_csv(src, dtype={"id": str}))
    else:
        df = {"asvspoof19": asvspoof19_la, "itw": in_the_wild}[kind](src)
    check_files(df)
    fp = lock_split(df, out)
    print(df.groupby(["split", "label"]).size().to_string())
    print(f"locked {out}  sha={fp[:12]}")
