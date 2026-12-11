"""Evaluate a scores CSV (id,label,score) and log it.

    python eval.py --scores out/aasist_itw.csv --model aasist --modality audio \
        --train-set asvspoof19_la --test-set itw --split splits/itw.csv
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common.metrics import summary
from common.results import log_result
from common.splits import load_split


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--modality", required=True, choices=["audio", "video", "sync", "fusion"])
    p.add_argument("--train-set", required=True)
    p.add_argument("--test-set", required=True)
    p.add_argument("--split", help="locked split CSV; scores must cover exactly its test ids")
    p.add_argument("--split-name", default="test", help="value of the split column to evaluate")
    p.add_argument("--threshold", type=float, help="decision threshold chosen on dev data")
    p.add_argument("--results", default="results", help="results directory (one file per result)")
    p.add_argument("--notes", default="")
    a = p.parse_args(argv)

    scores = pd.read_csv(a.scores, dtype={"id": str})
    sha = ""
    if a.split:
        split, sha = load_split(a.split)
        want = set(split.loc[split["split"] == a.split_name, "id"])
        got = set(scores["id"])
        if want != got:
            raise SystemExit(
                f"scores do not match split '{a.split_name}': "
                f"{len(want - got)} missing, {len(got - want)} extra")

    m = summary(scores["label"], scores["score"], a.threshold)
    row = log_result(a.results, model=a.model, modality=a.modality, train_set=a.train_set,
                     test_set=a.test_set, metrics=m, split_sha=sha, notes=a.notes)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
