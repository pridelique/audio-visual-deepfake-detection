import numpy as np
import pandas as pd
import pytest

from common.metrics import auc, ece, eer, summary
from common.results import load_results, log_result
from common.splits import fingerprint, lock_split, subsample


def test_perfect_separation():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    assert auc(y, s) == 1.0
    rate, thr = eer(y, s)
    assert rate == 0.0
    assert 0.3 <= thr <= 0.7


def test_inverted_scores_give_auc_zero():
    assert auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_eer_random_is_about_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20000)
    rate, _ = eer(y, rng.random(20000))
    assert abs(rate - 0.5) < 0.02


def test_eer_known_gaussians():
    # real ~ N(0,1), fake ~ N(2,1): EER = Phi(-1) ~= 0.1587
    rng = np.random.default_rng(1)
    s = np.r_[rng.normal(0, 1, 50000), rng.normal(2, 1, 50000)]
    y = np.r_[np.zeros(50000), np.ones(50000)]
    rate, thr = eer(y, s)
    assert abs(rate - 0.1587) < 0.005
    assert abs(thr - 1.0) < 0.05


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        auc([1, 1, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        auc([0, 1], [0.1, float("nan")])


def test_ece_calibrated_vs_not():
    rng = np.random.default_rng(2)
    p = rng.random(50000)
    y = (rng.random(50000) < p).astype(int)
    assert ece(y, p) < 0.01
    assert ece(y, np.clip(p * 0.3, 0, 1)) > 0.2


def test_summary_fields():
    m = summary([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6])
    assert m["n"] == 4 and m["n_fake"] == 2 and m["acc"] == 1.0


def test_results_one_file_each_rerun_replaces(tmp_path):
    m = summary([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6])
    log_result(tmp_path, model="a", modality="audio", train_set="t", test_set="itw", metrics=m)
    log_result(tmp_path, model="b", modality="audio", train_set="t", test_set="itw", metrics=m)
    log_result(tmp_path, model="a", modality="audio", train_set="t", test_set="itw",
               metrics=m, notes="rerun")
    assert len(list((tmp_path / "rows").glob("*.csv"))) == 2
    r = load_results(tmp_path)
    assert sorted(r["model"]) == ["a", "b"]
    assert r.loc[r.model == "a", "notes"].item() == "rerun"


def test_results_reads_legacy_file(tmp_path):
    m = summary([0, 1], [0.1, 0.9])
    log_result(tmp_path, model="new", modality="audio", train_set="t", test_set="x", metrics=m)
    pd.DataFrame([{"time_utc": "2000-01-01 00:00:00", "model": "old", "test_set": "x",
                   "eer": 0.5}]).to_csv(tmp_path / "results.csv", index=False)
    assert sorted(load_results(tmp_path)["model"]) == ["new", "old"]


def _split():
    return pd.DataFrame({"id": ["a", "b", "c", "d"], "label": [0, 1, 0, 1],
                         "split": ["train", "train", "test", "test"]})


def test_fingerprint_ignores_row_order():
    df = _split()
    assert fingerprint(df) == fingerprint(df.iloc[::-1])


def test_lock_refuses_changed_split(tmp_path):
    path = tmp_path / "s.csv"
    fp = lock_split(_split(), path)
    assert lock_split(_split(), path) == fp
    changed = _split()
    changed.loc[0, "split"] = "test"
    with pytest.raises(FileExistsError):
        lock_split(changed, path)


def test_subsample_balanced_and_seeded():
    df = pd.DataFrame({"id": [str(i) for i in range(100)], "label": [0] * 80 + [1] * 20,
                       "split": "train"})
    a = subsample(df, 10, seed=3)
    assert a["label"].value_counts().to_dict() == {0: 10, 1: 10}
    assert a.equals(subsample(df, 10, seed=3))
