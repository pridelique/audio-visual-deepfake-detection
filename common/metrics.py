"""Shared metrics. Convention: label 1 = fake, higher score = more fake."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _check(labels, scores):
    y = np.asarray(labels).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError(f"labels {y.shape} and scores {s.shape} differ in length")
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN or inf")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("need both classes (0 = real, 1 = fake) present")
    return y, s


def auc(labels, scores) -> float:
    y, s = _check(labels, scores)
    return float(roc_auc_score(y, s))


def eer(labels, scores) -> tuple[float, float]:
    """Equal error rate and the threshold where it occurs.

    Interpolates between the two ROC points where FPR and FNR cross.
    """
    y, s = _check(labels, scores)
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1.0 - tpr
    diff = fpr - fnr  # goes from negative to positive along the curve
    i = int(np.argmax(diff >= 0))
    if i == 0:
        return float(fpr[0]), float(thr[0])
    d0, d1 = diff[i - 1], diff[i]
    w = d0 / (d0 - d1) if d1 != d0 else 0.0
    rate = fpr[i - 1] + w * (fpr[i] - fpr[i - 1])
    t0, t1 = thr[i - 1], thr[i]
    if not np.isfinite(t0):  # roc_curve's first threshold is +inf
        t0 = t1
    return float(rate), float(t0 + w * (t1 - t0))


def accuracy(labels, scores, threshold: float) -> float:
    y, s = _check(labels, scores)
    return float(((s >= threshold).astype(int) == y).mean())


def ece(labels, probs, n_bins: int = 15) -> float:
    """Expected calibration error for probabilities of the fake class."""
    y, p = _check(labels, probs)
    if p.min() < 0 or p.max() > 1:
        raise ValueError("ece needs probabilities in [0, 1]")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def summary(labels, scores, threshold: float | None = None) -> dict:
    """All headline numbers. With no threshold given, accuracy is reported
    at the EER threshold of this same set (marked in the output)."""
    rate, t_eer = eer(labels, scores)
    t = t_eer if threshold is None else threshold
    y = np.asarray(labels).astype(int)
    return {
        "n": int(len(y)),
        "n_fake": int(y.sum()),
        "auc": auc(labels, scores),
        "eer": rate,
        "eer_threshold": t_eer,
        "acc": accuracy(labels, scores, t),
        "acc_threshold": t,
        "acc_threshold_source": "eer_on_test" if threshold is None else "given",
    }


def bootstrap_ci(labels, scores, metric: str = "eer", n: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI for EER or AUC, resampling within each class
    so every resample keeps the test set's real/fake counts."""
    y, s = _check(labels, scores)
    fn = {"eer": lambda a, b: eer(a, b)[0], "auc": auc}[metric]
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(fn(y[idx], s[idx]))
    lo, hi = np.quantile(vals, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
