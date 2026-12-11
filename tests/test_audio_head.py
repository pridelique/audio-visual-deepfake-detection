import numpy as np
import pytest

from audio.ssl_features import iter_shards, load_all, parse_layers, save_shard, shard_layers
from common.metrics import eer


def _synthetic(n=600, L=4, D=16, signal_layer=2, seed=0):
    """Only one layer separates real from fake."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, L, D)).astype(np.float16)
    X[:, signal_layer, 0] += (3.0 * y).astype(np.float16)
    return X, y


def test_shard_roundtrip(tmp_path):
    a = np.ones((3, 2, 4), np.float32)
    save_shard(tmp_path / "shard_00000.npz", ["x", "y", "z"], a)
    save_shard(tmp_path / "shard_00001.npz", ["w"], a[:1] * 2)
    ids, X = load_all(tmp_path)
    assert ids.tolist() == ["x", "y", "z", "w"]
    assert X.dtype == np.float16 and X.shape == (4, 2, 4)
    assert len(list(iter_shards(tmp_path))) == 2


def test_heldout_split_unseen_attacks_balanced():
    import pandas as pd
    from audio.manifests import HELDOUT_EXCLUDE, asvspoof19_la_heldout
    rows = [{"id": f"tr{i}", "label": 1, "split": "train", "attack": "A01"} for i in range(50)]
    rows += [{"id": f"b{i}", "label": 0, "split": "test", "attack": "bonafide"} for i in range(30)]
    for a in ["A07", "A08", "A16", "A19"]:
        rows += [{"id": f"{a}_{i}", "label": 1, "split": "test", "attack": a} for i in range(40)]
    out = asvspoof19_la_heldout(pd.DataFrame(rows))
    assert set(out["split"]) == {"val"}
    assert not out["id"].str.startswith("tr").any()                 # no training clips
    assert not set(out["attack"]) & HELDOUT_EXCLUDE                  # A16/A19 dropped
    assert (out["label"] == 0).sum() == 30                           # all bona fide kept
    assert out[out.label == 1]["attack"].value_counts().to_dict() == {"A07": 15, "A08": 15}
    assert out.equals(asvspoof19_la_heldout(pd.DataFrame(rows)))     # deterministic


def test_parse_layers():
    assert parse_layers("all") == list(range(25))
    assert parse_layers("::2") == list(range(0, 25, 2)) and len(parse_layers("::2")) == 13
    assert parse_layers("::4") == [0, 4, 8, 12, 16, 20, 24]
    assert parse_layers("12,0,6") == [0, 6, 12]
    with pytest.raises(ValueError):
        parse_layers("0,25")


def test_shard_layers_recorded_and_checked(tmp_path):
    a = np.ones((2, 3, 4), np.float32)
    save_shard(tmp_path / "shard_00000.npz", ["x", "y"], a, layers=[0, 4, 8])
    assert shard_layers(tmp_path) == [0, 4, 8]
    save_shard(tmp_path / "shard_00001.npz", ["z", "w"], a, layers=[0, 2, 4])
    with pytest.raises(ValueError):
        shard_layers(tmp_path)
    with pytest.raises(ValueError):
        save_shard(tmp_path / "bad.npz", ["x", "y"], a, layers=[0, 1])


def test_lr_sweep_finds_signal_layer():
    pytest.importorskip("sklearn")
    from audio.train_head import fit_lr_sweep
    Xtr, ytr = _synthetic(seed=0)
    Xdev, ydev = _synthetic(seed=1)
    layer, _, dev_eer = fit_lr_sweep(Xtr, ytr, Xdev, ydev)
    assert layer == 2
    assert dev_eer < 0.15


def test_mlp_learns_and_weights_signal_layer():
    torch = pytest.importorskip("torch")
    from audio.train_head import fit_mlp, mlp_scores
    Xtr, ytr = _synthetic(n=2000, seed=0)
    Xdev, ydev = _synthetic(n=600, seed=1)
    model, dev_eer = fit_mlp(Xtr, ytr, Xdev, ydev, seed=0, epochs=30)
    assert dev_eer < 0.15
    assert eer(ydev, mlp_scores(model, Xdev))[0] == pytest.approx(dev_eer)
    w = torch.softmax(model.w, 0).detach().cpu().numpy()
    assert w.argmax() == 2
