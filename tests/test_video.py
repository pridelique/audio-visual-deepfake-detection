import json

import numpy as np
import pandas as pd
import pytest

from common.metrics import bootstrap_ci, eer
from video.frames import frame_table, sample_indices, square_box, video_scores
from video.manifests import celebdf, check_disjoint, dfdc_sample


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


@pytest.fixture
def cdf_tree(tmp_path):
    root = tmp_path / "Celeb-DF-v2"
    people = [f"id{i}" for i in range(20)]
    for i, a in enumerate(people):
        for k in range(3):
            _touch(root / "Celeb-real" / f"{a}_{k:04d}.mp4")
        b = people[(i + 1) % len(people)]
        for k in range(4):
            _touch(root / "Celeb-synthesis" / f"{a}_{b}_{k:04d}.mp4")
    for k in range(30):
        _touch(root / "YouTube-real" / f"{k:05d}.mp4")
    # official list marks real as 1, fake as 0
    (root / "List_of_testing_videos.txt").write_text(
        "1 Celeb-real/id0_0000.mp4\n1 YouTube-real/00000.mp4\n0 Celeb-synthesis/id3_id4_0000.mp4\n")
    return tmp_path


def test_celebdf_split_identity_disjoint(cdf_tree):
    df = celebdf(cdf_tree, val_fraction=0.2)
    assert set(df.loc[df["split"] == "test", "id"]) == {
        "cdf_Celeb-real_id0_0000", "cdf_YouTube-real_00000", "cdf_Celeb-synthesis_id3_id4_0000"}
    assert {"train", "val", "test"} <= set(df["split"])
    check_disjoint(df)
    assert df.loc[df["id"].str.contains("synthesis"), "label"].eq(1).all()
    assert df.loc[~df["id"].str.contains("synthesis"), "label"].eq(0).all()
    assert celebdf(cdf_tree, val_fraction=0.2)["split"].tolist() == df["split"].tolist()  # seeded


def test_celebdf_rejects_inconsistent_test_list(cdf_tree):
    lst = cdf_tree / "Celeb-DF-v2" / "List_of_testing_videos.txt"
    lst.write_text("1 Celeb-real/id0_0000.mp4\n1 Celeb-synthesis/id3_id4_0000.mp4\n")
    with pytest.raises(ValueError):
        celebdf(cdf_tree)


def test_check_disjoint_catches_overlap():
    df = pd.DataFrame({"split": ["train", "val"], "identities": ["id1 id2", "id2"]})
    with pytest.raises(AssertionError):
        check_disjoint(df)


def test_dfdc_sample(tmp_path):
    d = tmp_path / "train_sample_videos"
    for n in ["a.mp4", "b.mp4"]:
        _touch(d / n)
    (d / "metadata.json").write_text(json.dumps({"a.mp4": {"label": "FAKE"}, "b.mp4": {"label": "REAL"}}))
    df = dfdc_sample(tmp_path)
    assert df.set_index("id")["label"].to_dict() == {"dfdc_a": 1, "dfdc_b": 0}
    assert (df["split"] == "test").all()


def test_sample_indices_and_box():
    assert sample_indices(100, 4) == [12, 37, 62, 87]
    assert sample_indices(3, 8) == [0, 1, 2]
    assert sample_indices(0, 8) == []
    x0, y0, x1, y1 = square_box(90, 90, 110, 120, 1.3, 100, 200)
    assert x1 - x0 == y1 - y0 and 0 <= x0 and x1 <= 100


def test_frame_table_and_video_scores(tmp_path):
    vids = pd.DataFrame({"id": ["v1", "v2", "v3"], "label": [1, 0, 1]})
    for v, n in [("v1", 2), ("v2", 1), ("v3", 0)]:
        (tmp_path / v).mkdir()
        for k in range(n):
            (tmp_path / v / f"{k:02d}.jpg").write_bytes(b"")
        (tmp_path / v / "done").write_text(str(n))
    fr = frame_table(tmp_path, vids)
    assert fr["id"].tolist() == ["v1", "v1", "v2"]
    s = video_scores(fr["id"], [1.0, 3.0, -1.0], vids, fill=0.5).set_index("id")
    assert s.loc["v1", "score"] == 2.0 and s.loc["v2", "score"] == -1.0
    assert s.loc["v3", "score"] == 0.5 and bool(s.loc["v3", "no_face"])
    (tmp_path / "v3" / "done").unlink()
    with pytest.raises(FileNotFoundError):
        frame_table(tmp_path, vids)


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(200)]
    s = y + rng.normal(0, 1, 400)
    lo, hi = bootstrap_ci(y, s, "eer", n=300)
    assert lo < eer(y, s)[0] < hi and hi - lo < 0.2
    lo, hi = bootstrap_ci(y, s, "auc", n=300)
    assert 0.6 < lo < hi < 1.0
