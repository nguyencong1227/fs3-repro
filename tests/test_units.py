import numpy as np
import pandas as pd

from fs3.evaluation.knn import class_weights, subsampled_weights
from fs3.experiments import to_argv
from fs3.utils import expand


def test_subsampled_weights_ehms():
    # EHMS train: Normal 10275 / Attack 1472, t=1e-4 -> giá trị viết cứng trong Faiss.py của tác giả
    y = np.array([0] * 10275 + [1] * 1472)
    W, p = class_weights(y, y[:100], 2, t=1e-4, a=0.1)
    assert np.allclose(np.round(W["subsampled"], 4), [0.9893, 0.9718])
    assert np.allclose(W["classical"], 1)


def test_weight_floor():
    assert np.allclose(subsampled_weights(np.array([1e-6, 0.5]), 1e-4, 0.1), [0.1, 1 - np.sqrt(2e-4)])


def test_expand(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "/d")
    monkeypatch.delenv("FOO_UNSET", raising=False)
    assert expand("${DATA_DIR}/x") == "/d/x"
    assert expand("${FOO_UNSET:-7}") == "7"


def test_to_argv():
    argv = to_argv(dict(shots=[5, 10], fs_from_sub=True, le_perset=False, t=1e-5, tag=None))
    assert argv == ["--shots", "5", "10", "--fs_from_sub", "--t", "1e-05"]


def test_time_class_split(raw_iiot_csv, tmp_path):
    from fs3.data.splits import make_split
    frames, cfg = make_split("iiot", str(tmp_path), split="time_class", csv=raw_iiot_csv)
    te = frames["test"]["Label"].value_counts()
    assert te.to_dict() == {"normal": 60, "DoS": 12, "Reconn": 8}       # 20% cuối mỗi lớp
    assert cfg["cat"] == ["Proto"] and "StartTime" not in cfg["cont"]
    raw = pd.read_csv(raw_iiot_csv)
    assert len(frames["train"]) + len(frames["valtest"]) + len(frames["test"]) == len(raw)


def test_permute_deterministic(raw_iiot_csv, tmp_path):
    from fs3.data.splits import make_split, permute_columns
    make_split("iiot", str(tmp_path / "s"), split="strat", csv=raw_iiot_csv)
    a = permute_columns(str(tmp_path / "s"), str(tmp_path / "p1"), cols=["Proto"], seed=0)
    b = permute_columns(str(tmp_path / "s"), str(tmp_path / "p2"), cols=["Proto"], seed=0)
    for n in a:
        assert (a[n]["Proto"].values == b[n]["Proto"].values).all()
        assert sorted(a[n]["Proto"]) == sorted(pd.read_parquet(tmp_path / "s" / f"{n}RawData.parquet")["Proto"])
