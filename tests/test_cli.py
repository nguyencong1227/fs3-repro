"""Smoke test end-to-end qua CLI trên dữ liệu giả (vài trăm dòng, 1 epoch)."""
import json
import subprocess
import sys

import pytest


def cli(*args):
    r = subprocess.run([sys.executable, "-m", "fs3.cli", *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def test_help():
    assert "prepare" in cli("--help")
    for sub in ["prepare", "permute", "run", "baselines", "aggregate", "exp"]:
        assert "usage" in cli(sub, "--help")


def test_exp_list():
    out = cli("exp", "configs/table4_iiot.yaml", "--list")
    assert "iiot_timecls_auth" in out


@pytest.fixture(scope="module")
def prepared(raw_iiot_csv, tmp_path_factory):
    d = tmp_path_factory.mktemp("data_iiot")
    cli("prepare", "--dataset", "iiot", "--stage", "both", "--split", "time_class", "--csv", raw_iiot_csv,
        "--out_dir", d, "--epochs", "1", "--bs", "64", "--threads", "1")
    assert (d / "Tabmlp_iiot100.pt").exists()
    return d


@pytest.mark.parametrize("prep", ["fit_once", "faithful"])
def test_fs3_run(prepared, tmp_path, prep):
    # shots=5: tập few-shot 15 dòng chia batch 5 (BatchNorm của TabMlp cần > 1 mẫu mỗi batch)
    out = tmp_path / "r.jsonl"
    cli("run", "--dataset", "iiot", "--data_dir", prepared, "--pretrained", prepared / "Tabmlp_iiot100.pt",
        "--prep", prep, "--port_cols", "Sport", "Dport", "--t", "1e-5", "--shots", "5", "--runs", "1", "--epochs", "1",
        "--threads", "1", "--k_list", "1", "3", "--tag", "smoke", "--out", out)
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 6                                     # 3 dòng Pha 1 + 3 dòng sau Pha 2
    assert {r["phase"] for r in rows} == {"phase1_ssl", "phase2_finetuned", "phase3_fs3"}
    assert all(0.0 <= r["f1"] <= 1.0 for r in rows)
    agg = tmp_path / "agg"
    cli("aggregate", out, "--out_dir", agg)
    assert (agg / "summary.json").exists() and (agg / "tong_hop_ket_qua.csv").exists()


def test_baselines(prepared, tmp_path):
    pytest.importorskip("imblearn")
    out = tmp_path / "bl.jsonl"
    cli("baselines", "--data_dir", prepared, "--dataset", "iiot", "--setting", "smoke", "--methods",
        "FNN-ORG", "CNN-ORG", "FNN-Focal", "FNN-RND", "FNN-Dice", "DBN-IDS", "--max_epochs", "1",
        "--dbn_n", "50", "--perset_le", "Sport", "Dport", "--norm_perset", "--threads", "1", "--out", out)
    rows = [json.loads(l) for l in open(out)]
    assert [r["method"] for r in rows] == ["FNN-ORG", "CNN-ORG", "FNN-Focal", "FNN-RND", "FNN-Dice", "DBN-IDS"]
    assert not any("error" in r for r in rows)
