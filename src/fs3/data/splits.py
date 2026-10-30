"""Tạo split cho WUSTL-IIoT, BoT-IoT, WUSTL-EHMS (giữ nguyên logic script gốc).

Chế độ chia (--split):
  iiot strat       : phân tầng 80/20 (train+valtest)/test rồi 90/10 train/valtest, random_state=42
  iiot time        : sắp theo StartTime (ổn định), 80% đầu -> train+valtest, 20% cuối -> test
  iiot time_class  : cắt 80/20 theo thời gian bên trong từng lớp (khớp Bảng 2 của bài)
  bot  strat       : file 5% 10-best gộp; phân tầng 80/20 rồi 80/20 (random_state=42)
  bot  official    : *_Training.csv -> train/valtest (80/20 phân tầng), *_Testing.csv -> test
  --from_dir DIR   : dùng lại split có sẵn, chỉ bỏ cột (--drop)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .io import EHMS_CAT, EHMS_CONT, TARGET, load_split, read_raw_csv, write_split

IIOT_DROP = ["StartTime", "LastTime", "SrcAddr", "DstAddr", "sIpId", "dIpId", "Target"]


def _port(x):
    try:
        return float(int(str(x), 0))   # cổng dạng hex '0x...' trong BoT-IoT
    except Exception:
        return -1.0


def bot_clean(d):
    for c in ["sport", "dport"]:
        d[c] = d[c].map(_port)
    d = d.drop(columns=[c for c in d.columns if c in ["pkSeqID", "attack", "subcategory"] or str(c).startswith("Unnamed")])
    return d.rename(columns={"category": TARGET}).reset_index(drop=True)


def split_iiot(csv, mode):
    d = pd.read_csv(csv)
    if mode in ("time", "time_class"):
        d["_t"] = pd.to_datetime(d["StartTime"])
        d = d.sort_values("_t", kind="mergesort").drop(columns="_t")
    d = d.drop(columns=IIOT_DROP).rename(columns={"Traffic": TARGET})
    d = d.dropna().reset_index(drop=True)
    if mode == "time":
        n_trv = int(round(0.8 * len(d)))
        trv, te = d.iloc[:n_trv], d.iloc[n_trv:]
        vc = trv[TARGET].value_counts()
        strat = trv[TARGET] if vc.min() >= 2 else None
        tr, va = train_test_split(trv, test_size=0.1, stratify=strat, random_state=42)
    elif mode == "time_class":
        first = d.groupby(TARGET).cumcount() < (0.8 * d.groupby(TARGET)[TARGET].transform("size")).round()
        trv, te = d[first], d[~first]
        tr, va = train_test_split(trv, test_size=0.1, stratify=trv[TARGET], random_state=42)
    elif mode == "strat":
        trv, te = train_test_split(d, test_size=0.2, stratify=d[TARGET], random_state=42)
        tr, va = train_test_split(trv, test_size=0.1, stratify=trv[TARGET], random_state=42)
    else:
        raise ValueError(f"iiot không hỗ trợ split={mode}")
    cfg = dict(cat=["Proto"], cont=[c for c in d.columns if c not in ["Proto", TARGET]], port_le=False)
    return dict(train=tr, valtest=va, test=te), cfg


def split_bot_strat(csv):
    """File UNSW_2018_IoT_Botnet_Final_10_Best.csv (';', cột chỉ số đầu tiên)."""
    d = pd.read_csv(csv, sep=";", index_col=0, low_memory=False)
    print("raw", d.shape, d["category"].value_counts().to_dict(), flush=True)
    for c in ["sport", "dport"]:
        d[c] = d[c].map(_port)
    d = d.drop(columns=["pkSeqID", "attack", "subcategory"]).rename(columns={"category": TARGET}).reset_index(drop=True)
    cat = ["proto", "saddr", "daddr"]
    trv, te = train_test_split(d, test_size=0.2, stratify=d[TARGET], random_state=42)
    tr, va = train_test_split(trv, test_size=0.2, stratify=trv[TARGET], random_state=42)
    cfg = dict(cat=cat, cont=[c for c in d.columns if c not in cat + [TARGET]], port_le=False)
    return dict(train=tr, valtest=va, test=te), cfg


def split_bot_official(train_csv, test_csv):
    trv = bot_clean(read_raw_csv(train_csv))
    te = bot_clean(read_raw_csv(test_csv))
    tr, va = train_test_split(trv, test_size=0.2, stratify=trv[TARGET], random_state=42)
    cat = ["proto", "saddr", "daddr"]
    cfg = dict(cat=cat, cont=[c for c in trv.columns if c not in cat + [TARGET]], port_le=False)
    return dict(train=tr, valtest=va, test=te), cfg


def split_from_dir(from_dir, dataset):
    sp = load_split(from_dir)
    cf = os.path.join(from_dir, "fs3_cfg.json")
    cfg = None
    if os.path.exists(cf):
        cfg = json.load(open(cf))[dataset]
    elif dataset == "ehms":
        cfg = dict(cat=EHMS_CAT, cont=EHMS_CONT, port_le=True)
    return sp, cfg


def make_split(dataset, out_dir, split="strat", csv=None, train_csv=None, test_csv=None, from_dir=None, drop=()):
    """Tạo split, bỏ cột trong `drop`, ghi parquet + fs3_cfg.json vào out_dir."""
    drop = list(drop or [])
    if from_dir:
        frames, cfg = split_from_dir(from_dir, dataset)
    elif dataset == "iiot":
        frames, cfg = split_iiot(csv, split)
    elif dataset == "bot" and split == "strat":
        frames, cfg = split_bot_strat(csv)
    elif dataset == "bot" and split == "official":
        frames, cfg = split_bot_official(train_csv, test_csv)
    else:
        raise ValueError(f"tổ hợp dataset={dataset} split={split} không được hỗ trợ")
    cfg = dict(cfg)
    cfg["cat"] = [c for c in cfg["cat"] if c not in drop]
    cfg["cont"] = [c for c in cfg["cont"] if c not in drop]
    if cfg.get("port_le") and not ({"Sport", "Dport"} <= set(cfg["cont"])):
        cfg["port_le"] = False
    frames = {n: x.drop(columns=[c for c in drop if c in x.columns]).reset_index(drop=True) for n, x in frames.items()}
    cfg["dropped"] = drop
    write_split(out_dir, frames, None, dataset)
    json.dump({dataset: cfg}, open(os.path.join(out_dir, "fs3_cfg.json"), "w"))
    print("cfg", json.dumps(cfg), "n_features", len(cfg["cat"]) + len(cfg["cont"]), flush=True)
    return frames, cfg


def permute_columns(src_dir, out_dir, cols=("SrcMac",), seed=0):
    """Kiểm tra rò rỉ: hoán vị ngẫu nhiên các cột `cols` trong từng tập.

    Dùng MỘT bộ sinh numpy default_rng(seed) chung, lần lượt train -> valtest -> test
    (khớp từng byte với data_ehms_permmac đã dùng trong báo cáo). Ghi CSV, không ghi fs3_cfg.json
    để pipeline dùng cấu hình EHMS mặc định của tác giả.
    """
    sp = load_split(src_dir)
    rng = np.random.default_rng(seed)
    out = {}
    for n in ("train", "valtest", "test"):
        x = sp[n].copy()
        for c in cols:
            x[c] = rng.permutation(x[c].values)
        out[n] = x
    write_split(out_dir, out, None, None, fmt="csv")
    return out
