"""Đọc/ghi các split {train,valtest,test}RawData.{parquet,csv} và cấu hình cột fs3_cfg.json."""
import json
import os

import pandas as pd

TARGET = "Label"
SPLITS = ("train", "valtest", "test")

# Cột của WUSTL-EHMS theo code tác giả (contrastive_learning.py)
EHMS_CAT = ["SrcAddr", "DstAddr", "SrcMac", "DstMac"]
EHMS_CONT = ["Sport", "Dport", "SrcBytes", "DstBytes", "SrcLoad", "DstLoad", "SrcGap", "DstGap", "SIntPkt",
             "DIntPkt", "SIntPktAct", "DIntPktAct", "SrcJitter", "DstJitter", "sMaxPktSz", "dMaxPktSz",
             "sMinPktSz", "dMinPktSz", "Dur", "Trans", "TotPkts", "TotBytes", "Load", "Loss", "pLoss",
             "pSrcLoss", "pDstLoss", "Rate", "Packet_num", "Temp", "SpO2", "Pulse_Rate", "SYS", "DIA",
             "Heart_rate", "Resp_Rate", "ST"]
DEFAULT_CFG = {"ehms": dict(cat=EHMS_CAT, cont=EHMS_CONT, port_le=True)}


def read_table(path):
    """parquet hoặc csv (csv của tác giả có cột chỉ số ở vị trí 0)."""
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, index_col=0)


def read_raw_csv(path):
    """CSV gốc: tự nhận dấu phân cách ';' hoặc ','."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    with open(path) as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def load_split(data_dir):
    """Trả về dict train/valtest/test. Ưu tiên parquet, nếu không có thì csv."""
    out = {}
    for n in SPLITS:
        f = os.path.join(data_dir, f"{n}RawData.parquet")
        out[n] = read_table(f) if os.path.exists(f) else read_table(os.path.join(data_dir, f"{n}RawData.csv"))
    return out


def load_split_fs3(data_dir):
    """Cách đọc của pipeline FS3: định dạng quyết định theo trainRawData.parquet."""
    ext = ".parquet" if os.path.exists(os.path.join(data_dir, "trainRawData.parquet")) else ".csv"
    return {n: read_table(os.path.join(data_dir, f"{n}RawData{ext}")) for n in SPLITS}


def load_feature_cfg(data_dir, dataset=None):
    """Đọc fs3_cfg.json; nếu thiếu thì dùng cấu hình EHMS mặc định của tác giả.

    dataset=None: lấy mục đầu tiên (cách của baseline); ngược lại lấy đúng khoá dataset (cách của FS3).
    """
    cfg_all = {k: dict(v) for k, v in DEFAULT_CFG.items()}
    f = os.path.join(data_dir, "fs3_cfg.json")
    if os.path.exists(f):
        loaded = json.load(open(f))
        if dataset is None:
            return list(loaded.values())[0]
        cfg_all.update(loaded)
    elif dataset is None:
        return dict(cat=EHMS_CAT, cont=EHMS_CONT)
    return cfg_all[dataset]


def write_split(out_dir, frames, cfg, dataset, fmt="parquet", verbose=True):
    """Ghi {train,valtest,test}RawData.<fmt> và (nếu cfg khác None) fs3_cfg.json."""
    os.makedirs(out_dir, exist_ok=True)
    for n in SPLITS:
        x = frames[n]
        if fmt == "parquet":
            x.to_parquet(os.path.join(out_dir, f"{n}RawData.parquet"))
        else:
            x.to_csv(os.path.join(out_dir, f"{n}RawData.csv"))
        if verbose:
            print(n, len(x), x[TARGET].value_counts().sort_index().to_dict(), flush=True)
    if cfg is not None:
        json.dump({dataset: cfg}, open(os.path.join(out_dir, "fs3_cfg.json"), "w"))
