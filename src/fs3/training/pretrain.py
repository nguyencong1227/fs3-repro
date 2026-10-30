"""Pha 1: encoder TabMlp tự giám sát bằng EncoderDecoderTrainer (masked_prob=0.2).

Repo tác giả chỉ có encoder cho EHMS (Tabmlp_EM70.pt); với IIoT/BoT (và các biến thể EHMS)
encoder được huấn luyện ở đây. Số epoch/batch không được công bố -> là giả định (xem docs).
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from ..data.io import TARGET
from ..data.preprocess import make_tab_preprocessor
from ..models.encoder import build_tabmlp


def pretrain_encoder(out_dir, dataset, hidden=(200, 100), epochs=5, bs=1024, port_cols=(), name=None):
    """Đọc split trong out_dir, huấn luyện Pha 1, lưu out_dir/<name>. Trả về đường dẫn checkpoint.

    epochs=0 lưu encoder chưa huấn luyện (khởi tạo ngẫu nhiên) — dùng cho thí nghiệm 'p1e0'.
    """
    import torch
    from pytorch_widedeep.self_supervised_training import EncoderDecoderTrainer
    cfg = json.load(open(os.path.join(out_dir, "fs3_cfg.json")))[dataset]
    cat, cont = cfg["cat"], cfg["cont"]
    tr = pd.read_parquet(os.path.join(out_dir, "trainRawData.parquet"))
    if cfg.get("port_le"):  # cùng bảng mã không chứa nhãn như pipeline --prep fit_once
        va = pd.read_parquet(os.path.join(out_dir, "valtestRawData.parquet"))
        te = pd.read_parquet(os.path.join(out_dir, "testRawData.parquet"))
        for c in ["Sport", "Dport"]:
            le = LabelEncoder().fit(pd.concat([tr[c], va[c], te[c]]).astype(str))
            tr[c] = le.transform(tr[c].astype(str))
    for c in port_cols:  # kiểu tác giả: LabelEncoder fit trên chính tập train
        tr[c] = LabelEncoder().fit_transform(tr[c])
    tp = make_tab_preprocessor(cat, cont)
    X = tp.fit_transform(tr.reset_index(drop=True)).astype(np.float32)
    enc = build_tabmlp(tp, cat, cont, hidden=hidden)
    t0 = time.time()
    trainer = EncoderDecoderTrainer(encoder=enc, masked_prob=0.2, verbose=1, device="cpu")
    if epochs > 0:
        trainer.pretrain(X, n_epochs=epochs, batch_size=bs)
    print("pretrain %.1fs" % (time.time() - t0), "X", X.shape, flush=True)
    path = os.path.join(out_dir, name or f"Tabmlp_{dataset}100.pt")
    torch.save(trainer.ed_model.cpu(), path)
    return path
