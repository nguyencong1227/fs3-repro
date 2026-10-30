"""Pipeline FS3 đầy đủ (Pha 1 -> Pha 2 -> Pha 3) cho một split.

Gộp ba script của tác giả (contrastive_learning.py -> embeddingVectors.py -> Faiss.py) vào một tiến trình,
chỉ sửa các lỗi làm chương trình dừng (biến X_valtest/x chưa định nghĩa, tên file model lệch,
faiss-gpu -> faiss-cpu) và thêm các chiến lược ablation của Bảng 5.

Mỗi dòng JSONL là một (phase, shots, run, strategy):
  phase1_ssl       : encoder Pha 1 + KNN (không phụ thuộc shot, 1 lần)
  phase2_finetuned : encoder sau Pha 2 + KNN classical / inverse_class_size
  phase3_fs3       : encoder sau Pha 2 + KNN sub-sampled (FS3 đầy đủ)
"""
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from .data.io import TARGET, load_feature_cfg, load_split_fs3
from .data.preprocess import FS3Preprocessor
from .evaluation.knn import class_weights, knn_eval, subsample_index
from .models.encoder import embed, load_encoder
from .training.finetune import finetune
from .utils import JsonlWriter, set_threads


def run_fs3(args):
    set_threads(args.threads)
    cfg = load_feature_cfg(args.data_dir, args.dataset)
    CAT, CONT = cfg["cat"], cfg["cont"]
    S_ = load_split_fs3(args.data_dir)
    train, valtest, test = S_["train"], S_["valtest"], S_["test"]
    if args.val_max and len(valtest) > args.val_max:
        # tập con phân tầng của valtest chỉ để tính loss early stopping (tiết kiệm thời gian)
        from sklearn.model_selection import train_test_split
        valtest, _ = train_test_split(valtest, train_size=args.val_max, stratify=valtest[TARGET], random_state=0)
    le = LabelEncoder().fit(pd.concat([train[TARGET], valtest[TARGET], test[TARGET]]))
    y_train, y_val, y_test = le.transform(train[TARGET]), le.transform(valtest[TARGET]), le.transform(test[TARGET])
    C = len(le.classes_)
    print("classes", list(le.classes_), "train", np.bincount(y_train), "test", np.bincount(y_test), flush=True)

    port_cols = args.port_cols if args.port_cols is not None else (["Sport", "Dport"] if cfg.get("port_le") else [])
    prep = FS3Preprocessor(train, valtest, test, CAT, CONT, prep=args.prep, port_cols=port_cols, le_perset=args.le_perset)

    # ---- Pha 3: tập con 20% và trọng số
    sub_idx = subsample_index(y_train, args.percentage, random_state=10)
    y_sub = y_train[sub_idx]
    W, p_full = class_weights(y_train, y_sub, C, t=args.t, a=args.a)
    print("subsampled weights", np.round(W["subsampled"], 4), "subset counts", np.bincount(y_sub, minlength=C), flush=True)

    def evaluate(enc, X_sub, X_test_all):
        return knn_eval(embed(enc, X_sub), embed(enc, X_test_all), y_sub, y_test, W, p_full, C,
                        k=args.k, k_list=args.k_list, t_list=args.t_list, a=args.a)

    out = JsonlWriter(args.out)

    def emit(row):
        row.update(dataset=args.dataset, tag=args.tag, le_perset=args.le_perset, port_cols=port_cols,
                   fs_from_sub=args.fs_from_sub, prep=args.prep, t=args.t, k=args.k, percentage=args.percentage)
        out.write(row)

    t0 = time.time()
    X_train_all = prep(train)
    X_test_all = prep(test)
    X_sub = X_train_all[sub_idx]
    if not args.skip_phase1:  # ablation: chỉ encoder tự giám sát
        r = evaluate(load_encoder(args.pretrained), X_sub, X_test_all)
        for s, m in r.items():
            emit(dict(phase="phase1_ssl", shots=0, run=-1, strategy=s, **m))
    print("phase1 done %.1fs" % (time.time() - t0), flush=True)

    for S in args.shots:
        for run in range(args.run_start, args.runs):
            seed = 1000 * S + run
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            pool = train.iloc[sub_idx] if args.fs_from_sub else train
            if pool[TARGET].value_counts().min() >= S:
                fs = pool.groupby(TARGET).sample(S, random_state=seed)  # như tác giả: train.groupby(Label).sample(S)
            else:  # có lớp ít hơn S mẫu (split theo thời gian): lấy hết lớp đó
                fs = pool.groupby(TARGET, group_keys=False).apply(lambda g: g.sample(min(S, len(g)), random_state=seed))
            ys = le.transform(fs[TARGET])
            Xs = prep(fs)
            Xv = prep(valtest, encode_ports=False)  # script contrastive của tác giả không mã hoá cổng của valtest
            enc = load_encoder(args.pretrained)
            t1 = time.time()
            enc, hist, best = finetune(enc, Xs, ys, Xv, y_val, seed, epochs=args.epochs, patience=args.patience)
            r = evaluate(enc, X_sub, X_test_all)
            for s, m in r.items():
                emit(dict(phase="phase2_finetuned" if s != "subsampled" else "phase3_fs3", shots=S, run=run,
                          seed=seed, strategy=s, epochs_run=len(hist), best_val_loss=best,
                          train_time_s=round(time.time() - t1, 1), fewshot_index=fs.index.tolist()[:50], **m))
    print("total %.1fs" % (time.time() - t0), flush=True)
    out.close()
