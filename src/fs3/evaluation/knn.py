"""Pha 3: FAISS IndexFlatL2 trên tập con 20% train, bỏ phiếu k láng giềng có trọng số.

Chiến lược trọng số:
  classical          : W_i = 1
  inverse_class_size : W_i = 1 / n_i (n_i = số mẫu lớp i trong tập con)
  subsampled (FS3)   : W_i = max(1 - sqrt(t / p_i), a)   (Eq. 2; p_i = tỉ lệ lớp i trong toàn bộ train)
"""
import numpy as np
import pandas as pd

from .metrics import full_report, macro_prf


def subsample_index(y_train, percentage=0.2, random_state=10):
    """Cùng một tập con cho mọi lần chạy (pd.Series.sample, random_state=10 như code tác giả)."""
    sub = pd.Series(y_train).sample(frac=None, n=int(len(y_train) * percentage), random_state=random_state)
    return sub.index.values


def subsampled_weights(p_full, t, a):
    return np.maximum(1 - np.sqrt(t / p_full), a)


def class_weights(y_train, y_sub, n_classes, t=1e-4, a=0.1):
    p_full = np.bincount(y_train, minlength=n_classes) / len(y_train)
    return {
        "classical": np.ones(n_classes),
        "inverse_class_size": 1.0 / np.maximum(np.bincount(y_sub, minlength=n_classes), 1),
        "subsampled": subsampled_weights(p_full, t, a),
    }, p_full


def _counts(I, y_sub, n_classes):
    v = y_sub[I]
    return np.stack([np.bincount(r, minlength=n_classes) for r in v])


def knn_eval(E_sub, E_test, y_sub, y_test, weights, p_full, n_classes, k=5, k_list=(), t_list=(), a=0.1):
    """Trả về {strategy: report}. k_list/t_list: biến thể tính thêm từ cùng một lần tìm kiếm."""
    import faiss
    kmax = max([k] + list(k_list))
    idx = faiss.IndexFlatL2(E_sub.shape[1])
    idx.add(E_sub)
    _, I = idx.search(E_test, kmax)
    cnt = _counts(I[:, :k], y_sub, n_classes)
    res = {}
    for name, w in weights.items():
        pred = np.argmax(cnt * w, axis=1)
        res[name] = full_report(y_test, pred, n_classes)
    var = {}
    for kk in k_list:
        ck = _counts(I[:, :kk], y_sub, n_classes)
        for name, w in weights.items():
            var[f"k{kk}_{name}"] = macro_prf(y_test, np.argmax(ck * w, axis=1))
    for t in t_list:
        w = subsampled_weights(p_full, t, a)
        var[f"t{t:g}_subsampled"] = macro_prf(y_test, np.argmax(cnt * w, axis=1))
    if var:
        for name in res:
            res[name]["variants"] = var
    return res
