"""Tiền xử lý cho baseline.

norm_perset=False: thống kê chuẩn hoá / bảng mã danh mục lấy từ train.
norm_perset=True : tính riêng trên TỪNG tập (kiểu code tác giả) — chế độ tái tạo được số baseline của bài
                   trên IIoT chia thời gian trong lớp.
"""
import numpy as np
import pandas as pd


def to_num(s):
    if s.dtype != object:
        return s.astype(np.float64)

    def f(x):
        try:
            return float(x)
        except Exception:
            try:
                return float(int(str(x), 0))
            except Exception:
                return -1.0
    return s.map(f).astype(np.float64)


def raw_frame(df, cat, cont):
    """Cột danh mục -> str, cột liên tục -> float."""
    o = pd.DataFrame(index=df.index)
    for c in cat:
        o[c] = df[c].astype(str)
    for c in cont:
        o[c] = to_num(df[c])
    return o


def codes(train_raw, frames, cat, cont, norm_perset=False):
    maps = {c: {v: i for i, v in enumerate(sorted(train_raw[c].unique()))} for c in cat}
    out = []
    for f in frames:
        if norm_perset:
            maps = {c: {v: i for i, v in enumerate(sorted(f[c].unique()))} for c in cat}
        m = np.zeros((len(f), len(cat) + len(cont)), np.float64)
        for j, c in enumerate(cat):
            m[:, j] = f[c].map(maps[c]).fillna(len(maps[c])).values
        for j, c in enumerate(cont):
            m[:, len(cat) + j] = f[c].values
        out.append(np.nan_to_num(m))
    return out


def prep_l2(train_raw, frames, cat, cont, norm_perset=False):
    """Mã hoá nhãn + chuẩn hoá L2 theo cột (Dina et al. 2022, eq. 1)."""
    M = codes(train_raw, [train_raw] + frames, cat, cont, norm_perset)
    nrm = np.sqrt((M[0] ** 2).sum(0))
    nrm[nrm == 0] = 1
    if norm_perset:
        def _n(x):
            n = np.sqrt((x ** 2).sum(0))
            n[n == 0] = 1
            return n
        return [(x / _n(x)).astype(np.float32) for x in M[1:]]
    return [(x / nrm).astype(np.float32) for x in M[1:]]


def prep_minmax(train_raw, frames, cat, cont, norm_perset=False, clip=False):
    M = codes(train_raw, [train_raw] + frames, cat, cont, norm_perset)
    lo, hi = M[0].min(0), M[0].max(0)
    rng = hi - lo
    rng[rng == 0] = 1
    out = [((x - lo) / rng) for x in M[1:]]
    if norm_perset:
        out = [(x - x.min(0)) / np.where(x.max(0) - x.min(0) == 0, 1, x.max(0) - x.min(0)) for x in M[1:]]
    return [(np.clip(x, 0, 1) if clip else x).astype(np.float32) for x in out]


def prep_onehot_minmax(train_raw, frames, cat, cont, norm_perset=False):
    cats = {c: sorted(train_raw[c].unique()) for c in cat}
    cont_tr = train_raw[cont].values
    lo, hi = cont_tr.min(0), cont_tr.max(0)
    rng = hi - lo
    rng[rng == 0] = 1
    out = []
    for f in frames:
        if norm_perset:
            lo, hi = f[cont].values.min(0), f[cont].values.max(0)
            rng = hi - lo
            rng[rng == 0] = 1
        parts = [np.nan_to_num((f[cont].values - lo) / rng)]
        for c in cat:
            idx = {v: i for i, v in enumerate(cats[c])}
            oh = np.zeros((len(f), len(cats[c])), np.float32)
            k = f[c].map(idx)
            ok = k.notna().values
            oh[np.where(ok)[0], k[ok].astype(int).values] = 1
            parts.append(oh)
        out.append(np.concatenate(parts, 1).astype(np.float32))
    return out
