"""Chạy các baseline Bảng 4 trên một split và ghi JSONL (mỗi phương pháp một dòng).

Chi tiết từng phương pháp (theo repo gốc của từng bài / mục 4.3.1 của FS3):
  FNN/CNN-ORG, -RND, -Dice, -Focal : mã hoá nhãn + L2 theo cột; Adam 1e-3; early stopping theo valtest.
  FNN/CNN-CTGANSamp : CTGAN (300 epoch) riêng cho từng lớp thiểu số, sinh đến số mẫu bài nêu.
  CNN-BiLSTM        : one-hot + min-max; RandomOverSampler('minority'); 9 epoch.
  PB-DID            : dữ liệu chính + dữ liệu phụ trên các đặc trưng chung; min-max riêng từng tập; 6 epoch.
  DBN-IDS           : SMOTE + undersampling tới N=min(lớp lớn nhất, dbn_n); 5 RBM; 3 epoch fine-tune.
                      Như repo gốc, optimizer chỉ chứa tham số RBM (lớp Linear cuối giữ khởi tạo);
                      'DBN-IDS-fcfix' (không có trong bài) huấn luyện cả lớp Linear.
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder

from ..data.io import TARGET, load_feature_cfg, load_split
from ..evaluation.metrics import full_report
from ..utils import JsonlWriter, set_threads
from .losses import FOCAL, dice, focal
from .models import CNN, CNNBiLSTM, DBN, FNN, PBDID
from .preprocessing import prep_l2, prep_minmax, prep_onehot_minmax, raw_frame, to_num
from .training import fit, predict, ros

# Số mẫu mục tiêu sau CTGAN (FS3 mục 4.3.1); khớp nhãn theo tiền tố chữ thường
CTGAN_TARGET = {"bot": {"normal": 69215, "theft": 71238},
                "iiot": {"recon": 54447, "comm": 70867, "backdoor": 60231},
                "ehms": {"__minority__": 9472}}


def read_split_cfg(d):
    sp = load_split(d)
    cfg = load_feature_cfg(d, None)
    return sp, cfg["cat"], cfg["cont"]


def run_baselines(args):
    set_threads(args.threads)
    big = args.dataset != "ehms"
    BS = args.bs or (256 if big else 32)
    MAXEP = args.max_epochs or (30 if big else 100)
    ce = nn.CrossEntropyLoss()

    S, CAT, CONT = read_split_cfg(args.data_dir)
    tr, va, te = S["train"], S["valtest"], S["test"]
    if args.perset_le:  # LabelEncode riêng trong từng tập (kiểu tác giả), dùng như cột số
        for df in (tr, va, te):
            for c in args.perset_le:
                try:
                    df[c] = LabelEncoder().fit_transform(pd.to_numeric(df[c], errors="raise")).astype(float)
                except Exception:
                    df[c] = LabelEncoder().fit_transform(df[c].astype(str)).astype(float)
        CAT = [c for c in CAT if c not in args.perset_le]
        CONT = list(CONT) + [c for c in args.perset_le if c not in CONT]
    le = LabelEncoder().fit(pd.concat([tr[TARGET], va[TARGET], te[TARGET]]).astype(str))
    C = len(le.classes_)
    ytr, yva, yte = [le.transform(x[TARGET].astype(str)) for x in (tr, va, te)]
    print("setting", args.setting, "classes", list(le.classes_), "train", np.bincount(ytr, minlength=C).tolist(),
          "test", np.bincount(yte, minlength=C).tolist(), "cat", CAT, "n_cont", len(CONT), flush=True)
    Rtr, Rva, Rte = raw_frame(tr, CAT, CONT), raw_frame(va, CAT, CONT), raw_frame(te, CAT, CONT)
    NP = args.norm_perset

    def _fit(model, X, y, Xv, yv, loss=ce, bs=BS, epochs=MAXEP, params=None, early=True):
        return fit(model, X, y, Xv, yv, loss=loss, bs=bs, epochs=epochs, patience=args.patience,
                   seed=args.seed, params=params, early=early)

    out = JsonlWriter(args.out)

    def emit(method, pred, t0, **kw):
        rep = full_report(yte, pred, C)
        kw.update(f1_weighted=rep["f1_weighted"], f1_per_class=rep["f1_per_class"], cm=rep["cm"],
                  perset_le=args.perset_le, norm_perset=args.norm_perset, no_early=args.no_early, maxep=MAXEP)
        row = dict(setting=args.setting, dataset=args.dataset, method=method, precision=rep["precision"],
                   recall=rep["recall"], f1=rep["f1"], seed=args.seed, pred_counts=rep["pred_counts"],
                   time_s=round(time.time() - t0, 1), bs=BS, **kw)
        out.write(row)

    def seed_all():
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    def label_match(prefix):
        for i, c in enumerate(le.classes_):
            if str(c).lower().startswith(prefix):
                return i
        return None

    cache_dir = os.path.dirname(os.path.abspath(args.out))
    L2 = None
    for m in args.methods:
        t0 = time.time()
        seed_all()
        arch = m.split("-")[0]
        try:
            if m in ("FNN-ORG", "CNN-ORG", "FNN-RND", "CNN-RND", "FNN-Dice", "CNN-Dice", "FNN-Focal", "CNN-Focal"):
                if L2 is None:
                    L2 = prep_l2(Rtr, [Rtr, Rva, Rte], CAT, CONT, NP)
                Xtr, Xva, Xte = L2
                X, y = Xtr, ytr
                if m.endswith("RND"):
                    X, y = ros(Xtr, ytr, C, args.seed, "all")
                loss = {"ORG": ce, "RND": ce, "Dice": dice}.get(m.split("-")[1])
                if m.endswith("Focal"):
                    loss = focal(*FOCAL[args.dataset][arch])
                model = (FNN if arch == "FNN" else CNN)(X.shape[1], C)
                ep = _fit(model, X, y, Xva, yva, loss=loss, early=not args.no_early)
                emit(m, predict(model, Xte), t0, epochs=ep, n_train=len(y))
            elif m in ("FNN-CTGANSamp", "CNN-CTGANSamp"):
                cache = os.path.join(cache_dir, f"ctgan_{args.setting}.parquet")
                if os.path.exists(cache):
                    syn = pd.read_parquet(cache)
                else:
                    syn = _ctgan_synth(args, Rtr, ytr, C, CAT, le, label_match, t0)
                    syn.to_parquet(cache)
                ysyn = syn["_y"].astype(int).values
                Rbal = pd.concat([Rtr, syn.drop(columns="_y")], ignore_index=True)
                yb = np.concatenate([ytr, ysyn])
                Xb, Xva_, Xte_ = prep_l2(Rbal, [Rbal, Rva, Rte], CAT, CONT, NP)
                model = (FNN if arch == "FNN" else CNN)(Xb.shape[1], C)
                ep = _fit(model, Xb, yb, Xva_, yva)
                emit(m, predict(model, Xte_), t0, epochs=ep, n_train=len(yb), n_synthetic=int(len(ysyn)),
                     train_counts=np.bincount(yb, minlength=C).tolist())
            elif m == "CNN-BiLSTM":
                Xtr, Xva, Xte = prep_onehot_minmax(Rtr, [Rtr, Rva, Rte], CAT, CONT, NP)
                X, y = ros(Xtr, ytr, C, args.seed, "minority")
                model = CNNBiLSTM(X.shape[1], C)
                bs = 32 if not big else 1024
                ep = _fit(model, X, y, Xva, yva, bs=bs, epochs=9, early=False)
                emit(m, predict(model, Xte, bs=8192), t0, epochs=ep, n_train=len(y), bs_used=bs, n_inputs=X.shape[1])
            elif m == "PB-DID":
                Xm, ym, Xt_, n_aux, common = _pbdid_data(args, tr, te, ytr, C, CAT, CONT, le, label_match)
                model = PBDID(Xm.shape[1], C)
                ep = _fit(model, Xm, ym, None, None, bs=128, epochs=6, early=False)
                emit(m, predict(model, Xt_), t0, epochs=ep, n_train=len(ym), n_aux=n_aux, common_features=common)
            elif m in ("DBN-IDS", "DBN-IDS-fcfix"):
                from imblearn.over_sampling import SMOTE
                from imblearn.under_sampling import RandomUnderSampler
                cache = os.path.join(cache_dir, f"dbn_{args.setting}.pt")
                Xtr, Xva, Xte = prep_minmax(Rtr, [Rtr, Rva, Rte], CAT, CONT, NP, clip=True)
                cnt = np.bincount(ytr, minlength=C)
                N = int(min(cnt.max(), args.dbn_n))
                X, y = (RandomUnderSampler(sampling_strategy={k: N for k in range(C) if cnt[k] > N}, random_state=args.seed)
                        .fit_resample(Xtr, ytr) if (cnt > N).any() else (Xtr, ytr))
                small = {k: N for k in range(C) if 1 < cnt[k] < N}
                if small:
                    X, y = SMOTE(sampling_strategy=small, k_neighbors=int(min(5, min(cnt[k] for k in small) - 1)),
                                 random_state=args.seed).fit_resample(X, y)
                X = X.astype(np.float32)
                y = y.astype(np.int64)
                model = DBN(X.shape[1], C)
                g = torch.Generator().manual_seed(args.seed)
                if os.path.exists(cache):
                    model.load_state_dict(torch.load(cache))
                else:
                    h = torch.from_numpy(X)
                    for r in model.rbms:
                        r.fit(h, g=g)
                        h = r.ph(h).detach()
                    torch.save(model.state_dict(), cache)
                params = [q for r in model.rbms for q in r.parameters()]
                if m.endswith("fcfix"):
                    params += list(model.fc.parameters())
                ep = _fit(model, X, y, None, None, bs=128, epochs=3, early=False, params=params)
                emit(m, predict(model, Xte), t0, epochs=ep, n_train=len(y), train_counts=np.bincount(y, minlength=C).tolist())
            else:
                raise ValueError(f"phương pháp không biết: {m}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            out.write(dict(setting=args.setting, method=m, error=repr(e)), echo=False)
    print("done", flush=True)
    out.close()


def _ctgan_synth(args, Rtr, ytr, C, CAT, le, label_match, t0):
    from ctgan import CTGAN
    tgt = {}
    cnt = np.bincount(ytr, minlength=C)
    for key, n in CTGAN_TARGET[args.dataset].items():
        k = int(np.argmin(np.where(cnt > 0, cnt, np.inf))) if key == "__minority__" else label_match(key)
        if k is not None and cnt[k] > 0 and n > cnt[k]:
            tgt[k] = n - cnt[k]
    parts = []
    for k, n in tgt.items():
        sub = Rtr[ytr == k]
        if len(sub) > args.ctgan_max_rows:
            sub = sub.sample(args.ctgan_max_rows, random_state=args.seed)
        keep = [c for c in sub.columns if sub[c].nunique() > 1]
        g = CTGAN(epochs=args.ctgan_epochs, verbose=False, cuda=False)
        g.fit(sub[keep].reset_index(drop=True), discrete_columns=[c for c in CAT if c in keep])
        s = g.sample(n)
        for c in sub.columns:
            if c not in keep:
                s[c] = sub[c].iloc[0]
        s = s[list(sub.columns)]
        s["_y"] = k
        parts.append(s)
        print("ctgan class", le.classes_[k], "real", int(cnt[k]), "synthetic", n, "%.0fs" % (time.time() - t0), flush=True)
    syn = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(Rtr.columns) + ["_y"])
    for c in CAT:
        syn[c] = syn[c].astype(str)
    return syn


def _pbdid_data(args, tr, te, ytr, C, CAT, CONT, le, label_match):
    """Ghép dữ liệu phụ cho PB-DID (FS3 mục 4.3.1) trên các đặc trưng chung."""
    assert args.aux_dir, "PB-DID cần --aux_dir"
    A, acat, acont = read_split_cfg(args.aux_dir)
    atr = A["train"]
    low_main = {c.lower(): c for c in CAT + CONT}
    low_aux = {c.lower(): c for c in acat + acont}
    if {args.dataset, args.aux_dataset} == {"bot", "iiot"}:
        common = [c for c in ["proto", "mean", "min", "max"] if c in low_main and c in low_aux]
    else:
        common = [c for c in low_main if c in low_aux and c not in ("sport", "dport", "srcaddr", "dstaddr", "saddr", "daddr")]
    alab = atr[TARGET].astype(str).str.lower()
    maj = int(np.argmax(np.bincount(ytr, minlength=C)))
    if args.dataset == "bot":          # IIoT Normal/DoS/Recon -> lớp BoT
        amap = {}
        for pre in ["normal", "dos", "recon"]:
            k = label_match(pre) if pre != "dos" else next((i for i, c in enumerate(le.classes_) if str(c).lower() == "dos"), None)
            amap[pre] = k
        ay = np.array([amap["normal"] if s.startswith("normal") else amap["dos"] if s == "dos" else amap["recon"] if s.startswith("recon") else -1 for s in alab])
    elif args.dataset == "ehms":       # IIoT normal -> EHMS normal, mọi tấn công IIoT -> EHMS attack
        att = 1 - maj
        ay = np.where(alab.str.startswith("normal") | (alab == "0"), maj, att)
    else:                              # IIoT chính: các dòng Normal của EHMS -> IIoT normal (giả định)
        amaj = atr[TARGET].astype(str).value_counts().idxmax()
        ay = np.where(atr[TARGET].astype(str) == amaj, maj, -1)
    keep = ay >= 0

    def sub(df, cols_map):
        return pd.DataFrame({c: (df[cols_map[c]].astype(str) if cols_map[c] in (CAT + acat) else to_num(df[cols_map[c]])) for c in common})

    Mtr = pd.concat([sub(tr, low_main), sub(atr[keep], low_aux)], ignore_index=True)
    ym = np.concatenate([ytr, ay[keep]])
    Mte = sub(te, low_main)
    for c in common:  # cột danh mục (proto) -> mã
        if Mtr[c].dtype == object:
            mp = {v: i for i, v in enumerate(sorted(Mtr[c].unique()))}
            Mtr[c] = Mtr[c].map(mp).astype(float)
            Mte[c] = Mte[c].map(mp).fillna(len(mp)).astype(float)

    def mm(df):  # min-max riêng từng tập (code tác giả chuẩn hoá train và test riêng)
        x = df.values.astype(np.float64)
        lo, hi = x.min(0), x.max(0)
        r = hi - lo
        r[r == 0] = np.nan
        return np.nan_to_num((x - lo) / r).astype(np.float32)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ym))
    Xm, ym = mm(Mtr)[perm], ym[perm]
    Xt_ = mm(Mte)
    return Xm, ym, Xt_, int(keep.sum()), common
