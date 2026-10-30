"""Tổng hợp JSONL kết quả thành summary.json / summary.txt (mean ± std theo cấu hình).

Khoá nhóm:
  baseline : ('BL', setting, method)
  FS3      : ('FS3', tag, strategy, shots)  — Pha 1 ghi là 'phase1_<strategy>', shots=0
"""
import collections
import glob
import json
import os

import numpy as np


def summarize(paths, verbose=False):
    rows = collections.defaultdict(list)
    errors = []
    for f in paths:
        for line in open(f):
            d = json.loads(line)
            if "error" in d:
                errors.append((f, d))
                continue
            if "method" in d:
                key = ("BL", d["setting"], d["method"], "")
            elif d["phase"] == "phase1_ssl":
                key = ("FS3", d.get("tag") or os.path.basename(f)[:-6], "phase1_" + d["strategy"], 0)
            else:
                key = ("FS3", d.get("tag") or os.path.basename(f)[:-6], d["strategy"], d["shots"])
            rows[key].append(d)
    out = []
    for k, L in sorted(rows.items(), key=lambda x: str(x[0])):
        P = np.array([[x["precision"], x["recall"], x["f1"], x.get("f1_weighted", np.nan)] for x in L])
        m, s = P.mean(0), P.std(0)
        pc = np.array([x["f1_per_class"] for x in L]).mean(0).round(3).tolist() if "f1_per_class" in L[0] else None
        var = {}
        if "variants" in L[0]:
            for vk in L[0]["variants"]:
                var[vk] = round(float(np.mean([x["variants"][vk][2] for x in L])), 4)
        out.append(dict(kind=k[0], setting=k[1], method=k[2], shots=k[3], n=len(L), P=round(m[0], 4), R=round(m[1], 4),
                        F1=round(m[2], 4), F1sd=round(s[2], 4), F1w=round(m[3], 4), f1_per_class=pc,
                        seeds=[x.get("seed") for x in L], epochs=[x.get("epochs", x.get("epochs_run")) for x in L],
                        variants=var))
    lines = [f"ERR {f} {d}" for f, d in errors]
    for o in out:
        if verbose or o["method"] in ("subsampled",) or o["kind"] == "BL" or o["method"].startswith("phase1"):
            lines.append(" ".join(str(v) for v in [o["kind"], o["setting"], o["method"], o["shots"], "n", o["n"], "P/R/F1",
                                                    o["P"], o["R"], o["F1"], "+-", o["F1sd"], "w", o["F1w"], o["f1_per_class"]]))
    return out, lines


def to_table(summary):
    """Bảng gọn với tên cột tiếng Việt (dùng cho results/)."""
    import pandas as pd
    kind_vi = {"FS3": "FS3", "BL": "Baseline"}
    rows = []
    for o in summary:
        rows.append({
            "Loại mô hình": kind_vi[o["kind"]],
            "Cấu hình (tag/setting)": o["setting"],
            "Phương pháp / chiến lược KNN": o["method"],
            "Số shot": o["shots"],
            "Số lần chạy": o["n"],
            "Precision macro (trung bình)": o["P"],
            "Recall macro (trung bình)": o["R"],
            "F1 macro (trung bình)": o["F1"],
            "Độ lệch chuẩn F1 macro": o["F1sd"],
            "F1 weighted (trung bình)": o["F1w"],
        })
    return pd.DataFrame(rows)


def run_aggregate(args):
    paths = []
    for p in args.inputs:
        paths += sorted(glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
    summary, lines = summarize(paths, verbose=args.verbose)
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=0)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write("\n".join(lines) + "\n")
    to_table(summary).to_csv(os.path.join(args.out_dir, "tong_hop_ket_qua.csv"), index=False, encoding="utf-8-sig")
    print("\n".join(lines))
    print(f"đã ghi {len(summary)} nhóm vào {args.out_dir}")
