"""Giao diện dòng lệnh `fs3`.

  fs3 prepare    tạo split (+ huấn luyện encoder Pha 1)          [fs3_prep2.py / fs3_prep.py cũ]
  fs3 permute    hoán vị cột (kiểm tra rò rỉ SrcMac của EHMS)
  fs3 run        pipeline FS3 3 pha trên một split               [fs3_run.py cũ]
  fs3 baselines  13 baseline của Bảng 4                          [fs3_baselines.py cũ]
  fs3 aggregate  tổng hợp JSONL -> summary.json/txt + CSV         [fs3_agg3.py cũ]
  fs3 exp        chạy danh sách thí nghiệm trong configs/*.yaml
"""
import argparse
import sys

from . import __version__


def _add_prepare(sp):
    p = sp.add_parser("prepare", help="tạo split và/hoặc huấn luyện encoder Pha 1",
                      description="Tạo {train,valtest,test}RawData.parquet + fs3_cfg.json; --stage pretrain huấn luyện "
                                  "TabMlp tự giám sát (EncoderDecoderTrainer, masked_prob=0.2).")
    p.add_argument("--dataset", required=True, choices=["iiot", "bot", "ehms"])
    p.add_argument("--stage", default="both", choices=["split", "pretrain", "both"])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--csv", help="CSV gốc (iiot: wustl_iiot_2021.csv; bot strat: UNSW_2018_IoT_Botnet_Final_10_Best.csv)")
    p.add_argument("--train_csv", help="bot official: *_10_best_Training.csv")
    p.add_argument("--test_csv", help="bot official: *_10_best_Testing.csv")
    p.add_argument("--split", default="strat", choices=["strat", "time", "time_class", "official"])
    p.add_argument("--from_dir", help="dùng lại split có sẵn (csv/parquet), chỉ bỏ cột --drop")
    p.add_argument("--drop", nargs="*", default=[], help="cột bị bỏ khỏi tập đặc trưng (biến thể chống rò rỉ)")
    p.add_argument("--hidden", type=int, nargs="+", default=[200, 100])
    p.add_argument("--epochs", type=int, default=5, help="0 = lưu encoder chưa huấn luyện")
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--port_cols", nargs="*", default=[], help="LabelEncode trên train trước khi pretrain (kiểu tác giả)")
    p.add_argument("--name", default=None, help="tên file encoder (mặc định Tabmlp_<dataset>100.pt)")


def _add_permute(sp):
    p = sp.add_parser("permute", help="hoán vị ngẫu nhiên cột trong từng tập (kiểm tra rò rỉ nhãn)")
    p.add_argument("--src_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cols", nargs="+", default=["SrcMac"])
    p.add_argument("--seed", type=int, default=0)


def _add_run(sp):
    p = sp.add_parser("run", help="chạy FS3 (Pha 1 -> Pha 2 -> Pha 3) và ghi JSONL")
    p.add_argument("--dataset", default="ehms")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--pretrained", required=True, help="checkpoint encoder Pha 1 (.pt)")
    p.add_argument("--shots", type=int, nargs="+", default=[5, 10])
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--run_start", type=int, default=0)
    p.add_argument("--skip_phase1", action="store_true")
    p.add_argument("--prep", default="faithful", choices=["faithful", "fit_once"])
    p.add_argument("--t", type=float, default=1e-4, help="ngưỡng t trong W_i = max(1 - sqrt(t/p_i), a)")
    p.add_argument("--a", type=float, default=0.1)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--percentage", type=float, default=0.2, help="tỉ lệ train dùng làm chỉ mục KNN")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--val_max", type=int, default=0, help="0 = toàn bộ valtest; khác 0: tập con phân tầng cho loss early stopping")
    p.add_argument("--out", default="results.jsonl")
    p.add_argument("--port_cols", nargs="*", default=None,
                   help="cột LabelEncode (riêng từng tập nếu faithful); mặc định Sport/Dport khi cfg port_le")
    p.add_argument("--fs_from_sub", action="store_true", help="lấy tập S-shot từ tập con 20%% (câu chữ bài) thay vì toàn bộ train")
    p.add_argument("--k_list", type=int, nargs="*", default=[])
    p.add_argument("--t_list", type=float, nargs="*", default=[])
    p.add_argument("--tag", default="")
    p.add_argument("--le_perset", action="store_true", help="với fit_once: vẫn LabelEncode port_cols riêng từng tập")


def _add_baselines(sp):
    from .baselines import ALL_METHODS
    p = sp.add_parser("baselines", help="chạy các baseline Bảng 4 và ghi JSONL")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--dataset", required=True, choices=["ehms", "iiot", "bot"])
    p.add_argument("--setting", required=True, help="tên thiết lập (khoá cache CTGAN/DBN và nhóm tổng hợp)")
    p.add_argument("--methods", nargs="+", default=ALL_METHODS)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--bs", type=int, default=0, help="0 = 32 (EHMS) / 256 (IIoT, BoT)")
    p.add_argument("--max_epochs", type=int, default=0, help="0 = 100 (EHMS) / 30 (IIoT, BoT)")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--aux_dir", default=None, help="thư mục split của dữ liệu phụ cho PB-DID")
    p.add_argument("--aux_dataset", default=None)
    p.add_argument("--ctgan_epochs", type=int, default=300)
    p.add_argument("--ctgan_max_rows", type=int, default=20000)
    p.add_argument("--dbn_n", type=int, default=100000)
    p.add_argument("--perset_le", nargs="*", default=[], help="cột LabelEncode riêng trong từng tập (kiểu tác giả), dùng như số")
    p.add_argument("--norm_perset", action="store_true", help="thống kê chuẩn hoá / bảng mã danh mục tính riêng từng tập")
    p.add_argument("--no_early", action="store_true", help="huấn luyện đúng max_epochs, không dừng sớm")


def _add_aggregate(sp):
    p = sp.add_parser("aggregate", help="tổng hợp các file JSONL")
    p.add_argument("inputs", nargs="+", help="file .jsonl hoặc thư mục chứa *.jsonl")
    p.add_argument("--out_dir", required=True)
    p.add_argument("-v", "--verbose", action="store_true", help="in mọi chiến lược KNN, không chỉ sub-sampled")


def _add_exp(sp):
    p = sp.add_parser("exp", help="chạy các thí nghiệm khai báo trong một file YAML")
    p.add_argument("config")
    p.add_argument("--only", nargs="+", help="chỉ chạy các thí nghiệm có tên này")
    p.add_argument("--list", action="store_true", help="liệt kê thí nghiệm rồi thoát")
    p.add_argument("--dry_run", action="store_true", help="in lệnh, không chạy")
    p.add_argument("--keep_going", action="store_true", help="tiếp tục khi một thí nghiệm lỗi")


def build_parser():
    ap = argparse.ArgumentParser(prog="fs3", description="Tái hiện FS3 (ACSAC 2023): few-shot + tự giám sát cho IDS IoT.")
    ap.add_argument("--version", action="version", version=f"fs3 {__version__}")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for f in (_add_prepare, _add_permute, _add_run, _add_baselines, _add_aggregate, _add_exp):
        f(sp)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        import numpy as np
        import torch
        torch.set_num_threads(args.threads)
        torch.manual_seed(0)
        np.random.seed(0)
        if args.stage in ("split", "both"):
            from .data.splits import make_split
            make_split(args.dataset, args.out_dir, split=args.split, csv=args.csv, train_csv=args.train_csv,
                       test_csv=args.test_csv, from_dir=args.from_dir, drop=args.drop)
        if args.stage in ("pretrain", "both"):
            from .training.pretrain import pretrain_encoder
            pretrain_encoder(args.out_dir, args.dataset, hidden=args.hidden, epochs=args.epochs, bs=args.bs,
                             port_cols=args.port_cols, name=args.name)
    elif args.cmd == "permute":
        from .data.splits import permute_columns
        permute_columns(args.src_dir, args.out_dir, cols=args.cols, seed=args.seed)
    elif args.cmd == "run":
        from .pipeline import run_fs3
        run_fs3(args)
    elif args.cmd == "baselines":
        from .baselines.runner import run_baselines
        run_baselines(args)
    elif args.cmd == "aggregate":
        from .aggregate import run_aggregate
        run_aggregate(args)
    elif args.cmd == "exp":
        from .experiments import run_experiments
        run_experiments(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
