"""Chạy danh sách thí nghiệm khai báo trong configs/*.yaml.

Mỗi file YAML có dạng:
  experiments:
    - name: ehms_fit_once
      cmd: run                # một trong: prepare | permute | run | baselines | aggregate
      args: {dataset: ehms, data_dir: "${DATA_DIR}/ehms_author", ...}
Giá trị chuỗi được mở rộng ${VAR} / ${VAR:-mặc_định} (DATA_DIR, RAW_DIR, OUT_DIR, THREADS).
Mỗi thí nghiệm chạy trong một tiến trình con riêng (`python -m fs3.cli <cmd> ...`) để trạng thái
ngẫu nhiên và bộ nhớ độc lập như các script gốc.
"""
import shlex
import subprocess
import sys

import yaml

from .utils import expand


def to_argv(args):
    argv = []
    for k, v in (args or {}).items():
        flag = "--" + k
        if isinstance(v, bool):
            if v:
                argv.append(flag)
        elif isinstance(v, (list, tuple)):
            argv.append(flag)
            argv += [str(expand(x)) for x in v]
        elif v is None:
            continue
        else:
            argv += [flag, str(expand(v))]
    return argv


def load_experiments(path):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    return cfg.get("experiments", [])


def run_experiments(args):
    exps = load_experiments(args.config)
    if args.only:
        names = set(args.only)
        exps = [e for e in exps if e["name"] in names]
        missing = names - {e["name"] for e in exps}
        if missing:
            sys.exit(f"không tìm thấy thí nghiệm: {sorted(missing)}")
    if args.list:
        for e in exps:
            print(f"{e['name']:32s} {e['cmd']:10s} {e.get('note', '')}")
        return
    for e in exps:
        argv = [sys.executable, "-m", "fs3.cli", e["cmd"]] + to_argv(e.get("args"))
        print(f"== [{e['name']}] " + " ".join(shlex.quote(a) for a in argv), flush=True)
        if args.dry_run:
            continue
        rc = subprocess.call(argv)
        if rc != 0:
            print(f"!! [{e['name']}] lỗi rc={rc}", flush=True)
            if not args.keep_going:
                sys.exit(rc)
