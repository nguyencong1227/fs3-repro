#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_DIR:=./data}" "${RAW_DIR:=./data/raw}" "${OUT_DIR:=./runs}" "${THREADS:=6}"
export DATA_DIR RAW_DIR OUT_DIR THREADS
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=   # ẩn GPU: Adam trong torch 2.x vẫn tạo CUDA context, có thể lỗi OOM trên GPU dùng chung

# Smoke test trên dữ liệu thật nhỏ (EHMS của tác giả, 1 lần 5-shot, 2 epoch Pha 2): ~1 phút CPU.
mkdir -p "$OUT_DIR/smoke"
fs3 run --dataset ehms --data_dir "$DATA_DIR/dataset" --pretrained "$DATA_DIR/pretrain/Tabmlp_EM70.pt" \
    --prep fit_once --t 1e-4 --shots 5 --runs 1 --epochs 2 --threads "$THREADS" --out "$OUT_DIR/smoke/ehms_smoke.jsonl"
