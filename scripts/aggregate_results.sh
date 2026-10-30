#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_DIR:=./data}" "${RAW_DIR:=./data/raw}" "${OUT_DIR:=./runs}" "${THREADS:=6}"
export DATA_DIR RAW_DIR OUT_DIR THREADS
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=   # ẩn GPU: Adam trong torch 2.x vẫn tạo CUDA context, có thể lỗi OOM trên GPU dùng chung

# Tổng hợp mọi JSONL trong $OUT_DIR/{runs,runs2,runs_bl,runs3} -> results/tong_hop/ (Bảng 4, Bảng 5, baseline)
# Để tổng hợp lại từ JSONL gốc đi kèm repo: OUT_DIR=results/raw bash scripts/aggregate_results.sh
fs3 exp configs/aggregate.yaml "$@"
