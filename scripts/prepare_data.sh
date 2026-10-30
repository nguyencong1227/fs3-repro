#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_DIR:=./data}" "${RAW_DIR:=./data/raw}" "${OUT_DIR:=./runs}" "${THREADS:=6}"
export DATA_DIR RAW_DIR OUT_DIR THREADS
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=   # ẩn GPU: Adam trong torch 2.x vẫn tạo CUDA context, có thể lỗi OOM trên GPU dùng chung

# Tạo split + huấn luyện encoder Pha 1 cho mọi biến thể
# Dùng: bash scripts/prepare_data.sh [--only TÊN ...] [--dry_run]
# Máy dùng chung: kiểm tra `free -g` (>= 20 GB khả dụng) và bọc bằng scripts/guard.sh nếu cần.
fs3 exp configs/data_prep.yaml --keep_going "$@"
