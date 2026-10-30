#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_DIR:=./data}" "${RAW_DIR:=./data/raw}" "${OUT_DIR:=./runs}" "${THREADS:=6}"
export DATA_DIR RAW_DIR OUT_DIR THREADS
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=   # ẩn GPU: Adam trong torch 2.x vẫn tạo CUDA context, có thể lỗi OOM trên GPU dùng chung

# Bảng 4 — 13 baseline (CNN-BiLSTM trên IIoT/BoT mất nhiều giờ)
# Dùng: bash scripts/run_table4_baselines.sh [--only TÊN ...] [--dry_run]
# Máy dùng chung: kiểm tra `free -g` (>= 20 GB khả dụng) và bọc bằng scripts/guard.sh nếu cần.
fs3 exp configs/table4_baselines.yaml --keep_going "$@"
