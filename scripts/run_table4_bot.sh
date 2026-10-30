#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_DIR:=./data}" "${RAW_DIR:=./data/raw}" "${OUT_DIR:=./runs}" "${THREADS:=6}"
export DATA_DIR RAW_DIR OUT_DIR THREADS
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=   # ẩn GPU: Adam trong torch 2.x vẫn tạo CUDA context, có thể lỗi OOM trên GPU dùng chung

# Bảng 4 + Bảng 5 — FS3 trên BoT-IoT (mỗi lần chạy 10–40 phút; bot_official cần dữ liệu chính thức)
# Dùng: bash scripts/run_table4_bot.sh [--only TÊN ...] [--dry_run]
# Máy dùng chung: kiểm tra `free -g` (>= 20 GB khả dụng) và bọc bằng scripts/guard.sh nếu cần.
fs3 exp configs/table4_bot.yaml --keep_going "$@"
