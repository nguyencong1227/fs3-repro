#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_DIR:=./data}" "${RAW_DIR:=./data/raw}" "${OUT_DIR:=./runs}" "${THREADS:=6}"
export DATA_DIR RAW_DIR OUT_DIR THREADS
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=   # ẩn GPU: Adam trong torch 2.x vẫn tạo CUDA context, có thể lỗi OOM trên GPU dùng chung

# Toàn bộ quy trình theo thứ tự. Rất lâu (nhiều ngày CPU) — nên chạy từng bảng.
bash scripts/prepare_data.sh
bash scripts/run_table4_ehms.sh
bash scripts/run_table4_iiot.sh
bash scripts/run_table4_bot.sh
bash scripts/run_table4_baselines.sh
bash scripts/aggregate_results.sh
