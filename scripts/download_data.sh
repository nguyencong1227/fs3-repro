#!/usr/bin/env bash
# Tải phần dữ liệu tải tự động được. Dữ liệu KHÔNG đưa vào git.
#   DATA_DIR/dataset, DATA_DIR/pretrain : split EHMS + encoder Tabmlp_EM70.pt từ repo tác giả
#   RAW_DIR/WUSTL-IIoT-2021             : wustl_iiot_2021.csv
#   RAW_DIR/BoT-IoT                     : phải tải thủ công (SharePoint UNSW), xem docs/du_lieu.md
set -euo pipefail
: "${DATA_DIR:=./data}" "${RAW_DIR:=./data/raw}"
mkdir -p "$DATA_DIR" "$RAW_DIR/WUSTL-IIoT-2021" "$RAW_DIR/BoT-IoT"

if [ ! -f "$DATA_DIR/dataset/trainRawData.csv" ]; then
  tmp=$(mktemp -d)
  git clone --depth 1 https://github.com/ayeshasdina/FS3 "$tmp/FS3"
  cp -r "$tmp/FS3/dataset" "$DATA_DIR/dataset"
  mkdir -p "$DATA_DIR/pretrain" && cp "$tmp/FS3/pretrain/Tabmlp_EM70.pt" "$DATA_DIR/pretrain/"
  rm -rf "$tmp"
fi

if [ ! -f "$RAW_DIR/WUSTL-IIoT-2021/wustl_iiot_2021.csv" ]; then
  # máy thí nghiệm không xác minh được chuỗi chứng chỉ của wustl.edu -> -k
  curl -kL -o "$RAW_DIR/WUSTL-IIoT-2021/wustl_iiot_2021.zip" https://www.cse.wustl.edu/~jain/iiot2/ftp/wustl_iiot_2021.zip
  (cd "$RAW_DIR/WUSTL-IIoT-2021" && unzip -o wustl_iiot_2021.zip)
fi

if [ ! -f "$RAW_DIR/BoT-IoT/UNSW_2018_IoT_Botnet_Final_10_Best.csv" ]; then
  echo "BoT-IoT: tải thủ công UNSW_2018_IoT_Botnet_Final_10_Best.csv (bản 5%, 10 đặc trưng tốt nhất) từ trang"
  echo "BoT-IoT của UNSW (SharePoint) vào $RAW_DIR/BoT-IoT/. Split chính thức: *_10_best_Training.csv, *_10_best_Testing.csv."
fi
echo "Kiểm tra: md5/kích thước trong docs/du_lieu.md và docs/checkpoints.md"
