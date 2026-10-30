# Tải dữ liệu

Xem `docs/du_lieu.md` để biết nguồn, kích thước và cách chia. Tóm tắt:

1. `bash scripts/download_data.sh` — lấy split EHMS + `Tabmlp_EM70.pt` từ repo tác giả và WUSTL-IIoT-2021.
2. Tải thủ công BoT-IoT 5% 10-best (`UNSW_2018_IoT_Botnet_Final_10_Best.csv`) vào `$RAW_DIR/BoT-IoT/`.
3. `bash scripts/prepare_data.sh` — tạo split và encoder Pha 1 (hoặc tải encoder đã huấn luyện từ GitHub Release, `docs/checkpoints.md`).
