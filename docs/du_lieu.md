# Dữ liệu

Dữ liệu **không** nằm trong git. Đặt biến môi trường:

```bash
export RAW_DIR=/đường/dẫn/csv_gốc      # CSV gốc tải về
export DATA_DIR=/đường/dẫn/data        # split đã chuẩn bị + encoder
export OUT_DIR=/đường/dẫn/runs         # kết quả JSONL
```

## Nguồn

| Bộ dữ liệu | File cần có | Nguồn | Ghi chú |
|---|---|---|---|
| WUSTL-EHMS-2020 (split của tác giả) | `$DATA_DIR/dataset/{train,valtest,test}RawData.csv`, `y_*.csv`; `$DATA_DIR/pretrain/Tabmlp_EM70.pt` | thư mục `dataset/` và `pretrain/` của repo tác giả https://github.com/ayeshasdina/FS3 | 11.747 / 1.306 / 3.265 dòng; khớp Bảng 1 (Normal 10.275 / Attack 1.472; test 2.855 / 410) |
| WUSTL-EHMS-2020 (file gốc, chỉ để đối chiếu) | — | https://www.cse.wustl.edu/~jain/ehms/ftp/wustl-ehms-2020_with_attacks_categories.csv | 16.318 dòng = 11.747 + 1.306 + 3.265 |
| WUSTL-IIoT-2021 | `$RAW_DIR/WUSTL-IIoT-2021/wustl_iiot_2021.csv` | https://www.cse.wustl.edu/~jain/iiot2/ftp/wustl_iiot_2021.zip | zip 106 MB, csv 410 MB, 1.194.464 dòng; chứng chỉ SSL của wustl.edu có thể phải tải bằng `curl -k` |
| BoT-IoT 5% (10 đặc trưng tốt nhất) | `$RAW_DIR/BoT-IoT/UNSW_2018_IoT_Botnet_Final_10_Best.csv` | SharePoint UNSW (trang BoT-IoT dataset) — tải thủ công | 517 MB, 3.668.522 dòng = hợp Training (2.934.817) + Testing (733.705) |
| BoT-IoT split chính thức (chưa dùng) | `$RAW_DIR/BoT-IoT/UNSW_2018_IoT_Botnet_Final_10_best_Training.csv`, `..._Testing.csv` | SharePoint UNSW | chưa có trên máy thí nghiệm → `bot_official` chưa chạy |

`scripts/download_data.sh` tải phần tự động được (repo tác giả, WUSTL-IIoT) và in hướng dẫn cho BoT-IoT.

## Chuẩn bị split

```bash
fs3 exp configs/data_prep.yaml --list          # xem các bước
fs3 exp configs/data_prep.yaml --only iiot_strat iiot_timecls bot_strat
```

| Thư mục trong `$DATA_DIR` | Tạo bởi (tên thí nghiệm) | Cách chia / biến thể | Cỡ train / test |
|---|---|---|---|
| `dataset/` | tác giả | phân tầng ngẫu nhiên (không có timestamp) | 11.747 / 3.265 |
| `data_iiot/` | `iiot_strat` | phân tầng 80/20 rồi 90/10 (rs=42); bỏ StartTime, LastTime, SrcAddr, DstAddr, sIpId, dIpId, Target; 41 đặc trưng | 860.013 / 238.893 |
| `data_iiot_time/` | `iiot_time` | thời gian toàn cục: test 100% normal (suy biến) | — / 238.893 |
| `data_iiot_timecls/` | `iiot_timecls` | 80% đầu theo StartTime của **từng lớp** → train+valtest | train Backdoor 153, CommInj 186, DoS 56.380, Reconn 5.933, normal 797.361; test 42 / 52 / 15.661 / 1.648 / 221.490 |
| `data_bot/` | `bot_strat` | phân tầng 80/20 rồi 80/20 (rs=42); cột danh mục proto/saddr/daddr; cổng hex → số | train 2.347.853 / test 733.705 |
| `data_bot_noip/`, `data_bot_noipport/` | `bot_noip`, `bot_noipport` | như `data_bot`, bỏ IP (và cổng) | như trên |
| `data_ehms_ownp1/`, `data_ehms_noleak/` | `ehms_ownp1`, `ehms_noleak` | split tác giả; noleak bỏ SrcAddr/DstAddr/SrcMac/DstMac | 11.747 / 3.265 |
| `data_ehms_permmac/` | `ehms_permmac` | SrcMac hoán vị bằng `numpy.random.default_rng(0)` dùng chung, lần lượt train → valtest → test (đã kiểm tra trùng khớp từng giá trị với bản dùng trong báo cáo) | 11.747 / 3.265 |
| `data_iiot_p1e1/`, `data_iiot_p1e0/`, `data_iiot_timecls_p1e0/` | `iiot_p1e1`, `iiot_p1e0`, `iiot_timecls_p1e0` | dùng lại split, encoder 1 epoch / không huấn luyện | — |

Mỗi thư mục có `fs3_cfg.json` (cột danh mục `cat`, cột liên tục `cont`, `port_le`, cột đã bỏ). Thư mục không có file này
(EHMS của tác giả, `data_ehms_permmac`) dùng cấu hình EHMS mặc định trong `fs3.data.io.DEFAULT_CFG`.

## Rò rỉ nhãn cần biết
- **EHMS**: nhãn được gán theo SrcMac và SrcMac là một đặc trưng danh mục → trùng 100% với nhãn trên mọi tập. SrcAddr, DstAddr, DstMac chỉ có 1 giá trị.
- **BoT-IoT**: saddr/daddr gần như xác định lớp, nhưng bỏ IP/port không làm F1 giảm đáng kể (đặc trưng thống kê đã tách lớp tốt).
