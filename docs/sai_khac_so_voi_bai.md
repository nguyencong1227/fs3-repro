# Sai khác so với bài báo

Tài liệu này liệt kê (1) những chỗ cài đặt khác bài/code tác giả và (2) những kết quả không khớp. Số liệu lấy từ
`results/ket_qua_tai_hien_day_du.csv` và `results/raw/runs3/summary.txt`; chi tiết đầy đủ ở `docs/bao_cao_tai_hien.md`.

## 1. Khác biệt về cài đặt

| Hạng mục | Bài báo / code tác giả | Repo này | Ảnh hưởng |
|---|---|---|---|
| Code chạy | 3 script `contrastive_learning.py` → `embeddingVectors.py` → `Faiss.py`, không chạy được nguyên trạng (biến `X_valtest`, `x` chưa định nghĩa; tên model lệch; bắt buộc GPU) | Gộp vào `fs3 run`, chỉ sửa lỗi làm dừng chương trình | Không đổi thuật toán |
| FAISS | faiss-gpu 1.7.3 | faiss-cpu 1.15.1, `IndexFlatL2` | Tìm kiếm chính xác, kết quả như nhau |
| Phiên bản thư viện | torch 1.13.1, pandas 1.3.5, numpy 1.21.6, sklearn 1.0.2 | torch 2.14.1, pandas 1.5.3, numpy 1.26.4, sklearn 1.2.2; pytorch-widedeep 1.2.1 và pytorch-metric-learning 2.1.0 đúng bản gốc | Có thể lệch nhỏ ở chữ số cuối |
| Tiền xử lý | `TabPreprocessor.fit_transform` riêng trên từng tập (few-shot, valtest, train, test); LabelEncode Sport/Dport riêng từng tập | Hai chế độ: `--prep faithful` (y hệt tác giả) và `--prep fit_once` (fit một lần trên train) | Quyết định kết quả trên IIoT chia thời gian và BoT (mục 2) |
| Encoder Pha 1 | Chỉ có `Tabmlp_EM70.pt` cho EHMS | IIoT/BoT/biến thể EHMS: tự huấn luyện TabMlp [200,100] (EHMS [200,70]), `masked_prob=0.2`, 5 epoch batch 1024 (EHMS 50 epoch batch 128) | **Giả định** — bài không công bố |
| Split IIoT | Câu chữ: “sắp theo thời gian, 80% đầu làm train”; Bảng 2 lại khớp chia phân tầng | `strat` (phân tầng), `time` (toàn cục — test chỉ còn normal), `time_class` (80/20 theo thời gian trong từng lớp — khớp cả câu chữ lẫn Bảng 2) | Xem mục 2 |
| Split BoT-IoT | File Training/Testing chính thức của bản 5% 10-best | Chỉ có file gộp `UNSW_2018_IoT_Botnet_Final_10_Best.csv` → tự chia phân tầng 80/20 rồi 80/20 (rs=42); cỡ tập khớp bài, lớp hiếm lệch vài dòng | Split chính thức **chưa chạy** (thiếu file) |
| Tập few-shot | Bài: lấy từ 20% train; code: `train.groupby(Label).sample(S)` | Theo code (toàn bộ train); `--fs_from_sub` để theo câu chữ bài | Không đổi kết quả (0,917 vs 0,917 trên IIoT) |
| Early stopping IIoT/BoT | Loss trên toàn bộ valtest | `--val_max 1306`: tập con phân tầng 1.306 dòng của valtest (bằng cỡ valtest EHMS) | Tiết kiệm thời gian; không thấy ảnh hưởng |
| Số lần chạy | 5 lần mỗi shot | EHMS 20 lần (5 lần đầu = giao thức bài), IIoT/BoT 5 lần; BoT tháng 10 chỉ 3 lần/shot | BoT tháng 10: **tạm thời** |
| Baseline | Không có code | Cài lại 13 phương pháp bằng PyTorch theo repo gốc từng bài; 1 seed (một số 5 seed) | DBN-IDS của repo gốc không huấn luyện lớp Linear cuối → thêm biến thể `DBN-IDS-fcfix` (không có trong bài) |
| Giả định baseline | Không ghi | N=100.000 cho SMOTE (DBN), đặc trưng chung cho PB-DID, batch 1024 cho CNN-BiLSTM trên IIoT/BoT, valtest lấy từ split FS3 | **Giả định** |
| Số luồng CPU | — | Mặc định 6 (máy dùng chung); các lần chạy gốc dùng 8 (runs/), 6 (runs2/, runs_bl/), 2 (runs3/) | Có thể lệch ở chữ số cuối |

## 2. Kết quả không khớp

1. **EHMS — khớp với tiền xử lý fit một lần**: F1 5-shot 0,9660 ± 0,0262 / 10-shot 0,9914 ± 0,0069 (bài 0,9801 / 0,9809).
   Với tiền xử lý y hệt tác giả, 5-shot không ổn định (0,8409 ± 0,2545; 3/20 lần sụp).
2. **EHMS phụ thuộc rò rỉ nhãn qua SrcMac** (SrcMac trùng 100% với nhãn): hoán vị SrcMac → 0,7589 / 0,7887; bỏ MAC/IP → 0,7675 / 0,7854.
   Baseline bỏ MAC/IP khớp bài đến < 0,01 F1 ở 9/13 phương pháp → baseline trong bài nhiều khả năng chạy **không** có MAC/IP còn FS3 có.
3. **IIoT/BoT — cao hơn bài khi tiền xử lý fit một lần**: IIoT 0,9169 / 0,9191 (bài 0,7017 / 0,7144); BoT 0,8521 / 0,9036 (bài 0,5960 / 0,6046).
   Baseline cũng cao hơn bài cùng chiều (trung vị +0,28 F1 trên IIoT, +0,17 trên BoT).
4. **IIoT chia thời gian trong từng lớp + tiền xử lý tác giả** (cấu hình gần bài nhất): baseline trở về đúng mức bài
   (trung vị chênh lệch +0,00, MAE 0,061, 9/13 baseline lệch < 0,1) và **FS3 xếp hạng 1/14** như bài; FS3 0,7987 / 0,8099, vẫn cao hơn bài ~0,10.
5. **BoT với tiền xử lý tác giả**: baseline về vùng số của bài (trung vị +0,014 khi chỉ LabelEncode IP/port riêng từng tập), nhưng **FS3 sụp**
   0,24–0,32 (bài 0,60), xếp 8/12 và 8/10. Chưa có cấu hình nào cho đồng thời FS3 ≈ 0,60 và baseline ≈ 0,42–0,59.
6. **Thứ hạng FS3 khi cùng điều kiện tiền xử lý fit một lần** (bài: hạng 1 ở mọi dataset): EHMS bỏ MAC/IP 8/14, EHMS đủ cột 11/14,
   IIoT phân tầng 7/14, IIoT thời gian/lớp 7/14, BoT 4/14 (`results/thu_hang_fs3_so_voi_baseline.csv`).
7. **Bảng 5**: với EHMS 2 lớp và k=5, trọng số sub-sampled (0,9893 / 0,9718) không bao giờ đổi được kết quả bỏ phiếu → Pha 3 trùng hệt
   “Pha 2 + KNN cổ điển”; trong bài hai dòng khác nhau, và dòng Pha 3 của Bảng 5 (0,9552) không bằng Bảng 4 (0,9801).
8. **Các giả thuyết khác đã loại trừ trên IIoT phân tầng** (FS3 giữ 0,91–0,92): encoder Pha 1 kém hơn (1 epoch / không huấn luyện), few-shot từ 20% train,
   k ∈ {1,3,10,20}, t ∈ {1e-3,1e-4,1e-6}, F1 weighted.

## 3. Chưa làm được
- BoT-IoT split chính thức (`*_10_best_Training.csv` / `*_Testing.csv`): đã có config (`bot_official`) nhưng chưa có dữ liệu.
- CNN-BiLSTM, PB-DID, CTGANSamp trên BoT với tiền xử lý tác giả đầy đủ (CNN-BiLSTM ~4 giờ/lần).
- Nhiều ô baseline chỉ 1 seed; FS3 BoT tháng 10 chỉ 3 lần/shot → số **tạm thời**.
