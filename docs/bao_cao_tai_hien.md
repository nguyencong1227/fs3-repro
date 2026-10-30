> **Về tài liệu này.** Đây là báo cáo tái hiện gốc (bản 27/10/2026), giữ nguyên nội dung số liệu; chỉ thay đường dẫn máy
> thí nghiệm bằng tên chung: `<code gốc>/` = thư mục script trước khi đóng gói, `$RAW_DIR/` = thư mục CSV gốc.
> Đối chiếu script cũ → lệnh trong repo này:
>
> | Script cũ trong báo cáo | Thay bằng |
> |---|---|
> | `fs3_run.py` (bản cuối; `_v1/_v2/_v3` là bản cũ) | `fs3 run` (`src/fs3/pipeline.py`) |
> | `fs3_prep.py`, `fs3_prep_iiot.py`, `fs3_prep2.py` | `fs3 prepare` (`src/fs3/data/splits.py`, `src/fs3/training/pretrain.py`) |
> | tạo `data_ehms_permmac` (numpy) | `fs3 permute` |
> | `fs3_baselines.py` | `fs3 baselines` (`src/fs3/baselines/`) |
> | `fs3_agg3.py`, `fs3_aggregate.py` | `fs3 aggregate` (`src/fs3/aggregate.py`) |
> | `repro_run.sh`, `repro_run_ext.sh`, `repro_run_oct.sh`, `jobA..F.sh` | `configs/*.yaml` + `scripts/*.sh` |
> | `results_fs3.csv` | `results/ket_qua_tai_hien_day_du.csv` |
>
> Các tên `runs/`, `runs2/`, `runs_bl/`, `runs3/` vẫn là thư mục con của `$OUT_DIR`; JSONL gốc nằm trong `results/raw/`.

> **Bản cập nhật 2026-10-27**: thêm mục 14 "Lần cố gắng khớp bài (tháng 10/2026)": tiền xử lý tác giả cho cả FS3 lẫn baseline, encoder Pha 1 kém hơn, biến thể k/t/metric, nhiều seed. Các mục 1–13 giữ nguyên.
>
> **Bản cập nhật 2026-10-20**: thêm Phần mở rộng (mục 9–13) ở cuối: IIoT chia theo thời gian, bỏ cột lộ nhãn, cài lại 13 baseline Bảng 4. Riêng BoT-IoT split chính thức chưa chạy vì chưa có dữ liệu. Các mục 1–8 giữ nguyên như bản trước.

# Báo cáo tái hiện FS3 (ACSAC 2023)

**Bài báo:** Dina et al., "FS3: Few-Shot and Self-Supervised Framework for Efficient Intrusion Detection in Internet of Things Networks", ACSAC 2023.
**Kết quả cần khớp:** Bảng 4 (FS3 AVG 5-Shot / 10-Shot, Precision/Recall/F1 macro trên 3 dataset) và Bảng 5 (ablation). Đã đối chiếu số liệu với văn bản PDF (trang 8 và 10).

**Mức tái hiện: một phần.**
- WUSTL-EHMS: khớp (sai lệch F1 ≤ 0,015 khi tiền xử lý được fit một lần; với tiền xử lý y hệt code tác giả thì 10-shot khớp, còn 5-shot không ổn định).
- WUSTL-IIoT và BoT-IoT: **không khớp**. Kết quả tái hiện *cao hơn nhiều* so với bài (F1 cao hơn 0,20–0,30). Repo của tác giả chỉ có code và encoder Pha 1 cho EHMS, nên với hai dataset này phải tự viết phần chia dữ liệu và Pha 1.

## 1. Dữ liệu

| Dataset | Đường dẫn trên gx10 | Nguồn | Kích thước | Ghi chú |
|---|---|---|---|---|
| WUSTL-EHMS-2020 (split của tác giả) | <code gốc>/dataset/{train,valtest,test}RawData.csv | kèm trong repo FS3 | 11.747 / 1.306 / 3.265 dòng | Đây là dữ liệu dùng để chạy. Số dòng train/test khớp Bảng 1 (Normal 10.275 / Attack 1.472; test 2.855 / 410). |
| WUSTL-EHMS-2020 (file gốc) | $RAW_DIR/WUSTL-EHMS-2020/ | https://www.cse.wustl.edu/~jain/ehms/ftp/wustl-ehms-2020_with_attacks_categories.csv | 3,9 MB, 16.318 dòng, sha256 8359da96… | Chỉ tải về để đối chiếu (16.318 = 11.747 + 1.306 + 3.265). |
| WUSTL-IIoT-2021 | $RAW_DIR/WUSTL-IIoT-2021/ | https://www.cse.wustl.edu/~jain/iiot2/ftp/wustl_iiot_2021.zip | zip 106 MB (sha256 d80ef620…), csv 410 MB, 1.194.464 dòng | Tải trong lần chạy này bằng `curl -k`, vì gx10 không xác minh được chuỗi chứng chỉ SSL của wustl.edu. |
| BoT-IoT 5% (10 đặc trưng tốt nhất) | $RAW_DIR/BoT-IoT/UNSW_2018_IoT_Botnet_Final_10_Best.csv | người dùng tải từ SharePoint UNSW | 517 MB, 3.668.522 dòng, sha256 cf412171… | Xem mục 1.1. |

Mỗi thư mục có SOURCE.txt. $RAW_DIR/MANIFEST.md đã được bổ sung mục "FS3".

### 1.1 BoT-IoT: có đúng bản bài báo dùng không?
- Bài dùng 15 đặc trưng: 10 đặc trưng tốt nhất cộng proto, saddr, sport, daddr, dport. File người dùng cung cấp có đúng 15 cột này (cùng với pkSeqID, attack, category, subcategory). **Đúng tập đặc trưng.**
- Theo Bảng 3, test có 733.705 dòng, tức đúng kích thước file chính thức `..._10_best_Testing.csv`. Train 2.347.853 dòng = 80% của `..._10_best_Training.csv` (2.934.817 dòng). Tổng train + valtest + test = 3.668.522, **bằng đúng số dòng của file `Final_10_Best.csv`**. Như vậy file này là bản 5% đầy đủ, tức hợp của hai file Training và Testing chính thức.
- Hạn chế: file gộp không cho biết dòng nào thuộc Testing chính thức. Vì vậy tôi tự chia phân tầng (stratified): 80/20 cho (train+val)/test, sau đó 80/20 cho train/valtest (random_state=42). Kích thước từng tập khớp bài, nhưng số mẫu của lớp hiếm lệch vài dòng (test Normal 95 so với 107 trong bài, Theft 16 so với 14; train Normal 306 so với 296, Theft 50 so với 52).

### 1.2 WUSTL-IIoT: cách chia
Bài viết rằng dữ liệu được "sắp theo thời gian, 80% đầu làm train". Tuy vậy, số mẫu từng lớp trong Bảng 2 lại khớp (±1 dòng ở các lớp tấn công) với cách chia **phân tầng ngẫu nhiên**: 20% test, sau đó 10% của phần còn lại làm valtest. Ví dụ DoS: test 15.661 và train 56.379/56.380. Tỷ lệ lớp trong train và test cũng giống nhau đến 4 chữ số thập phân, điều không thể xảy ra khi chia theo thời gian. Tôi chọn cách chia phân tầng. Kết quả: train 860.013 dòng (bài: 859.909; ví dụ tính trọng số trong bài dùng 860.011), test 238.893 (bài: 238.866). Đã bỏ 6 cột như bài nêu (StartTime, LastTime, SrcAddr, DstAddr, sIpId, dIpId) và cột Target, còn lại 41 đặc trưng (bài ghi 39). Không loại bỏ outlier, vì bài không mô tả tiêu chí.

## 2. Môi trường
- Môi trường: `env `fs3``, clone từ `xg-nid` (Python 3.11, aarch64, torch 2.14.1+cu130). Mọi lần chạy dùng **CPU 8 luồng**, không dùng GPU dùng chung.
- Gói chính: pytorch-widedeep **1.2.1** (cài `--no-deps`, đúng phiên bản gốc), pytorch-metric-learning **2.1.0** (đúng bản gốc), faiss-cpu **1.15.1** (thay cho faiss-gpu 1.7.3 x86), pandas **1.5.3** (bản gốc 1.3.5; dùng 1.5.3 vì pandas 3.0 không tương thích widedeep 1.2.1), numpy 1.26.4 (bản gốc 1.21.6), scikit-learn 1.2.2 (bản gốc 1.0.2), torch 2.14.1 (bản gốc 1.13.1), torchvision 0.29.1+cu130 (cài `--no-deps`, chỉ để import widedeep), gensim, spacy, opencv-python-headless (widedeep import ở cấp module). Toàn bộ danh sách nằm ở `<code gốc>/pip_freeze_fs3.txt`.
- Encoder Pha 1 của tác giả (`pretrain/Tabmlp_EM70.pt`, toàn bộ đối tượng EncoderDecoderModel được pickle) nạp được bình thường với `torch.load(weights_only=False)`.

## 3. Code và lệnh chạy
Ba script của tác giả không chạy được nguyên trạng: `Faiss.py` dùng `X_valtest`/`y_valtest` chưa định nghĩa và bắt buộc GPU; trong `embeddingVectors.py`, `MyModel.forward` trả về biến `x` chưa định nghĩa và tên model (`tabmlp_ran5_5.pt`) khác với file mà `contrastive_learning.py` lưu (`tabmlp_ran5.pt`). Tôi gộp ba script vào `<code gốc>/fs3_run.py` và chỉ sửa những lỗi làm chương trình dừng; các chi tiết thuật toán giữ nguyên:
- Pha 2: `train.groupby(Label).sample(S)`; TripletMarginLoss(margin=0.1) + MultiSimilarityMiner(epsilon=0.1); batch 5; Adam lr=1e-3, wd=1e-6; tối đa 100 epoch; early stopping patience 30 theo loss trên valtest; giữ checkpoint tốt nhất.
- Pha 3: lấy mẫu 20% train với `random_state=10` (cùng một tập 20% cho mọi lần chạy, như bài nêu); FAISS IndexFlatL2; k=5; bỏ phiếu có trọng số. Các chiến lược: cổ điển (W=1), nghịch đảo cỡ lớp, và sub-sampled W_i = max(1 − √(t/p_i), 0.1) với t=1e-4 (EHMS) hoặc 1e-5 (IIoT, BoT). Trọng số tính ra khớp bài: EHMS [0,9893; 0,9718] (đúng giá trị viết cứng trong Faiss.py); IIoT Backdoor 0,7629 (bài: 0,7621) và DoS 0,9876 (bài: 0,9876).
- Chỉ số: Precision/Recall/F1 **macro** trên tập test (bài mục 4.1).
- Hai chế độ tiền xử lý:
  - `faithful`: y hệt code tác giả. `TabPreprocessor.fit_transform` chạy **riêng trên từng tập** (tập few-shot S×C mẫu, valtest, train, test), và Sport/Dport được LabelEncode riêng trên từng tập.
  - `fit_once`: fit một lần trên toàn bộ train rồi áp dụng cho mọi tập. Sport/Dport dùng chung một bảng mã không chứa nhãn.
- Pha 1 cho IIoT/BoT (`fs3_prep.py`, tự viết vì repo không có): TabMlp [200, 100], dropout 0.1, BatchNorm cho đặc trưng liên tục; `EncoderDecoderTrainer(masked_prob=0.2)`; 5 epoch; batch 1024; cột phân loại: IIoT là Proto, BoT là proto/saddr/daddr.

Chạy lại: `bash <code gốc>/repro_run.sh all` (hoặc `ehms` / `iiot` / `bot`). Kết quả JSONL và log nằm ở `<code gốc>/runs/`; bảng tổng hợp được ghi ra `<code gốc>/runs/results_fs3.csv`.
Số lần chạy: EHMS 20 lần Pha 2 cho mỗi shot (seed = 1000·S + run). 5 lần đầu tương ứng giao thức của bài, các lần còn lại để đo độ dao động. IIoT và BoT: 5 lần mỗi shot, đúng như bài. Thời gian một lần chạy: EHMS khoảng 30 giây, IIoT khoảng 3–4 phút, BoT khoảng 10–40 phút (phần lớn là tìm kiếm FAISS trên CPU: 470 nghìn vector chỉ mục × 734 nghìn truy vấn).

## 4. Kết quả chính (Bảng 4, F1 macro; đầy đủ P/R/F1 trong results_fs3.csv)

| Dataset | Shot | Công bố | Tái hiện `faithful` | Tái hiện `fit_once` |
|---|---|---|---|---|
| WUSTL-EHMS | 5 | 0,9801 | 0,8409 ± 0,2545 (20 lần; trung vị 0,9608; 3/20 lần sụp) | **0,9660 ± 0,0262** |
| WUSTL-EHMS | 10 | 0,9809 | 0,9616 ± 0,1247 (20 lần; trung vị 0,9924; 5 lần đầu 0,9891 ± 0,0086) | **0,9914 ± 0,0069** |
| WUSTL-IIoT | 5 | 0,7017 | 0,9196 ± 0,0056 | 0,9169 ± 0,0086 |
| WUSTL-IIoT | 10 | 0,7144 | 0,9214 ± 0,0025 | 0,9191 ± 0,0072 |
| BoT-IoT | 5 | 0,5960 | — | 0,8521 ± 0,0195 |
| BoT-IoT | 10 | 0,6046 | — | 0,9036 ± 0,0242 |

Precision/Recall `fit_once`: EHMS 5-shot 0,978/0,956 (bài 0,979/0,981), 10-shot 0,989/0,994 (bài 0,970/0,994); IIoT 5-shot 0,967/0,891 (bài 0,890/0,680); BoT 5-shot 0,981/0,790 (bài 0,620/0,603).

## 5. Ablation (Bảng 5)
- EHMS: tinh chỉnh ở Pha 2 nâng F1 so với Pha 1 trong chế độ `fit_once` (Pha 1 KNN cổ điển 0,9095 → Pha 3 0,9660 ở 5-shot). Encoder Pha 1 của chúng tôi cho kết quả tốt hơn bài khá nhiều (F1 0,88–0,91 so với 0,80). Với hai lớp và k=5, trọng số sub-sampled (0,989 / 0,972) không bao giờ đổi được kết quả bỏ phiếu, nên Pha 3 cho kết quả **trùng hệt** "Pha 2 + KNN cổ điển". Trong bài, hai dòng này khác nhau (0,9488 so với 0,9552); khác biệt đó có lẽ đến từ các lần chạy khác nhau. Ngoài ra, dòng Pha 3 của Bảng 5 (0,9552) không bằng AVG 5-Shot của Bảng 4 (0,9801), tức hai bảng của bài không nhất quán với nhau.
- IIoT/BoT: Pha 2 và Pha 3 gần như không cải thiện so với Pha 1, vì encoder tự giám sát của chúng tôi đã đạt F1 0,92 (IIoT) và 0,89 (BoT). Sub-sampled KNN cho precision cao nhất, nhưng recall lại thấp hơn KNN nghịch đảo cỡ lớp. Xu hướng định tính này giống bài (bài cũng nói recall của Pha 3 thấp hơn).

## 6. Chênh lệch và nguyên nhân khả dĩ
1. **EHMS 5-shot `faithful` không ổn định.** Với 10 mẫu, TabPreprocessor tính chuẩn hoá z-score từ chính 10 mẫu đó, rồi lại tính chuẩn hoá riêng trên train/test. Kết quả là encoder thấy hai thang đo khác nhau, và ở một số seed các lớp bị đảo (dự đoán kiểu 711/2.554 thay vì 2.855/410). Bài có lẽ gặp các seed "may mắn" hơn. Khi fit một lần, phương sai giảm khoảng 10 lần và kết quả khớp bài.
2. **Rò rỉ nhãn trong EHMS.** Nhãn được gán theo SrcMac, và SrcMac lại là một đặc trưng phân loại của mô hình. Cả hai trùng nhau 100% trên mọi tập. Điểm số gần 0,98–0,99 phần lớn phản ánh điều này; đây là đặc tính của thiết kế gốc chứ không do quá trình tái hiện gây ra.
3. **IIoT/BoT cao hơn bài 0,2–0,3 F1.** Các nguyên nhân có thể: (a) Pha 1 tự viết (số epoch, batch, cột phân loại không được công bố); (b) cách chia dữ liệu: phân tầng ngẫu nhiên khiến train và test có cùng phân phối, còn chia theo thời gian như bài mô tả sẽ khó hơn; (c) với BoT-IoT, saddr/daddr là embedding phân loại, và địa chỉ IP gần như xác định được lớp tấn công trong BoT-IoT; (d) code tác giả fit TabPreprocessor riêng trên từng tập, nên mã của cột phân loại (proto, saddr) phụ thuộc vào thứ tự xuất hiện và có thể bị xáo trộn giữa train và test. Kiểm tra độ nhạy ở mục 8 cho thấy (d) làm Pha 1 sụp, nhưng không làm thay đổi kết quả cuối cùng của FS3. Vì không có code Pha 1 và cách chia chính thức của tác giả cho IIoT/BoT, không thể xác định chắc chắn nguyên nhân.
4. Thứ tự các phương pháp trong Bảng 4 (FS3 hơn các baseline có giám sát) **không được kiểm chứng**, vì không chạy lại baseline nào.

## 7. Giả định tự đặt
- EHMS dùng split và encoder Pha 1 có sẵn trong repo, và coi đó là cấu hình đã sinh ra các số trong bài.
- Tập few-shot được lấy từ toàn bộ train (như code), không lấy từ tập con 20% (như bài mô tả).
- Bảng 5 không ghi số shot. Tôi so dòng Pha 2/Pha 3 với kết quả 5-shot; kết quả 10-shot ghi trong cột "Ghi chú".
- Với IIoT/BoT, loss early stopping được tính trên một mẫu con phân tầng 1.306 dòng của valtest (bằng kích thước valtest của EHMS), để mỗi epoch không phải duyệt 17 nghìn batch kích thước 5.
- IIoT/BoT chạy chế độ `fit_once` làm kết quả chính.

## 8. Kiểm tra độ nhạy IIoT (`faithful`)
Chạy WUSTL-IIoT với tiền xử lý y hệt code tác giả (`--prep faithful`, 5 lần × 2 shot, `runs/iiot_faithful.jsonl`):
- Pha 1 + KNN **sụp hẳn** (F1 0,16–0,25). Nguyên nhân là mã của cột Proto, gán theo thứ tự xuất hiện, khác nhau giữa train và test, và chuẩn hoá cũng được tính riêng trên từng tập.
- Sau khi tinh chỉnh ở Pha 2, F1 trở lại **0,9196 ± 0,0056 (5-shot)** và **0,9214 ± 0,0025 (10-shot)**, gần như bằng chế độ `fit_once`.
- Kết luận: chỉ riêng cách tiền xử lý của tác giả **không giải thích được** việc F1 trong bài thấp (0,70). Chênh lệch nhiều khả năng đến từ Pha 1 và cách chia dữ liệu (thời gian hay ngẫu nhiên), là những phần không công bố. Riêng số liệu Pha 1 trong Bảng 5 của bài (0,68) nằm giữa hai chế độ của chúng tôi (0,92 với `fit_once`, 0,16 với `faithful`).

---

# PHẦN MỞ RỘNG (bản cập nhật 2026-10-20)

Các mục 1–8 ở trên là báo cáo lần trước, giữ nguyên để đối chiếu. Phần này bổ sung bốn việc người dùng yêu cầu. Toàn bộ số liệu mới nằm trong `results_fs3.csv` (105 dòng cũ được giữ nguyên, thêm 313 dòng mới có chữ "MỚI" trong cột *Thiết lập*).

**Tóm tắt kết luận mới**
1. **EHMS: lợi thế của FS3 đến từ rò rỉ nhãn qua SrcMac.** Khi cắt liên hệ SrcMac–nhãn (bỏ cột hoặc hoán vị), F1 của FS3 giảm từ 0,966/0,991 xuống khoảng 0,76–0,79. Các baseline của bài lại khớp gần như tuyệt đối với baseline **không** dùng MAC/IP (9/13 phương pháp lệch dưới 0,01 F1). Điều này cho thấy trong bài FS3 được chấm trên tập có SrcMac, còn baseline thì không. Khi so cùng tập đặc trưng, FS3 **không** còn hơn baseline: xếp hạng 8/14 nếu bỏ MAC/IP, 11/14 nếu đủ cột.
2. **IIoT chia theo thời gian.** Làm đúng như câu chữ của bài (sắp theo StartTime toàn cục, lấy 20% cuối làm test) thì **tập test chỉ còn lớp normal**, vì mọi tấn công đều nằm trong khoảng 70% đầu thời gian. Cách chia này mâu thuẫn với Bảng 2 nên không thể là cách tác giả dùng. Cách chia theo thời gian **trong từng lớp** (80% đầu của mỗi lớp) cho số mẫu khớp đúng Bảng 2; FS3 đạt F1 0.8842 ± 0.0064 (5-shot) và 0.8864 ± 0.0050 (10-shot), thấp hơn chia phân tầng khoảng 0,03 nhưng vẫn cao hơn bài (0,70/0,71) khoảng 0,18.
3. **BoT-IoT: bỏ IP không làm giảm đáng kể.** Bỏ saddr/daddr: F1 0.8670 ± 0.0080 / 0.9012 ± 0.0161. Bỏ thêm sport/dport: 0.9089 ± 0.0091 / 0.9102 ± 0.0199. So với lần trước (0,8521/0,9036), mức thay đổi nằm trong khoảng dao động giữa các seed. Như vậy IP/port **không** giải thích được việc kết quả tái hiện cao hơn bài 0,25–0,30.
4. **Baseline Bảng 4 (13 phương pháp + 1 biến thể sửa lỗi).** Trên IIoT và BoT, các baseline tái hiện cũng cao hơn bài rất nhiều (trung vị +0,28 F1 trên IIoT, +0,17 trên BoT), giống FS3. Thứ tự "FS3 hơn mọi baseline" **không được tái hiện** ở thiết lập nào: FS3 xếp 7 / 7 trên IIoT phân tầng (5/10-shot), 7 / 7 trên IIoT chia thời gian theo lớp, và 4 / 4 trên BoT. Bài báo xếp FS3 hạng 1 ở cả ba dataset.
5. **BoT-IoT split chính thức: chưa chạy.** Hai file `UNSW_2018_IoT_Botnet_Final_10_best_Training.csv` / `_Testing.csv` vẫn chưa có trên `$RAW_DIR/BoT-IoT/` (kiểm tra lần cuối lúc 2026-10-20 ~08:00 giờ máy). Script đã sẵn sàng: `bash <code gốc>/repro_run_ext.sh bot_official`.

## 9. Môi trường và code mới
- `<code gốc>/fs3_run.py` (bản cũ lưu ở `fs3_run_v1.py`) có ba thay đổi nhỏ, không đổi thuật toán: (i) cho phép không có cột phân loại (`cat_embed_cols=None`); (ii) LabelEncoder fit trên hợp nhãn train/valtest/test, vì chia theo thời gian có thể làm mất lớp trong train; (iii) nếu một lớp có ít hơn S mẫu thì lấy toàn bộ lớp đó (trường hợp này không xảy ra trong các lần chạy ở đây). Kiểm tra lại: các lần chạy cũ không bị ảnh hưởng, vì khi mọi lớp có ≥ S mẫu thì vẫn dùng đúng lệnh `groupby().sample()` như trước.
- `<code gốc>/fs3_prep2.py`: tạo split (`--split time | time_class | strat | official`, `--from_dir` để dùng lại split cũ, `--drop` để bỏ cột) và huấn luyện lại Pha 1 (TabMlp, `EncoderDecoderTrainer(masked_prob=0.2)`). IIoT/BoT: [200,100], 5 epoch, batch 1024 (như lần trước). EHMS: [200,70], tức đúng kiến trúc của `Tabmlp_EM70.pt` (đã kiểm tra bằng cách nạp encoder), 50 epoch, batch 128. Bài không công bố số epoch nên đây là **giả định**.
- `<code gốc>/fs3_baselines.py`: cài lại 13 baseline bằng PyTorch (chi tiết ở mục 12). Môi trường riêng `env `fs3_bl`` = bản clone của `fs3` cộng imbalanced-learn 0.12.4 và ctgan 0.12.1 (torch/numpy/pandas/sklearn được ghim theo bản cũ; danh sách ở `pip_freeze_fs3_bl.txt`).
- Lệnh chạy lại: `bash <code gốc>/repro_run_ext.sh [iiot_time|noleak|baselines|bot_official|all]`. Kết quả FS3 nằm ở `<code gốc>/runs2/*.jsonl`, baseline ở `<code gốc>/runs_bl/*.jsonl`.
- Mọi lần chạy dùng CPU 6 luồng, có đặt `CUDA_VISIBLE_DEVICES=`. Nếu không ẩn GPU, Adam trong torch 2.14 vẫn khởi tạo CUDA context; khi GPU dùng chung hết bộ nhớ, việc này gây lỗi `CUDA error: out of memory` dù đang huấn luyện trên CPU (lần chạy IIoT đầu tiên đã hỏng vì lỗi này và phải chạy lại).

## 10. WUSTL-IIoT chia theo thời gian (việc 1)
Phân bố lớp theo từng thập phân vị thời gian (StartTime 09:46–16:48): Reconn nằm ở thập phân vị 1–2, DoS ở 3–4, CommInj ở 5–6, Backdoor ở 6–7. Thập phân vị 8–9 chỉ có normal.

| Cách chia | Test | FS3 5-shot P / R / F1 | FS3 10-shot P / R / F1 | Pha 1 + KNN F1 |
|---|---|---|---|---|
| Bài (Bảng 4) | — | 0,8897 / 0,6804 / 0,7017 | 0,7847 / 0,7050 / 0,7144 | 0,6769 (Bảng 5) |
| Phân tầng (lần trước) | 238.893, đủ 5 lớp | 0,9669 / 0,8912 / 0,9169 | 0,9697 / 0,8923 / 0,9191 | 0,9224 |
| **Thời gian toàn cục** (đúng câu chữ) | 238.893, **100% normal** | 0.5000 ± 0.0000 / 0.4999 ± 0.0000 / 0.5000 ± 0.0000 | 0.5000 ± 0.0000 / 0.4999 ± 0.0000 / 0.5000 ± 0.0000 | 0.3333 |
| **Thời gian trong từng lớp** | 238.893, đủ 5 lớp, khớp Bảng 2 | 0.9515 ± 0.0062 / 0.8387 ± 0.0063 / 0.8842 ± 0.0064 | 0.9528 ± 0.0037 / 0.8412 ± 0.0057 / 0.8864 ± 0.0050 | 0.8842 |

- Với cách chia toàn cục, FS3 dự đoán đúng 99,99% (chỉ khoảng 20–40 dòng bị gán nhầm thành DoS). Tuy vậy F1 macro chỉ bằng 0,50, vì sklearn tính trung bình trên lớp normal và lớp DoS bị dự đoán nhầm. Con số này chỉ phản ánh tập test suy biến, không đo được khả năng phát hiện tấn công. Ở cách chia này, baseline cũng cho các giá trị vô nghĩa: Dice và PB-DID dự đoán toàn bộ là normal nên đạt F1 = 1,0.
- Số mẫu của cách chia theo thời gian trong từng lớp: train Backdoor 153, CommInj 186, DoS 56.380, Reconn 5.933, normal 797.361; test 42 / 52 / 15.661 / 1.648 / 221.490. Các số này khớp Bảng 2 (đối chiếu từ lần trước: DoS 56.380/15.661). Cách chia phân tầng cũ cũng khớp ±1 dòng, nên Bảng 2 không phân biệt được hai cách. Dù vậy, chia theo thời gian trong từng lớp khớp cả câu chữ lẫn bảng, nên đây là **cách diễn giải hợp lý nhất** của bài.
- Chia theo thời gian làm F1 giảm khoảng 0,03 so với chia phân tầng (test cuối giai đoạn khó hơn), nhưng còn rất xa mức 0,70 của bài. Như vậy cách chia **không** phải nguyên nhân chính của chênh lệch.

## 11. Bỏ cột lộ nhãn (việc 2)
### 11.1 WUSTL-EHMS
Bộ dữ liệu có 4 cột địa chỉ. SrcAddr, DstAddr và DstMac chỉ có một giá trị duy nhất (embedding của encoder gốc chỉ có 1 mục). SrcMac có 2 giá trị và trùng 100% với nhãn. Ba thí nghiệm (20 lần Pha 2 mỗi shot, fit_once):

| Cấu hình | Pha 1 + KNN F1 | FS3 5-shot F1 | FS3 10-shot F1 |
|---|---|---|---|
| Bài (Bảng 4) | 0,8007 (Bảng 5) | 0,9801 | 0,9809 |
| Encoder gốc tác giả, đủ cột (lần trước) | 0,9095 | 0,9660 ± 0,0262 | 0,9914 ± 0,0069 |
| Encoder gốc, **SrcMac hoán vị** | 0.7500 | 0.7589 ± 0.0242 | 0.7887 ± 0.0105 |
| Pha 1 tự huấn luyện, đủ cột (đối chứng) | 0.7523 | 0.7581 ± 0.0143 | 0.7738 ± 0.0317 |
| Pha 1 tự huấn luyện, **bỏ 4 cột MAC/IP** | 0.7476 | 0.7675 ± 0.0246 | 0.7854 ± 0.0143 |

- **Mức giảm F1 do rò rỉ** (encoder gốc, đủ cột → SrcMac hoán vị): khoảng −0,21 (5-shot) và −0,20 (10-shot). Với encoder tự huấn luyện thì giữ hay bỏ MAC/IP gần như không khác nhau (+0,01). Lý do: với Pha 1 của chúng tôi, Pha 2 chỉ dùng 10–20 mẫu và không khai thác được SrcMac, trong khi encoder `Tabmlp_EM70.pt` của tác giả đã mã hoá SrcMac theo cách tách được hai lớp.
- Kết quả không rò rỉ, khoảng 0,76–0,79, **khớp mức F1 các baseline của bài** (FNN/CNN-ORG/RND/Focal/CTGAN khoảng 0,79–0,80). Chi tiết ở mục 12.

### 11.2 BoT-IoT
| Cấu hình (split phân tầng cũ) | Pha 1 + KNN F1 | FS3 5-shot P / R / F1 | FS3 10-shot P / R / F1 |
|---|---|---|---|
| Bài | 0,5043 (Bảng 5) | 0,6198 / 0,6030 / 0,5960 | 0,6314 / 0,6297 / 0,6046 |
| 15 đặc trưng (lần trước) | 0,8890 | 0,9811 / 0,7900 / 0,8521 | 0,9780 / 0,8570 / 0,9036 |
| Bỏ saddr/daddr (13) | 0.8845 | 0.9396 ± 0.0240 / 0.8244 ± 0.0062 / 0.8670 ± 0.0080 | 0.9591 ± 0.0143 / 0.8688 ± 0.0204 / 0.9012 ± 0.0161 |
| Bỏ saddr/daddr/sport/dport (11) | 0.9113 | 0.9517 ± 0.0147 / 0.8757 ± 0.0060 / 0.9089 ± 0.0091 | 0.9606 ± 0.0116 / 0.8734 ± 0.0243 / 0.9102 ± 0.0199 |

Mức thay đổi F1 nằm trong khoảng −0,002 đến +0,057, xấp xỉ độ lệch chuẩn giữa các seed (0,01–0,02). Khác với EHMS, trong BoT-IoT địa chỉ IP/port **không** đóng vai trò lối tắt quyết định. Các đặc trưng thống kê (seq, srate, N_IN_Conn_P_*) đã tách lớp rất tốt.

## 12. Baseline Bảng 4 (việc 4)
**Cách cài đặt** (một seed = 42, CPU; chi tiết từng dòng ở cột *Ghi chú* của CSV):
- CNN-BiLSTM: kiến trúc chép từ notebook UNSW của repo razor08 (Conv1D 64, k = 64, same → MaxPool 10 → BN → BiLSTM 64 → reshape → MaxPool 5 → BN → BiLSTM 128 → Dropout 0,6 → Dense). Dùng one-hot + min-max, RandomOverSampler(`minority`), 9 epoch, Adam. Batch 32 cho EHMS; 1024 cho IIoT/BoT (để kịp thời gian chạy).
- PB-DID: theo repo nuttysunday. Embedding(16,6) → LSTM 20 → LSTM 20 → Dense; min-max tính riêng trên từng tập, rồi ép kiểu int như lớp Embedding của Keras, nên đầu vào gần như nhị phân; batch 128; 6 epoch. Phần ghép dataset phụ làm theo mục 4.3.1 của bài: BoT + IIoT (Normal/DoS/Recon) trên 4 đặc trưng chung {proto, mean, min, max}; EHMS + IIoT (normal → Normal, mọi tấn công → Attack) trên 15 đặc trưng Argus trùng tên (bài ghi 10). Với IIoT, dùng IIoT + EHMS-Normal (đây là giả định). Không có recurrent_dropout (PyTorch không hỗ trợ).
- DBN-IDS: theo repo othmbela. 5 RBM (d-128-256-128-128-64), CD-1, SGD lr 0,1, momentum 0,9, batch 64, 10 epoch mỗi RBM; fine-tune Adam 1e-3, 3 epoch. **Giống repo, lớp Linear cuối không nằm trong optimizer** nên vẫn giữ trọng số khởi tạo ngẫu nhiên. Biến thể `DBN-IDS-fcfix` (không có trong bài) sửa lỗi này. Cân bằng dữ liệu: undersampling xuống, rồi SMOTE lên N = min(lớp lớn nhất, 100.000) mẫu mỗi lớp. Bài không ghi N, đây là giả định.
- FNN (50-30-20) và CNN (Conv1D 32, k = 3 → MaxPool 2 → Dense 100) lấy từ Dina et al., IEEE Access 2022 (arXiv 2204.00144, mục 3.4). Tiền xử lý: mã hoá nhãn rồi chuẩn hoá L2 theo cột, dùng chuẩn của tập train. Adam 1e-3; dừng sớm theo loss trên valtest (patience 5); tối đa 100 epoch với batch 32 (EHMS) và 30 epoch với batch 256 (IIoT/BoT). ORG: dữ liệu gốc. RND: oversample mọi lớp lên bằng lớp lớn nhất. Dice: soft-Dice làm phẳng, smooth = 1e-7. Focal: tham số α/γ đúng theo mục 4.3.1. CTGANSamp: huấn luyện CTGAN (300 epoch) riêng cho từng lớp thiểu số, sinh đến đúng số mẫu bài nêu (BoT Normal 69.215 / Theft 71.238; IIoT Recon 54.447 / CommInj 70.867 / Backdoor 60.231; EHMS Attack 9.472).

**Kết quả F1 macro** (P/R đầy đủ trong CSV; thiết lập *IIoT chia thời gian toàn cục* có trong CSV nhưng không đưa vào bảng vì suy biến):

| Phương pháp | Bài: EHMS | EHMS đủ cột | EHMS bỏ MAC/IP | Bài: IIoT | IIoT phân tầng | IIoT thời gian/lớp | Bài: BoT | BoT phân tầng |
|---|---|---|---|---|---|---|---|---|
| CNN-BiLSTM | 0.7851 | 0.9993 | 0.7509 | 0.5086 | 0.8401 | 0.8170 | 0.0778 | 0.9555 |
| PB-DID | 0.4664 | 0.4665 | 0.4665 | 0.0214 | 0.1924 | 0.1924 | 0.1448 | 0.1133 |
| DBN-IDS | 0.7222 | 1.0000 | 0.1432 | 0.3851 | 0.6875 | 0.7590 | 0.1652 | 0.3123 |
| DBN-IDS-fcfix | — | 0.9993 | 0.1117 | — | 0.6256 | 0.6912 | — | 0.4437 |
| FNN-CTGANSamp | 0.7962 | 0.9986 | 0.7490 | 0.4050 | 0.9221 | 0.9149 | 0.5540 | 0.6830 |
| CNN-CTGANSamp | 0.7921 | 1.0000 | 0.7980 | 0.5533 | 0.9373 | 0.9372 | 0.4536 | 0.8053 |
| FNN-Focal | 0.8011 | 1.0000 | 0.7974 | 0.3194 | 0.9374 | 0.9045 | 0.5784 | 0.6800 |
| CNN-Focal | 0.7963 | 1.0000 | 0.7968 | 0.6974 | 0.9358 | 0.9213 | 0.5853 | 0.9112 |
| FNN-ORG | 0.7975 | 0.9993 | 0.7992 | 0.4578 | 0.9315 | 0.8902 | 0.5436 | 0.7101 |
| FNN-RND | 0.7974 | 1.0000 | 0.7974 | 0.5850 | 0.8343 | 0.8194 | 0.5275 | 0.8328 |
| FNN-Dice | 0.4665 | 0.4665 | 0.4665 | 0.1924 | 0.1924 | 0.1924 | 0.1241 | 0.1377 |
| CNN-ORG | 0.7927 | 1.0000 | 0.7986 | 0.6558 | 0.9368 | 0.9071 | 0.4211 | 0.8247 |
| CNN-RND | 0.7956 | 1.0000 | 0.7950 | 0.5942 | 0.8414 | 0.8473 | 0.5680 | 0.9451 |
| CNN-Dice | 0.1116 | 0.4665 | 0.4665 | 0.1924 | 0.1924 | 0.1924 | 0.1241 | 0.1377 |
| **FS3 AVG 5-Shot** | 0.9801 | 0.9660 | 0.7675 | 0.7017 | 0.9169 | 0.8842 | 0.5960 | 0.8521 |
| **FS3 AVG 10-Shot** | 0.9809 | 0.9914 | 0.7854 | 0.7144 | 0.9191 | 0.8864 | 0.6046 | 0.9036 |

**Nhận xét**
- EHMS không MAC/IP: 9/13 baseline lệch dưới 0,01 so với bài (ví dụ FNN-ORG 0,7992 so với 0,7975; FNN-RND 0,7974 so với 0,7974; FNN-Dice và PB-DID 0,4665 so với 0,4665/0,4664). Đây là bằng chứng mạnh rằng **baseline của bài được huấn luyện không có MAC/IP**. Khi có đủ cột, mọi baseline đạt F1 ≈ 1,0. Ngoại lệ: CNN-Dice (bài 0,1116, tức dự đoán toàn lớp thiểu số; tái hiện 0,4665), DBN-IDS (bài 0,7222; tái hiện 0,1432, do lớp Linear không được huấn luyện) và CNN-BiLSTM (0,7509 so với 0,7851).
- IIoT và BoT: các baseline có giám sát tái hiện cao hơn bài rất nhiều. Ví dụ FNN-ORG trên IIoT 0,9315 so với 0,4578; CNN-BiLSTM trên BoT 0,9555 so với 0,0778. Chỉ các phương pháp suy biến (Dice dự đoán toàn lớp đa số, PB-DID) là khớp. Chênh lệch của baseline cùng chiều và cùng độ lớn với chênh lệch của FS3. Vì vậy nhiều khả năng **toàn bộ quy trình IIoT/BoT của bài** (tiền xử lý, split hoặc cách đánh giá) khác với cách của chúng tôi, chứ không riêng phần FS3.
- **Thứ hạng của FS3** theo F1, tính trong 14 phương pháp (13 baseline + FS3; không tính fcfix): bài xếp FS3 hạng 1 ở cả ba dataset. Tái hiện cho thứ hạng 5-shot / 10-shot như sau: EHMS đủ cột 11 / 11; EHMS bỏ MAC/IP 8 / 8; IIoT phân tầng 7 / 7; IIoT thời gian trong lớp 7 / 7; BoT 4 / 4. Baseline tốt nhất ở các thiết lập này lần lượt là: FNN-ORG 0.7992 (EHMS bỏ MAC/IP), FNN-Focal 0.9374 (IIoT phân tầng), CNN-CTGANSamp 0.9372 (IIoT thời gian trong lớp), CNN-BiLSTM 0.9555 (BoT).
- Cần lưu ý: FS3 chỉ dùng 5–10 mẫu có nhãn mỗi lớp để tinh chỉnh (cộng 20% train có nhãn cho KNN), còn baseline dùng toàn bộ nhãn. Vì vậy F1 thấp hơn baseline vẫn có thể là một sự đánh đổi chấp nhận được về số nhãn. Tuy nhiên, kết luận của bài rằng FS3 "vượt mọi baseline" thì không được tái hiện.

## 13. Chênh lệch, nguyên nhân và giả định mới
1. **EHMS:** chênh lệch giữa FS3 và baseline trong bài nhiều khả năng do hai bên **dùng tập đặc trưng khác nhau**: FS3 có SrcMac (trùng 100% với nhãn), baseline thì không. Ba bằng chứng: kiểm tra hoán vị; số liệu baseline không MAC/IP khớp bài; lần trước F1 FS3 với encoder gốc khớp bài.
2. **IIoT/BoT:** sau khi đổi split (theo thời gian), bỏ IP/port và cài lại baseline, kết quả tái hiện (của cả FS3 lẫn baseline) vẫn cao hơn bài 0,2–0,4 F1. Không tìm được thiết lập nào tái tạo được mức 0,5–0,7 của bài. Nguyên nhân chưa xác định được nếu không có code tiền xử lý IIoT/BoT của tác giả.
3. **Giả định mới:** số epoch Pha 1 cho EHMS (50); N = 100.000 cho SMOTE của DBN; tập đặc trưng chung cho PB-DID (bài ghi 4 và 10 đặc trưng nhưng không liệt kê); batch lớn cho CNN-BiLSTM trên IIoT/BoT; mỗi baseline một seed. Valtest của baseline lấy từ split của FS3 (bài không mô tả tập validation cho baseline).
4. Thiết lập *IIoT chia thời gian toàn cục* cho tập test suy biến; giữ lại để minh hoạ, không dùng để kết luận.


---

# Lần cố gắng khớp bài (tháng 10/2026)

Các mục 1–13 ở trên giữ nguyên để đối chiếu. Phần này kiểm tra lần lượt các giả thuyết có thể giải thích vì sao số IIoT/BoT trong bài thấp hơn kết quả tái hiện. `results_fs3.csv` giữ nguyên 418 dòng cũ và thêm 234 dòng mới; các dòng mới có chữ "LẦN KHỚP 10/2026" trong cột *Thiết lập*.

## 14.0 Tóm tắt
1. **Giả thuyết đóng được phần lớn khoảng cách: tiền xử lý của tác giả, tức mã hoá và chuẩn hoá được tính riêng trên từng tập (train, valtest, test).** Code của tác giả gọi `fit_transform` riêng trên từng tập và LabelEncode Sport/Dport riêng từng tập. Áp dụng đúng cách này cho baseline (chuẩn hoá L2/min-max và bảng mã cột phân loại tính riêng trên từng tập, LabelEncode port/IP riêng từng tập) trên **IIoT chia thời gian trong từng lớp** thì F1 baseline trở về đúng mức của bài. Trung vị chênh lệch (tái hiện − bài) giảm từ +0.25 xuống **+0.00**, sai số tuyệt đối trung bình giảm từ 0.29 xuống **0.061**, và **9/13** baseline lệch dưới 0,1 F1 (trước đây 2/13). Trong cùng thiết lập, FS3 đạt F1 0,7987 (5-shot) và 0,8099 (10-shot), so với 0,7017/0,7144 trong bài. Khoảng cách của FS3 giảm từ +0,18 xuống khoảng **+0,10**, và FS3 **xếp hạng 1/14**, trùng với thứ hạng trong bài. Đây là cấu hình gần bài nhất cho IIoT: khớp câu chữ của bài (chia theo thời gian), khớp Bảng 2 và khớp code tác giả. Dù vậy FS3 vẫn cao hơn bài khoảng 0,1 nên đây là **khớp một phần**.
2. **BoT-IoT: tiền xử lý tác giả cũng đưa baseline về vùng số của bài, nhưng FS3 tụt xuống dưới mức của bài.** Chỉ cần LabelEncode IP/port riêng từng tập, trung vị chênh lệch baseline giảm từ +0.17 xuống +0.014 (sai số tuyệt đối trung bình 0.14). Nếu thêm chuẩn hoá riêng từng tập, trung vị là -0.068 (sai số tuyệt đối trung bình 0.11). Tuy nhiên FS3 với cùng kiểu mã hoá chỉ đạt F1 0,24–0,32, thấp hơn bài (0,60), và xếp hạng 8/10–8/12. Vậy chưa tìm được cấu hình nào cho BoT mà FS3 khoảng 0,60 và baseline khoảng 0,42–0,59 cùng lúc. Số của bài nằm giữa hai chế độ: fit_once (FS3 0,85–0,90) và tiền xử lý tác giả (FS3 0,24–0,32).
3. **Các giả thuyết khác không đóng được khoảng cách** (FS3 IIoT giữ ở 0,91–0,92). Đã thử: encoder Pha 1 kém hơn (1 epoch, hoặc không huấn luyện); tập few-shot lấy từ 20% train; k ∈ {1, 3, 10, 20}; t ∈ {1e-3, 1e-4, 1e-6}; F1 weighted thay cho macro (weighted chỉ làm số cao hơn, khoảng 0,99). Đáng chú ý: KNN trên đầu vào z-score với encoder **chưa huấn luyện** đã đạt F1 0,92 trên IIoT phân tầng. Như vậy với split phân tầng, không có biến thể FS3 hợp lý nào xuống được 0,70.
4. **BoT-IoT split chính thức: chưa chạy.** Kiểm tra ngày 26/10/2026: `$RAW_DIR/BoT-IoT/` vẫn chỉ có `UNSW_2018_IoT_Botnet_Final_10_Best.csv`, chưa có hai file `_Training.csv` và `_Testing.csv`. Cần người dùng tải hai file này từ SharePoint của UNSW. Script đã sẵn sàng: `bash <code gốc>/repro_run_ext.sh bot_official`.

## 14.1 Code và lệnh chạy
- `fs3_run.py` (bản trước lưu ở `fs3_run_v2.py` và `fs3_run_v3.py`). Cờ mới: `--port_cols` chọn các cột LabelEncode, riêng từng tập khi dùng `--prep faithful`; `--le_perset` để LabelEncode riêng từng tập ngay cả khi dùng fit_once; `--fs_from_sub` lấy tập few-shot từ 20% train; `--k_list` và `--t_list` tính thêm các biến thể k và t từ cùng một lần tìm kiếm FAISS; `--tag`. Kết quả nay ghi thêm ma trận nhầm lẫn, F1 weighted và F1 từng lớp. Khi dùng giá trị mặc định, thuật toán không đổi.
- `fs3_prep2.py` (bản trước lưu ở `_v1`): `--epochs 0` lưu encoder chưa huấn luyện.
- `fs3_baselines.py` (bản trước lưu ở `_v1`): `--perset_le COLS` (LabelEncode riêng từng tập, dùng như cột số), `--norm_perset` (chuẩn hoá L2/min-max và bảng mã cột phân loại tính riêng trên từng tập), `--no_early`.
- Lệnh chạy lại: `mv <code gốc>/runs3 <code gốc>/runs3_old; bash <code gốc>/repro_run_oct.sh`. Lệnh này gọi lần lượt `jobA.sh`, `jobB1.sh`, `jobB2.sh`, `jobC.sh`, `jobD.sh`, `jobF.sh`, mỗi job tối đa 2 luồng CPU, có `guard.sh` dừng an toàn khi RAM khả dụng dưới 8 GB. Tổng hợp: `python fs3_agg3.py`, ghi ra `runs3/summary.json` và `summary.txt`.
- Sự cố khi chạy: job BoT FS3 đầu tiên bị `guard.sh` dừng khi RAM khả dụng còn khoảng 7 GB (máy dùng chung). Job được chạy lại sau khi RAM trên 20 GB; các kết quả trong báo cáo đều là lần chạy hoàn chỉnh.

## 14.2 FS3 trên WUSTL-IIoT: các giả thuyết (việc 1, 2, 3)
| Cấu hình IIoT | Pha 1 + KNN F1 | FS3 5-shot P / R / F1 | FS3 10-shot P / R / F1 |
|---|---|---|---|
| Bài (Bảng 4 / Bảng 5) | 0,6769 | 0,8897 / 0,6804 / 0,7017 | 0,7847 / 0,7050 / 0,7144 |
| Phân tầng, fit_once (lần trước) | 0,9224 | 0,9669 / 0,8912 / 0,9169 | 0,9697 / 0,8923 / 0,9191 |
| Phân tầng, tiền xử lý tác giả + LabelEncode Sport/Dport | 0.1585 | 0.9607 / 0.9080 / 0.9213 ± 0.0055 | 0.9620 / 0.8992 / 0.9167 ± 0.0039 |
| Phân tầng, encoder Pha 1 1 epoch | 0.9051 | 0.9639 / 0.8829 / 0.9105 ± 0.0009 | 0.9641 / 0.8907 / 0.9160 ± 0.0044 |
| Phân tầng, encoder Pha 1 không huấn luyện | 0.9223 | 0.9668 / 0.8923 / 0.9179 ± 0.0087 | 0.9632 / 0.8906 / 0.9159 ± 0.0042 |
| Phân tầng, few-shot lấy từ 20% train | 0.9224 | 0.9659 / 0.8939 / 0.9174 ± 0.0041 | 0.9659 / 0.8913 / 0.9154 ± 0.0065 |
| Thời gian/lớp, fit_once (lần trước) | 0,8842 | 0,9515 / 0,8387 / 0,8842 | 0,9528 / 0,8412 / 0,8864 |
| Thời gian/lớp, TabPreprocessor riêng từng tập | 0.2647 | 0.8414 / 0.8059 / 0.8056 ± 0.0351 | 0.8715 / 0.8453 / 0.8391 ± 0.0446 |
| **Thời gian/lớp + tiền xử lý tác giả đầy đủ** | 0.2651 | 0.8020 / 0.8409 / 0.7987 ± 0.0290 | 0.8282 / 0.8496 / 0.8099 ± 0.0370 |
| Thời gian/lớp + tác giả + encoder không huấn luyện | 0.8124 | 0.8698 / 0.8499 / 0.8415 ± 0.0358 | 0.8895 / 0.8504 / 0.8544 ± 0.0375 |

- Riêng tiền xử lý tác giả trên split phân tầng **không** làm FS3 giảm (0,92). Lý do: train và test có cùng phân phối, nên chuẩn hoá z-score tính riêng từng tập cho kết quả gần như nhau. Pha 1 sụp (0,16) như mục 8, nhưng Pha 2 kéo F1 trở lại.
- Khi chia theo thời gian trong từng lớp, tập test là giai đoạn cuối của mỗi lớp, nên có phân phối khác train. Lúc này chuẩn hoá riêng từng tập làm lệch thang đo giữa chỉ mục KNN (20% train) và test. F1 giảm từ 0,884 (fit_once) xuống 0,80–0,84, còn Pha 1 giảm xuống 0,265 (bài: 0,677). Hai lớp hiếm bị ảnh hưởng nhiều nhất: F1 Backdoor khoảng 0,32 và CommInj khoảng 0,79 (5-shot). Riêng LabelEncode Sport/Dport chỉ ảnh hưởng nhỏ: 0,806 → 0,799 (5-shot) và 0,839 → 0,810 (10-shot).
- Encoder Pha 1 kém hơn không làm FS3 giảm. Encoder không huấn luyện còn cho kết quả **cao hơn** (0,84/0,85 so với 0,80/0,81), vì chiếu ngẫu nhiên giữ được hình học của đầu vào.
- Biến thể k/t (FS3 tiền xử lý tác giả, phân tầng): F1 từ 0,807 đến 0,939. k = 20 với trọng số nghịch đảo cỡ lớp là thấp nhất (0,81); t gần như không ảnh hưởng (0,917–0,921). Cột *Ghi chú* trong CSV có khoảng F1 theo k/t cho từng cấu hình.

## 14.3 Baseline Bảng 4 với tiền xử lý tác giả (việc 4) và FS3 tương ứng
| Phương pháp | Bài: IIoT | IIoT thời gian/lớp, tiền xử lý thường (lần trước) | **IIoT thời gian/lớp + tiền xử lý tác giả** | Bài: BoT | BoT tiền xử lý thường (lần trước) | BoT: LabelEncode IP/port riêng từng tập | BoT: LabelEncode + chuẩn hoá riêng từng tập |
|---|---|---|---|---|---|---|---|
| CNN-BiLSTM | 0.5086 | 0.8170 | 0.6348 | 0.0778 | 0.9555 | — | — |
| PB-DID | 0.0214 | 0.1924 | 0.1924 | 0.1448 | 0.1133 | — | — |
| DBN-IDS | 0.3851 | 0.7590 | 0.3283 | 0.1652 | 0.3123 | 0.3005 | 0.2992 |
| DBN-IDS-fcfix | — | 0.6912 | 0.5397 | — | 0.4437 | 0.5415 | 0.5189 |
| FNN-CTGANSamp | 0.4050 | 0.9149 | 0.3647 | 0.5540 | 0.6830 | 0.2902 | — |
| CNN-CTGANSamp | 0.5533 | 0.9372 | 0.5537 | 0.4536 | 0.8053 | 0.7041 | — |
| FNN-Focal | 0.3194 | 0.9045 | 0.5222 ± 0.0334 | 0.5784 | 0.6800 | 0.4529 ± 0.0268 | 0.3835 ± 0.0063 |
| CNN-Focal | 0.6974 | 0.9213 | 0.6677 ± 0.1073 | 0.5853 | 0.9112 | 0.7131 ± 0.0778 | 0.3611 ± 0.0221 |
| FNN-ORG | 0.4578 | 0.8902 | 0.4221 ± 0.0617 | 0.5436 | 0.7101 | 0.4476 ± 0.0079 | 0.3547 ± 0.0231 |
| FNN-RND | 0.5850 | 0.8194 | 0.5679 ± 0.0721 | 0.5275 | 0.8328 | 0.4900 ± 0.0289 | 0.4592 ± 0.0619 |
| FNN-Dice | 0.1924 | 0.1924 | 0.1924 | 0.1241 | 0.1377 | 0.1377 | 0.1377 |
| CNN-ORG | 0.6558 | 0.9071 | 0.5530 ± 0.1862 | 0.4211 | 0.8247 | 0.6654 ± 0.0171 | 0.3903 ± 0.0420 |
| CNN-RND | 0.5942 | 0.8473 | 0.6089 | 0.5680 | 0.9451 | 0.8156 | 0.4820 |
| CNN-Dice | 0.1924 | 0.1924 | 0.1924 | 0.1241 | 0.1377 | 0.1377 | 0.1377 |
| **FS3 AVG 5-Shot** | 0.7017 | 0.8842 ± 0.0064 | 0.7987 ± 0.0290 | 0.5960 | 0.8521 ± 0.0195 | 0.3051 ± 0.0667 (FS3 cùng kiểu mã hoá) | 0.2387 ± 0.0250 (FS3 tiền xử lý tác giả) |
| **FS3 AVG 10-Shot** | 0.7144 | 0.8864 ± 0.0050 | 0.8099 ± 0.0370 | 0.6046 | 0.9036 ± 0.0242 | 0.3232 ± 0.0479 | 0.2258 ± 0.0179 |

Ghi chú về bảng:
- Ô có "±" là trung bình ± độ lệch chuẩn của 5 seed (42–46). Các ô khác là 1 seed (42). CNN-BiLSTM, CTGANSamp, DBN, RND-CNN và Dice chỉ chạy 1 seed vì tốn thời gian. Riêng trên BoT, CNN-BiLSTM, PB-DID và CTGANSamp (ở thiết lập LabelEncode + chuẩn hoá riêng) **chưa chạy** với tiền xử lý tác giả, vì CNN-BiLSTM mất khoảng 4 giờ mỗi lần.
- Thống kê F1 (tái hiện − bài) theo từng thiết lập: IIoT phân tầng (lần trước): trung vị +0.281, MAE 0.293. IIoT thời gian/lớp (lần trước): +0.253 / 0.287. IIoT phân tầng + tác giả (7 phương pháp): +0.094 / 0.108. **IIoT thời gian/lớp + tác giả (13 phương pháp): +0.000 / 0.061**. BoT lần trước: +0.167 / 0.250. BoT LabelEncode riêng (11 phương pháp): +0.014 / 0.141. BoT LabelEncode + chuẩn hoá riêng (9 phương pháp): -0.068 / 0.106.
- Thứ hạng của FS3 (5-shot / 10-shot; FS3 cộng các baseline đã chạy, không tính fcfix): IIoT thời gian/lớp + tác giả **1/14 và 1/14** (baseline tốt nhất là CNN-Focal 0,668); IIoT phân tầng + tác giả 1/8 và 1/8 (CNN-Focal 0,847); BoT LabelEncode riêng 8/12 và 8/12 (CNN-RND 0,816); BoT LabelEncode + chuẩn hoá riêng 8/10 và 8/10 (CNN-RND 0,482). Bài xếp FS3 hạng 1 ở mọi dataset.
- Vì sao baseline giảm: (i) trên IIoT, chuẩn hoá L2 theo cột tính riêng trên test (khoảng 239 nghìn dòng) làm mọi đặc trưng của test lớn gấp khoảng √(860/239) ≈ 1,9 lần so với train. FNN-ORG khi đó bỏ hẳn Backdoor/CommInj (F1 bằng 0) và Reconn chỉ còn khoảng 0,2. (ii) Trên BoT, LabelEncode IP/port riêng từng tập khiến cùng một mã ứng với các IP khác nhau giữa train và test. Kết quả là lớp Normal và Theft bị dự đoán sai hoàn toàn, còn DDoS và DoS bị lẫn vào nhau. Hình dạng lỗi này phù hợp với mức F1 macro khoảng 0,4–0,6 của bài.
- Batch 32 với 2 epoch, không dừng sớm (IIoT phân tầng, 5 seed): FNN-ORG đạt 0,8965 ± 0,0118 với tiền xử lý thường và 0,8280 ± 0,0620 với tiền xử lý tác giả. Số epoch ít hoặc batch nhỏ **không** giải thích được số thấp; yếu tố chính là chuẩn hoá riêng từng tập.

## 14.4 Kết luận và mức độ tin cậy
- **IIoT: khớp một phần, có lời giải thích hợp lý.** Kết hợp chia thời gian trong từng lớp (theo câu chữ của bài) với tiền xử lý riêng từng tập (theo code tác giả) tái tạo được mức F1 baseline của bài: trung vị chênh lệch 0,00, 9/13 baseline lệch dưới 0,1. Cấu hình này cũng tái tạo được thứ hạng FS3 hạng 1. FS3 vẫn cao hơn bài khoảng 0,10, và Pha 1 lại thấp hơn bài (0,27 so với 0,68). Phần chênh lệch còn lại có thể do encoder Pha 1 của tác giả (không công bố) hoặc do seed. Đây là **giả thuyết giải thích**, không phải bằng chứng rằng tác giả đã chạy đúng như vậy. Cách tiền xử lý này là lỗi phương pháp (thống kê chuẩn hoá lấy từ chính tập test), nhưng nó không dùng nhãn của test.
- **BoT: chưa khớp.** Tiền xử lý tác giả giải thích được mức baseline (trung vị chênh lệch xấp xỉ 0 khi chỉ LabelEncode IP/port riêng từng tập), nhưng làm FS3 thấp hơn bài 0,3. Cách chia chính thức (Training/Testing) có thể là mảnh còn thiếu, nhưng chưa có dữ liệu để kiểm tra.
- Mọi kết quả 1 seed (đặc biệt các ô baseline không có "±") và các kết quả BoT FS3 3 lần chạy mỗi shot (bài dùng 5) đều là **số tạm thời**.
