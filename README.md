# fs3-repro — Tái hiện FS3 (ACSAC 2023)

Repo này tái hiện bài báo

> Ayesha S. Dina, A. B. Siddique, D. Manivannan. **FS3: Few-Shot and Self-Supervised Framework for Efficient Intrusion
> Detection in Internet of Things Networks.** ACSAC '23, tr. 138–149, 2023. DOI: [10.1145/3627106.3627193](https://doi.org/10.1145/3627106.3627193)

```bibtex
@inproceedings{dina2023fs3,
  title     = {FS3: Few-Shot and Self-Supervised Framework for Efficient Intrusion Detection in Internet of Things Networks},
  author    = {Dina, Ayesha S. and Siddique, A. B. and Manivannan, D.},
  booktitle = {Proceedings of the 39th Annual Computer Security Applications Conference (ACSAC '23)},
  pages     = {138--149},
  year      = {2023},
  doi       = {10.1145/3627106.3627193}
}
```

FS3 gồm ba pha: **(1)** encoder TabMlp học tự giám sát (EncoderDecoder, che 20% đặc trưng) trên dữ liệu không nhãn;
**(2)** tinh chỉnh contrastive (Triplet loss + Multi-Similarity miner) chỉ với S = 5 hoặc 10 mẫu có nhãn mỗi lớp;
**(3)** phân loại k-NN (FAISS, k = 5) trên 20% train có nhãn với trọng số lớp *sub-sampled*
W_i = max(1 − √(t / p_i), a) (Eq. 2). Bài đánh giá trên WUSTL-EHMS, WUSTL-IIoT và BoT-IoT (Bảng 4: so với 13 phương pháp;
Bảng 5: ablation từng pha).

Repo đóng gói code tái hiện (pipeline FS3 + 13 baseline cài lại), cấu hình cho từng bảng, kết quả đã chạy và báo cáo.
Code gốc của tác giả: https://github.com/ayeshasdina/FS3 (repo này không kèm code tác giả: ba script của tác giả được viết lại thành `fs3 run`, giữ nguyên thuật toán;
split EHMS và encoder `Tabmlp_EM70.pt` của tác giả chỉ dùng làm dữ liệu đầu vào).

## Kết quả chính

**Mức tái hiện: một phần.** Bảng dưới là F1 macro của FS3 (Bảng 4, “FS3 AVG 5-Shot / 10-Shot”); ± là độ lệch chuẩn giữa
các lần chạy (EHMS 20 lần/shot, IIoT/BoT 5 lần, các dòng ghi “3 lần/shot” là số **tạm thời**; độ lệch chuẩn tính với ddof=1 cho các lần chạy 11/10 và 20/10, ddof=0 cho đợt 27/10). Toàn bộ P/R/F1 ở
[`results/bang4_fs3_bai_vs_tai_hien.csv`](results/bang4_fs3_bai_vs_tai_hien.csv).

| Bộ dữ liệu | Cấu hình tái hiện | Bài: F1 5-shot | Tái hiện: F1 5-shot | Bài: F1 10-shot | Tái hiện: F1 10-shot |
|---|---|---|---|---|---|
| WUSTL-EHMS | split tác giả, encoder tác giả, tiền xử lý fit một lần | 0,9801 | 0,9660 ± 0,0262 | 0,9809 | 0,9914 ± 0,0069 |
| WUSTL-EHMS | như trên, tiền xử lý y hệt code tác giả (fit riêng từng tập) | 0,9801 | 0,8409 ± 0,2545 | 0,9809 | 0,9616 ± 0,1247 |
| WUSTL-EHMS | bỏ SrcAddr/DstAddr/SrcMac/DstMac (không rò rỉ), Pha 1 tự huấn luyện | 0,9801 | 0,7675 ± 0,0246 | 0,9809 | 0,7854 ± 0,0143 |
| WUSTL-EHMS | encoder tác giả, SrcMac hoán vị (cắt rò rỉ) | 0,9801 | 0,7589 ± 0,0242 | 0,9809 | 0,7887 ± 0,0105 |
| WUSTL-IIoT | chia phân tầng, fit một lần | 0,7017 | 0,9169 ± 0,0086 | 0,7144 | 0,9191 ± 0,0072 |
| WUSTL-IIoT | chia thời gian trong từng lớp, fit một lần | 0,7017 | 0,8842 ± 0,0064 | 0,7144 | 0,8864 ± 0,0050 |
| WUSTL-IIoT | **chia thời gian trong từng lớp + tiền xử lý tác giả** (gần bài nhất) | 0,7017 | 0,7987 ± 0,0290 | 0,7144 | 0,8099 ± 0,0370 |
| BoT-IoT | chia phân tầng (tự chia), 15 đặc trưng, fit một lần | 0,5960 | 0,8521 ± 0,0195 | 0,6046 | 0,9036 ± 0,0242 |
| BoT-IoT | bỏ saddr/daddr/sport/dport | 0,5960 | 0,9089 ± 0,0091 | 0,6046 | 0,9102 ± 0,0199 |
| BoT-IoT | fit một lần + LabelEncode IP/port riêng từng tập (3 lần/shot) | 0,5960 | 0,3051 ± 0,0667 | 0,6046 | 0,3232 ± 0,0479 |
| BoT-IoT | tiền xử lý tác giả (3 lần/shot) | 0,5960 | 0,2387 ± 0,0250 | 0,6046 | 0,2258 ± 0,0179 |

![F1 5-shot: bài vs tái hiện](docs/figures/f1_5shot_bai_vs_tai_hien.png)

Kết luận:

1. **Tiền xử lý fit một lần trên train**: EHMS khớp bài (sai lệch F1 ≤ 0,015); IIoT và BoT **cao hơn bài 0,18–0,30 F1**.
   Các baseline tái hiện cũng cao hơn bài cùng chiều (trung vị +0,28 F1 trên IIoT, +0,17 trên BoT).
2. **Tiền xử lý theo từng tập như code tác giả** (TabPreprocessor/chuẩn hoá và LabelEncode cổng tính riêng trên train,
   valtest, test) trên **IIoT chia thời gian trong từng lớp** (khớp câu chữ và Bảng 2 của bài) tái hiện được mức baseline của
   Bảng 4 (trung vị chênh lệch +0,00 F1, 9/13 baseline lệch < 0,1) và **FS3 xếp hạng 1/14 như bài** (F1 0,7987 / 0,8099,
   vẫn cao hơn bài ~0,10).
3. **BoT-IoT**: cùng kiểu tiền xử lý đó đưa baseline về vùng số của bài nhưng **FS3 sụp xuống 0,24–0,32** (bài 0,60) và xếp 8/12, 8/10.
   Chưa tìm được cấu hình khớp cả FS3 lẫn baseline; split chính thức Training/Testing chưa chạy vì thiếu file.
4. **EHMS phụ thuộc rò rỉ nhãn qua SrcMac** (SrcMac trùng 100% với nhãn). Cắt rò rỉ (bỏ MAC/IP hoặc hoán vị SrcMac) → F1 ≈ 0,76–0,79,
   đúng mức baseline của bài (các baseline bỏ MAC/IP khớp bài < 0,01 ở 9/13 phương pháp).
5. **Thứ hạng FS3 khi FS3 và baseline dùng cùng tiền xử lý fit một lần và cùng tập đặc trưng**: EHMS bỏ MAC/IP 8/14, IIoT 7/14
   (cả phân tầng lẫn thời gian/lớp), BoT 4/14 (EHMS đủ cột: 11/14). Bài xếp FS3 hạng 1 ở cả ba
   ([`results/thu_hang_fs3_so_voi_baseline.csv`](results/thu_hang_fs3_so_voi_baseline.csv)).

Chi tiết: [`docs/bao_cao_tai_hien.md`](docs/bao_cao_tai_hien.md) (báo cáo đầy đủ),
[`docs/sai_khac_so_voi_bai.md`](docs/sai_khac_so_voi_bai.md) (khác biệt cài đặt và kết quả).

## Cài đặt

Đã kiểm tra trên Linux aarch64, Python 3.11, chạy CPU.

```bash
git clone <url-repo> fs3-repro && cd fs3-repro
python -m venv .venv && source .venv/bin/activate          # hoặc: conda env create -f environment.yml
pip install -e ".[baselines,dev]"
pip install --no-deps -r requirements/widedeep.txt          # pytorch-widedeep 1.2.1 đúng bản tác giả (cài --no-deps)
fs3 --help
pytest                                                       # smoke test trên dữ liệu giả, ~1–2 phút
```

Phiên bản ghim trong `pyproject.toml` lấy từ `pip freeze` của môi trường đã sinh kết quả
(`requirements/pip_freeze_fs3.txt`, `requirements/pip_freeze_fs3_baselines.txt`). Trên máy thí nghiệm torch là bản
`2.14.1+cu130` nhưng mọi lần chạy đều dùng CPU (đặt `CUDA_VISIBLE_DEVICES=`).

## Chuẩn bị dữ liệu

Dữ liệu và checkpoint **không** nằm trong git.

```bash
export RAW_DIR=$PWD/data/raw DATA_DIR=$PWD/data OUT_DIR=$PWD/runs THREADS=6
bash scripts/download_data.sh     # split EHMS + Tabmlp_EM70.pt của tác giả, WUSTL-IIoT-2021
# BoT-IoT 5% 10-best: tải thủ công UNSW_2018_IoT_Botnet_Final_10_Best.csv vào $RAW_DIR/BoT-IoT/
bash scripts/prepare_data.sh      # tạo split + huấn luyện encoder Pha 1 (configs/data_prep.yaml)
```

Có thể bỏ bước huấn luyện Pha 1 bằng cách tải các encoder đã dùng trong báo cáo từ **GitHub Release v0.1.0**
(12 file `.pt`, mỗi file ~0,2 MB; tên file, kích thước, md5 ở [`docs/checkpoints.md`](docs/checkpoints.md)).
Nguồn dữ liệu, cách chia và số dòng: [`docs/du_lieu.md`](docs/du_lieu.md).

## Chạy từng bảng

Mỗi bảng là một file YAML trong `configs/`; mỗi mục là một lệnh CLI với tham số lấy đúng từ script đã sinh kết quả.

| Bảng / mục | Lệnh | Kết quả (JSONL) |
|---|---|---|
| Bảng 4 + Bảng 5, WUSTL-EHMS | `bash scripts/run_table4_ehms.sh` | `$OUT_DIR/runs/ehms20_*.jsonl`, `$OUT_DIR/runs2/ehms_*.jsonl` |
| Bảng 4 + Bảng 5, WUSTL-IIoT | `bash scripts/run_table4_iiot.sh` | `$OUT_DIR/runs*/iiot_*.jsonl` |
| Bảng 4 + Bảng 5, BoT-IoT | `bash scripts/run_table4_bot.sh` | `$OUT_DIR/runs*/bot_*.jsonl` |
| Bảng 4, 13 baseline | `bash scripts/run_table4_baselines.sh` | `$OUT_DIR/runs_bl/bl_*.jsonl`, `$OUT_DIR/runs3/bl_*.jsonl` |
| Tổng hợp | `bash scripts/aggregate_results.sh` | `results/tong_hop/summary.{json,txt}`, `tong_hop_ket_qua.csv` |

Bảng 5 (ablation) không cần chạy riêng: mỗi lần chạy FS3 ghi luôn các dòng `phase1_ssl` (Pha 1 + KNN),
`phase2_finetuned` (Pha 2 + KNN cổ điển / nghịch đảo cỡ lớp) và `phase3_fs3` (FS3 đầy đủ).

Chạy một thí nghiệm:

```bash
fs3 exp configs/table4_iiot.yaml --list                          # liệt kê
fs3 exp configs/table4_iiot.yaml --only iiot_timecls_auth         # cấu hình gần bài nhất
fs3 exp configs/table4_iiot.yaml --only iiot_timecls_auth --dry_run   # chỉ in lệnh
# hoặc gọi trực tiếp:
fs3 run --dataset iiot --data_dir $DATA_DIR/data_iiot_timecls --pretrained $DATA_DIR/data_iiot_timecls/Tabmlp_iiot100.pt \
        --prep faithful --port_cols Sport Dport --t 1e-5 --shots 5 10 --runs 5 --val_max 1306 --out $OUT_DIR/runs3/x.jsonl
fs3 baselines --data_dir $DATA_DIR/data_iiot_timecls --dataset iiot --setting iiot_timecls_auth \
        --perset_le Sport Dport --norm_perset --methods FNN-ORG CNN-ORG --out $OUT_DIR/runs3/bl_iiot.jsonl
```

Tổng hợp lại từ JSONL gốc đi kèm repo (không cần dữ liệu): `fs3 aggregate results/raw/runs3 --out_dir results/tong_hop -v`.

Các chế độ chính của `fs3 run`:

| Cờ | Ý nghĩa |
|---|---|
| `--prep faithful` | tiền xử lý y hệt code tác giả: TabPreprocessor fit riêng trên từng tập |
| `--prep fit_once` | TabPreprocessor fit một lần trên train, cổng dùng chung một bảng mã |
| `--port_cols C ...` | các cột LabelEncode (riêng từng tập nếu `faithful` hoặc `--le_perset`) |
| `--le_perset` | với `fit_once`: vẫn LabelEncode `port_cols` riêng từng tập (biến thể BoT `bot_le`) |
| `--fs_from_sub` | lấy tập few-shot từ 20% train (đúng câu chữ bài) thay vì toàn bộ train (đúng code) |
| `--k_list`, `--t_list` | tính thêm biến thể k và t từ cùng một lần tìm kiếm FAISS |
| `--val_max N` | tập con phân tầng N dòng của valtest cho loss early stopping |

Các biến thể dữ liệu (`configs/data_prep.yaml`): IIoT `strat` / `time` / `time_class`; BoT bỏ IP (`bot_noip`) hoặc bỏ IP+cổng
(`bot_noipport`); EHMS bỏ MAC/IP (`ehms_noleak`) hoặc hoán vị SrcMac (`ehms_permmac`); BoT split chính thức
(`bot_official`, **chưa chạy** vì thiếu file).

## Kiểm tra tương đương với code trước khi đóng gói

Trước khi đóng gói, package được chạy song song với các script cũ (bản cuối `fs3_run.py`, `fs3_prep2.py`, `fs3_prep.py`,
`fs3_baselines.py`) trên cùng input nhỏ, cùng 2 luồng CPU, trên máy thí nghiệm (30/10/2026). Mọi chỉ số (P/R/F1, F1 weighted,
F1 từng lớp, ma trận nhầm lẫn, biến thể k/t, số epoch, best val loss) **trùng khớp tuyệt đối** (chênh lệch lớn nhất = 0):

| Phép thử | Input | Số dòng kết quả | Ví dụ F1 (gốc = mới) | Chênh lệch lớn nhất |
|---|---|---|---|---|
| `fs3 run --prep fit_once`, 5-shot, 1 lần, 2 epoch | EHMS thật (split + encoder tác giả) | 6 | FS3 0,910333; Pha 1 0,909451 | 0 |
| `fs3 run --prep faithful`, 5+10-shot, 1 lần, 2 epoch | EHMS thật | 9 | FS3 5-shot 0,894383; 10-shot 0,931856 | 0 |
| `fs3 run --prep faithful --port_cols Sport Dport --k_list 1 3 --t_list 1e-3 1e-4` | tập con thật IIoT thời gian/lớp (1.000 / 238 / 626 dòng, 5 lớp) | 6 | FS3 0,835759 | 0 |
| `fs3 run --prep fit_once --le_perset --port_cols sport dport saddr daddr` | BoT giả (850 dòng) | 6 | FS3 0,561616 | 0 |
| `fs3 baselines` 13 phương pháp, `--perset_le --norm_perset`, 2 epoch, CTGAN 2 epoch | tập con thật IIoT | 13 | DBN-IDS 0,247071; DBN-IDS-fcfix 0,381551 | 0 |
| `fs3 prepare --split strat / time / time_class` (+ pretrain 1 epoch) | CSV giả kiểu IIoT | 3 split | parquet + `fs3_cfg.json` giống hệt; state_dict encoder giống hệt | 0 |
| `fs3 prepare --dataset bot --split strat` (thay `fs3_prep.py`) | CSV giả kiểu BoT 10-best | 1 split | parquet giống hệt; encoder giống hệt; `fs3_cfg.json` chỉ thêm khoá `"dropped": []` | 0 |
| `fs3 prepare --from_dir --drop SrcAddr DstAddr SrcMac DstMac` (+ pretrain 200-70) | EHMS thật | 1 split | parquet + cfg + encoder giống hệt | 0 |
| `fs3 permute --cols SrcMac --seed 0` | EHMS thật | 3 file | trùng từng giá trị với `data_ehms_permmac` đã dùng trong báo cáo | — |

Input nhỏ nên các con số trên **không** có ý nghĩa về hiệu năng; mục đích chỉ là chứng minh tương đương với code đã sinh
kết quả. Kiểm thử đơn vị/CLI trên dữ liệu giả: `pytest` (11 test).

## Sai khác so với bài

Tóm tắt (đầy đủ ở [`docs/sai_khac_so_voi_bai.md`](docs/sai_khac_so_voi_bai.md)):
- Encoder Pha 1 cho IIoT/BoT (và biến thể EHMS) tự huấn luyện vì repo tác giả chỉ có encoder EHMS; số epoch/batch là giả định.
- BoT-IoT tự chia phân tầng từ file gộp 5% 10-best (cỡ tập khớp bài, lớp hiếm lệch vài dòng); split chính thức chưa chạy.
- 13 baseline được cài lại bằng PyTorch theo repo của từng bài (bài FS3 không công bố code baseline); thêm biến thể
  `DBN-IDS-fcfix` sửa lỗi lớp Linear không được huấn luyện của repo DBN gốc.
- faiss-cpu thay faiss-gpu; torch/pandas/numpy/sklearn mới hơn bản tác giả.
- Early stopping trên IIoT/BoT dùng tập con 1.306 dòng của valtest.

## Cấu trúc thư mục

```
fs3-repro/
├── README.md
├── pyproject.toml            # package `fs3`, entry point `fs3`
├── environment.yml
├── requirements/             # widedeep.txt (cài --no-deps), pip freeze của môi trường đã chạy
├── configs/                  # data_prep, table4_ehms, table4_iiot, table4_bot, table4_baselines, aggregate (.yaml)
├── src/fs3/                  # data/, models/, training/, evaluation/, baselines/, pipeline.py, cli.py
├── scripts/                  # run_table4_*.sh, prepare_data.sh, download_data.sh, guard.sh, smoke_ehms.sh
├── results/                  # CSV so sánh bài vs tái hiện (tên cột tiếng Việt) + raw/ JSONL gốc
├── docs/                     # bao_cao_tai_hien.md, sai_khac_so_voi_bai.md, du_lieu.md, kien_truc.md, checkpoints.md, figures/
└── tests/                    # pytest trên dữ liệu giả
```

| File trong `results/` | Nội dung |
|---|---|
| `bang4_fs3_bai_vs_tai_hien.csv` | FS3 AVG 5/10-shot, P/R/F1, mọi cấu hình (138 dòng) |
| `bang4_baseline_bai_vs_tai_hien.csv` | 13 baseline + fcfix, mọi thiết lập (405 dòng) |
| `bang5_ablation_bai_vs_tai_hien.csv` | ablation Pha 1 / Pha 2 / Pha 3 (109 dòng) |
| `thu_hang_fs3_so_voi_baseline.csv` | thứ hạng FS3 theo F1 trong từng thiết lập |
| `ket_qua_tai_hien_day_du.csv` | bảng gốc đầy đủ 652 dòng (gộp ba bảng trên) |
| `raw/runs*/` | JSONL gốc của mọi lần chạy (`runs/` 11/10, `runs2/` + `runs_bl/` 20/10, `runs3/` 27/10/2026) và `runs3/summary.*` |

Kiến trúc code: [`docs/kien_truc.md`](docs/kien_truc.md).

## Giấy phép

MIT (xem `LICENSE`). Dữ liệu và encoder `Tabmlp_EM70.pt` thuộc tác giả tương ứng.
