# Kiến trúc code

```
src/fs3/
  cli.py                 # điểm vào `fs3` (prepare | permute | run | baselines | aggregate | exp)
  experiments.py         # đọc configs/*.yaml, mở rộng ${VAR}, chạy từng thí nghiệm trong tiến trình con
  utils.py               # số luồng, ghi JSONL, mở rộng biến môi trường
  data/
    io.py                # đọc/ghi split {train,valtest,test}RawData.*, fs3_cfg.json, cột EHMS mặc định
    splits.py            # chia IIoT (strat/time/time_class), BoT (strat/official), from_dir + drop, hoán vị cột
    preprocess.py        # FS3Preprocessor: TabPreprocessor 'faithful' (riêng từng tập) / 'fit_once'; mã hoá cổng
  models/encoder.py      # TabMlp, nạp checkpoint Pha 1, tính embedding
  training/
    pretrain.py          # Pha 1: EncoderDecoderTrainer(masked_prob=0.2)
    finetune.py          # Pha 2: TripletMarginLoss(0.1) + MultiSimilarityMiner(0.1), batch 5, early stopping
  evaluation/
    knn.py               # Pha 3: FAISS IndexFlatL2, k láng giềng, trọng số classical / inverse / sub-sampled (Eq. 2)
    metrics.py           # P/R/F1 macro, F1 weighted, F1 từng lớp, ma trận nhầm lẫn
  pipeline.py            # run_fs3: Pha 1 -> (S-shot × runs: Pha 2 -> Pha 3) -> JSONL
  baselines/
    models.py            # FNN, CNN, CNN-BiLSTM, PB-DID, RBM/DBN
    losses.py            # focal (alpha, gamma theo bài), soft-Dice
    preprocessing.py     # L2 / min-max / one-hot, chế độ norm_perset
    training.py          # vòng huấn luyện Adam + early stopping, random oversampling
    runner.py            # run_baselines: 13 phương pháp + DBN-IDS-fcfix, CTGAN, ghép dữ liệu phụ PB-DID
  aggregate.py           # gộp JSONL -> summary.json / summary.txt / tong_hop_ket_qua.csv
```

## Luồng FS3 (`fs3 run`)

1. Đọc split, (tuỳ chọn) lấy tập con phân tầng `--val_max` của valtest cho loss early stopping.
2. `LabelEncoder` nhãn trên hợp ba tập; dựng `FS3Preprocessor` theo `--prep` và `--port_cols`.
3. Tập con chỉ mục KNN: `pd.Series(y_train).sample(n=int(0.2·N), random_state=10)` — cố định cho mọi lần chạy.
4. Trọng số: `W_i = max(1 − sqrt(t / p_i), a)` với `p_i` là tỉ lệ lớp trong toàn bộ train (t=1e-4 EHMS, 1e-5 IIoT/BoT; a=0.1).
5. Pha 1 (`phase1_ssl`): encoder tự giám sát + KNN ba chiến lược.
6. Với mỗi S ∈ `--shots`, mỗi run: seed = 1000·S + run; lấy S mẫu/lớp (`groupby(Label).sample`), tinh chỉnh contrastive,
   đánh giá KNN → `phase2_finetuned` (classical, inverse_class_size) và `phase3_fs3` (subsampled = FS3 đầy đủ).
7. `--k_list`, `--t_list`: biến thể k và t tính từ cùng một lần tìm kiếm FAISS (lưu trong trường `variants`).

Thứ tự gọi bộ sinh ngẫu nhiên giữ y hệt script gốc nên cùng input cho cùng số (xem smoke test trong README).

## Định dạng JSONL
- FS3: `phase, shots, run, seed, strategy, precision, recall, f1, f1_weighted, f1_per_class, cm, pred_counts,
  epochs_run, best_val_loss, train_time_s, fewshot_index[:50], dataset, tag, prep, t, k, percentage, port_cols, le_perset, fs_from_sub`.
- Baseline: `setting, dataset, method, precision, recall, f1, seed, pred_counts, time_s, bs, epochs, n_train, ...,
  f1_weighted, f1_per_class, cm, perset_le, norm_perset, no_early, maxep`; phương pháp lỗi ghi `{setting, method, error}`.
