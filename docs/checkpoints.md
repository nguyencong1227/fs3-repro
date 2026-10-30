# Checkpoint encoder Pha 1

Checkpoint **không** nằm trong git. Chúng được đính kèm ở GitHub Release `v0.1.0` của repo này (mục *Assets*).
Mỗi file là toàn bộ đối tượng `EncoderDecoderModel` của pytorch-widedeep 1.2.1, lưu bằng `torch.save(model)`;
nạp bằng `torch.load(path, weights_only=False)` (xem `fs3.models.encoder.load_encoder`).

Tên asset trên Release = đường dẫn tương đối, thay `/` bằng `__`. Sau khi tải, đặt file về đúng chỗ (cột *Đặt vào*),
ví dụ:

```bash
mkdir -p "$DATA_DIR/data_iiot" && mv data_iiot__Tabmlp_IIoT100.pt "$DATA_DIR/data_iiot/Tabmlp_IIoT100.pt"
md5sum -c checkpoints.md5      # file md5 kèm theo trên Release
```

| Tên file trên Release | Đặt vào | Kích thước (byte) | md5 | Mô tả |
|---|---|---|---|---|
| `pretrain__Tabmlp_EM70.pt` | `${DATA_DIR}/pretrain/Tabmlp_EM70.pt` | 200.702 | `4cd8ec649274495134c68f2f12bf12fe` | Encoder Pha 1 EHMS của tác giả (TabMlp 200-70), dùng cho mọi số EHMS chính và ehms_permmac |
| `data_bot_noipport__Tabmlp_bot100.pt` | `${DATA_DIR}/data_bot_noipport/Tabmlp_bot100.pt` | 198.513 | `39917b66a8a29a328ecfec037d5b6877` | BoT bỏ saddr/daddr/sport/dport |
| `data_bot_noip__Tabmlp_bot100.pt` | `${DATA_DIR}/data_bot_noip/Tabmlp_bot100.pt` | 201.841 | `abf363eae80f1b2801d636d646a1224e` | BoT bỏ saddr/daddr |
| `data_bot__Tabmlp_bot100.pt` | `${DATA_DIR}/data_bot/Tabmlp_bot100.pt` | 252.087 | `1b92e7d65a0b4728852a33e320196451` | BoT phân tầng, 15 đặc trưng, 5 epoch |
| `data_ehms_noleak__Tabmlp_ehms100.pt` | `${DATA_DIR}/data_ehms_noleak/Tabmlp_ehms100.pt` | 187.073 | `88b6eade2398829e61149f5071f790c2` | EHMS bỏ MAC/IP, Pha 1 tự huấn luyện |
| `data_ehms_ownp1__Tabmlp_ehms100.pt` | `${DATA_DIR}/data_ehms_ownp1/Tabmlp_ehms100.pt` | 203.409 | `45feefce531f7e97c98ab2b1f197d94d` | EHMS Pha 1 tự huấn luyện (200-70, 50 epoch), đủ cột |
| `data_iiot_p1e0__Tabmlp_iiot100.pt` | `${DATA_DIR}/data_iiot_p1e0/Tabmlp_iiot100.pt` | 249.861 | `a6270ab58ab1bde838169d3c61524a29` | IIoT phân tầng, không huấn luyện (khởi tạo seed 0) |
| `data_iiot_p1e1__Tabmlp_iiot100.pt` | `${DATA_DIR}/data_iiot_p1e1/Tabmlp_iiot100.pt` | 249.861 | `796377c7e6d89f4c6ce1976fc1130c83` | IIoT phân tầng, 1 epoch |
| `data_iiot__Tabmlp_IIoT100.pt` | `${DATA_DIR}/data_iiot/Tabmlp_IIoT100.pt` | 249.285 | `e4874815e7f00dcdeb4be84840324c11` | IIoT phân tầng, 5 epoch |
| `data_iiot_timecls_p1e0__Tabmlp_iiot100.pt` | `${DATA_DIR}/data_iiot_timecls_p1e0/Tabmlp_iiot100.pt` | 249.861 | `a6270ab58ab1bde838169d3c61524a29` | IIoT thời gian/lớp, không huấn luyện (trùng md5 với data_iiot_p1e0 vì cùng kiến trúc + seed 0) |
| `data_iiot_timecls__Tabmlp_iiot100.pt` | `${DATA_DIR}/data_iiot_timecls/Tabmlp_iiot100.pt` | 249.861 | `40d416823842b6dee40c41bd91bee01b` | IIoT thời gian trong từng lớp, 5 epoch |
| `data_iiot_time__Tabmlp_iiot100.pt` | `${DATA_DIR}/data_iiot_time/Tabmlp_iiot100.pt` | 249.861 | `a390c4a8b84a3f472c23dd991f919b32` | IIoT thời gian toàn cục |

Ghi chú:
- `Tabmlp_EM70.pt` là file của tác giả (thư mục `pretrain/` trong repo gốc https://github.com/ayeshasdina/FS3); đưa lên
  Release chỉ để tiện, nguồn gốc và bản quyền thuộc tác giả.
- Các encoder khác được huấn luyện lại bằng `fs3 prepare` (configs/data_prep.yaml). Huấn luyện lại trên máy khác có thể
  cho trọng số khác vài bit (thứ tự cộng dấu phẩy động theo số luồng), nên md5 chỉ dùng để kiểm tra file tải về.
- md5 và kích thước được tính trực tiếp trên máy thí nghiệm ngày 30/10/2026.
