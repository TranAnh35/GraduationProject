# PROTOCOL — dữ liệu, split và kế hoạch gate

Cách dữ liệu được chia và thứ tự các gate thực nghiệm. Quyết định thiết kế ở
[DESIGN.md](DESIGN.md); lịch sử đo ở [JOURNAL.md](JOURNAL.md).

---

## 1. Dữ liệu

81 file TDMS = 3 specimen × 3 sensor × 3 waveform × 3 liftoff. Tên file được parse
bởi `extract_file_metadata` (`src/data/split.py`); inventory phải đủ đúng factorial
81 ô — `split_by_k` fail cứng khi thiếu/trùng ô hoặc metadata không parse được.

### 1.0 Preprocessing canonical (`preprocess_file`, `src/data/preprocessing.py`)

Mọi caller — dataset train, đo premise, inference/downstream sau này — đi qua
**một hàm duy nhất** `preprocess_file(file_path) -> [270, 270, 128] float32`.
Pipeline theo đúng thứ tự code chạy:

1. `read_tdms_1d_waveforms`: đọc group `Waveform`, reshape `[N, samples]`,
   decimate chỉ số về 500 nếu cần, đảo ngược hàng lẻ của raster 2 chiều
   (`raster_correction=True`).
2. `linear_time_resample` nội suy tuyến tính 500 → 128 mẫu.
3. `apply_lowpass_filter`: Butterworth zero-phase `filtfilt`, order 4,
   cutoff 2500 Hz, fs = 25600 Hz.
4. `normalize_global_peak`: chia cả C-scan cho `max|x| + 1e-8` (một hằng số
   duy nhất — nhánh chuẩn hoá duy nhất còn lại).
5. Reshape `[300, 300, 128]` rồi `transform_cscan`: rotate 90°k, flip_lr,
   flip_ud, crop viền theo `data/ground_truth/raw_tdms_rotate_crop.csv`
   (crop mặc định 15px từ dòng `__global__`).

Transform được tra theo 3 mức: **basename** → **timestamp `YYYYMMDD_HHMMSS`**
→ **stem** (basename bỏ timestamp; cần cho file mà timestamp trong CSV bị ghi
sai — `hall_aircore_mixed_..._z3`: CSV ghi `20260125_215815` ≈ timestamp z1+3s
trong khi file thật là `20260126_094628`). Không khớp → `ValueError`
(fail-closed). Trên 81 file: 71 basename + 9 timestamp + 1 stem; stem ambiguity
→ raise. `load_transform_table`/`get_transform_table` parse CSV một lần;
`PairedPECTDataset` truyền `transform_table` dùng chung cho các file train.

### 1.1 Split (`split_by_k`)

- **source_pool**: 16 file = mức base của mỗi trục
  (`Hall_Air_Core, Hall_Pot_Core` × `Square, Gaussian` × `z1, z3` ×
  `Corrosion, Rivet_v1`) — tức 2×2×2×2.
- **test**: 65 file còn lại chia theo số trục lệch k so với base:

| k | Số ô | File/ô | Tổng | Nội dung |
|---:|---:|---:|---:|---|
| 1 | 4 | 8 | 32 | TMR / Chirp / z2 / Rivet_v2, mỗi trục 8 file |
| 2 | 6 | 4 | 24 | cặp trục |
| 3 | 4 | 2 | 8 | gần ngoài miền hoàn toàn |
| 4 | 1 | 1 | 1 | `Rivet_v2 + TMR + Chirp + z2` |

Báo cáo dạng bảng theo k. k=4 chỉ 1 file nên là giai thoại, không phải headline.
Membership đầy đủ của split nằm trong `source_pool` + `test` (đã sorted);
manifest train ghi lại `source_pool`/`train_files`/`val_files` để phát hiện drift.

### 1.2 Pair (`build_pairs`, `src/data/pairs.py`)

Chỉ dựng trong source pool. Luật allowed-pair: hai file phân biệt, đổi 1–3
nhân tố, giữ ít nhất 1 nhân tố.

| Họ | Định nghĩa | Số cặp (16 file) | Dùng ở |
|---|---|---:|---|
| S | cùng specimen, đổi 1–3 condition | 112 | pretrain |
| C | cùng condition, đổi specimen | 16 | pretrain |
| M | đổi cả specimen và condition | 96 | pretrain |

Tổng 224 cặp. Từ 2026-12-17 train dùng **cả 3 họ**: `train.py` truyền mọi cặp
có cả hai file ∈ train của fold vào `allowed_file_pairs`, và
`PairedPECTDataset` dựng `directed_pairs` trực tiếp từ danh sách đó (hỗ trợ
cặp xuyên specimen). Lưu ý F8: dense trên cặp đổi specimen là không xác định
(K3) — mọi đánh giá dense phải giới hạn họ S.

### 1.3 Val trong train (`leave_one_cell_out`)

8 fold trên 16 file pool: mỗi fold giữ 1 ô `(sensor, waveform, liftoff)` = 2 file
làm val (14 train / 2 val). Val có tổ hợp condition chưa thấy, mọi mức trục đều đã
thấy. Dùng cho early stop/chọn siêu tham số. CLI: `--fold 0..7` (mặc định `0` —
train trên 14 file, val 2 file không bao giờ vào dataset); `--fold -1` chỉ cho
run cuối train cả 16 file pool. Pair được dựng trên source_pool rồi lọc về các
cặp được phép (S/C/M) có cả hai file ∈ train — tương đương dựng trực tiếp trên
14 file train.

### 1.4 LOSO nội bộ

2 fold trên chính 16 file train: train trên 8 file của specimen này, đo trên 8
file của specimen kia. Tín hiệu "specimen mới" sớm nhất, không chạm test; phép
thử shortcut toạ độ.

## 2. Kế hoạch gate

Bốn gate G0–G3. **Trạng thái sau cắt tỉa 2026-12-17:** G0 và phần lớn G1 đã chạy
và có kết quả trong `experiments/rebuild/`; toàn bộ driver đã bị xoá nên các số
đó không tái lập được từ code hiện tại (bản driver ở commit `388ee83`). G2/G3
chưa chạy.

### G0 — Evaluator và baseline — **ĐÃ CHẠY (code đã xoá)**

Đã có: `src/evaluation/estimator.py` (dense duy nhất), `src/evaluation/baselines.py`
(B1/B2/B3), `src/data/background.py`, `split_by_k`/`leave_one_cell_out`.
Kết quả: `experiments/rebuild/G0.md` + `g0_baselines.json`.
**2026-12-17:** toàn bộ estimator/baselines/background đã xoá cùng quyết định
loại bỏ các đánh giá bị thiên kiến — spec protocol 3 lớp giữ ở DESIGN.md mục 6.

### G1 — Tokenizer, encoder, objective — **ĐÃ CHẠY (một phần)**

Đã có trong `src/`: tokenizer 129 kênh một nhánh không residual, predictor không
`c_B`, `L = pred + VICReg`, `RebuildTrainer`, CLI `src/train.py`. Đã chạy các arm
A0–A4/C-const/C-shuf/SIGReg/BT — tất cả đã bị xoá khỏi code sau khi kết luận
(JOURNAL). Kết quả: `experiments/rebuild/G1*.md`, `p0_tokenizer_*.json`,
`latent_suite_*.json`, `collapse_diag_*.json`.

**Vị trí hiện tại:** chưa arm/objective nào chứng minh được giá trị training so
với encoder ngẫu nhiên RND cùng tokenizer (JOURNAL 2026-12-16, hai lần đo).
Hướng đi tiếp theo **chưa chốt** — xem "Câu hỏi mở".

### G2 — Ablation và dọn code — **ĐANG LÀM (dọn code + Lean xong)**

Đã xoá: toàn bộ `experiments/drivers/`, `src/models/adaptation/`,
`src/models/legacy_inference/`, `src/downstream/`, `src/utils/`,
`src/pipeline/{protocols,model_types}.py`, `src/configs/{pipeline,
pretraining_scope}.json`, `audit/lint_doc_budget.py`, `tests/test_{context_audit,
proof_contracts}.py`. `src/` còn 24 module ≈ 2.8k dòng (sau đó còn 20 module
≈ 2.4k dòng — xem đoạn dưới).

Lean đã xây dựng lại phạm vi (2026-12-17): 17 module giữ lại, 4 module +
phần SIGReg + `pipelineNorm` (composition retired) xoá, `lake build` xanh,
227 định lý không `sorryAx` — chi tiết `proofs/README.md`.

Cùng ngày, đợt xoá thứ hai theo yêu cầu người dùng: `src/evaluation/`
(estimator + baselines — đánh giá cũ bị thiên kiến), `src/data/background.py`,
`tests/test_metric_differential.py`, 8 script probe một lần trong `scripts/`
(check_corrosion_*, find_real_corrosion_peaks, verify_corrosion_physics,
smoke_load_model, list_data_files, cache_multi_waveform_data); toàn bộ
`experiments/` artifact (restart/rebuild/cross_condition) xoá khỏi đĩa.
`src/` còn 20 module ≈ 2.4k dòng; `scripts/` chỉ giữ GT tools + đo vật lý.

### G3 — Kết luận — chưa chạy

LOSO 3 fold specimen, label permutation, bảng k đầy đủ, báo cáo cuối
`experiments/rebuild/final.md`.

## 3. Rủi ro và điều kiện dừng

| Rủi ro | Xác suất | Dấu hiệu | Hành động |
|---|---|---|---|
| Tín hiệu 0.5% không học được | cao | trained ≈ RND ở lớp 2 | dừng nhánh latent, chuyển hẳn sang nền + residual (B2) |
| `L_suff`/CARE học tầm thường | đã xảy ra | AP không tăng dù loss về 0 | đã loại khỏi code |
| 16 file train quá ít | trung bình | LOSO nội bộ về chance | báo cáo trung thực, không mở rộng test |
| k=4 chỉ 1 file | chắc chắn | — | không dùng làm headline |
| Alignment không mang thông tin | trung bình | trained ≈ RND | xem hướng đi bên dưới |

## 4. Câu hỏi mở

Theo nhật ký 2026-12-16, JEPA training như hiện tại không cộng thêm giá trị đo
được so với encoder ngẫu nhiên trên cả tokenizer residual lẫn không-residual.
Ba hướng đang mở, **chưa chốt**:

- **(A)** Sửa tokenizer (ứng viên: biến thể V1 bỏ căn dấu cũ) rồi sàng lọc
  objective bằng cổng tương đối so với RND.
- **(B)** Bỏ latent training; phát triển trực tiếp trên token + đầu đọc.
- **(C)** Đặt lại giả định alignment tầng patch (predictor dự đoán cùng toạ độ
  giữa hai condition có thể là bài toán không có nghiệm ổn định — K2).

Quy tắc: hướng mới phải ghi vào DESIGN.md/PROTOCOL.md trước khi train; mọi so
sánh "tốt hơn" phải qua đủ ba lớp đánh giá ở DESIGN.md mục 6 và control RND.
