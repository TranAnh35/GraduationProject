# PLAN — PECT-JEPA (index)

Tài liệu này là điểm vào. Nội dung chuyên biệt nằm ở `docs/`; quyết định mới
sửa tài liệu **trước**, rồi mới sửa code. Rollback bằng git; không tạo package
song song.

| File | Chức năng |
|---|---|
| `docs/DESIGN.md` | Mục tiêu, hiện trạng đo được, quyết định thiết kế, kiến trúc, loss, chấm điểm 3 lớp, baseline/control |
| `docs/PROTOCOL.md` | Split/pair/val/LOSO, kế hoạch gate G0–G3 và trạng thái, rủi ro, câu hỏi mở |
| `docs/JOURNAL.md` | Nhật ký thực nghiệm theo thời gian; mục bị thay thế được đánh dấu |
| `AGENTS.md` | Quy tắc làm việc, gate, bất biến |
| `proofs/PREMISES.md` | Trạng thái tiền đề của chứng minh Lean |
| `proofs/README.md` | Phạm vi Lean hiện hành (đang xây dựng lại) |

---

## Trạng thái hiện tại (2026-12-17, nhánh `rebuild/core` @ `ae5390a`)

**Đường chạy duy nhất:** `python -m src.train` → `src/train.py` →
`src/pipeline/trainer.py` (`RebuildTrainer`). Không còn đường canonical.

**Code:** `src/` 20 module ≈ 2.4k dòng. Cây phụ thuộc:
`configs, utils < data < models < pipeline`.

**Quyết định còn sống** (chi tiết ở DESIGN.md mục 3):

- Tokenizer 129 kênh, **không trừ nền**: `s·x_p/ptp(b)` + kênh
  `log(ptp(x_p)/ptp(b))`; căn dấu theo đỉnh nền median trong patch.
- Encoder 4-block transformer D=64; predictor **không** condition token;
  target = EMA (mặc định) hoặc stop-grad (`--no-ema`).
- Loss = L1 thô trên latent (`pred_loss_type="l1"`, default từ 2026-12-17;
  `--pred-loss-type normalized_l1` giữ arm z-score) + VICReg scan-centered
  (`--no-vicreg` để tắt).
- Không còn arm/control/L_suff/CARE/SIGReg/BT — đã xoá 2026-12-17 sau khi các
  thí nghiệm tương ứng không thắng control (JOURNAL).
- Split duy nhất: `split_by_k` → 16 file pool + 65 test theo k=1..4;
  `leave_one_cell_out` → 8 fold val; pretrain mọi họ cặp S/C/M trong train
  fold (fold0: 170 cặp — D12, DESIGN.md).
- Eval: **đã xoá toàn bộ** `src/evaluation/` + `src/data/background.py` +
  `tests/test_metric_differential.py` (2026-12-17, quyết định của người dùng:
  các đánh giá trước bị thiên kiến, không còn giá trị tham khảo). Khi quay lại
  thực nghiệm phải viết lại estimator + driver chấm từ đầu; định nghĩa
  baseline B1/B2/B3 và protocol 3 lớp giữ ở DESIGN.md mục 6 làm spec.

**Kết luận nghiên cứu hiện tại:** JEPA training như đã thử **không chứng minh
được giá trị so với encoder ngẫu nhiên** trên cả hai tokenizer (JOURNAL
2026-12-16). Ba hướng mở chưa chốt: (A) sửa tokenizer rồi sàng objective,
(B) bỏ latent training phát triển token+readout, (C) đặt lại giả định
alignment tầng patch — chi tiết ở PROTOCOL.md mục 4.

**Bất biến số:** `src/configs/config.py` (grid_stride=4, star_radii=(2,4,7),
25 probe, 9 target/16 context) là nguồn sự thật duy nhất; `tests/` pin các
giá trị này. `pipeline.json` đã xoá — contract Lean↔code đang được xây dựng
lại (xem `proofs/`).

**Gate nhanh (local, không dữ liệu):**

```
python -m unittest discover -s tests -p "test_import_boundaries.py"
python -m unittest discover -s tests -p "test_split_protocol.py"
python audit/lint_import_boundaries.py --root .
python audit/lint_doc_links.py --repo-root .
python -m ruff check --no-cache src tests audit
```

(env torch: `C:\Users\VoDanhDay\miniconda3\envs\ndt\python.exe` — chạy thêm
`test_g1_core.py`, `test_train_cli_contract.py`, `test_full_pairing_dataset.py`
khi có `data/`.)
