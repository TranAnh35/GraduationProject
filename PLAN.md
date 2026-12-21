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
- Eval: driver thực nghiệm ở `experiments/drivers/` (eval_latent,
  eval_anomaly, eval_downstream, eval_test, grad_conflict) — suite probe
  trên frozen latent + zero-shot test k-axis; `src/evaluation/` vẫn trống.
  Protocol downstream: encoder freeze → probe LogReg/KNN/MLP train trên
  latent file train, chấm val/test (JOURNAL 2026-12-19→21).

**Cấu hình ứng viên canonical (2026-12-21):** all-family pairs (S,C,M) +
`pred_loss_type="l1"` + EMA + VICReg + `aux_decode_weight=0.5` +
`aux_channel_weights=[0.2,1,0.2]` (nhấn kênh log_resid_energy). Cải tiến
+0.048 mean logreg AUC trên 8-fold LOCO so weights đều, không hại metric
JEPA (JOURNAL).

**Kết luận nghiên cứu hiện tại (zero-shot test 65 file, 2026-12-21):**
defect patch presence — latent MLP AUC 0.574 tổng; **transfer tốt qua
liftoff z2 (0.80) và specimen Rivet_v2 (0.74) nơi raw probe ~chance,
nhưng chết trên waveform Chirp (0.48) và sensor TMR (~0.53)** → JEPA
latent đạt invariance đúng mục tiêu ở các trục đo-điều, giới hạn còn
lại là defect signature vật lý theo condition level (JOURNAL, eval
`experiments/rebuild/eval/final_all16_auxresid_test/test.json`).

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
