# DESIGN — PECT-JEPA

Thiết kế và đánh giá của đường rebuild. Quyết định mới: sửa file này **trước**,
rồi mới sửa code. Nhật ký thực nghiệm ở [JOURNAL.md](JOURNAL.md); protocol dữ
liệu và gate ở [PROTOCOL.md](PROTOCOL.md); trạng thái/quy tắc làm việc ở
[../PLAN.md](../PLAN.md) và `AGENTS.md`.

---

## 1. Mục tiêu

1. Học biểu diễn PECT từ các cặp scan khác condition, chỉ trên tập train.
2. Downstream chỉ đọc latent; không can thiệp encoder, không dùng nhãn test.
3. Một estimator duy nhất, một protocol, baseline vật lý bắt buộc trong mọi bảng.
4. Không báo cáo số nào nếu encoder đã thấy file test trong lúc train.

Không thuộc phạm vi: mở rộng dữ liệu, thay đổi phần cứng đo, pretrain trên corpus ngoài.

## 2. Hiện trạng: các sự kiện đo được

| # | Sự kiện | Giá trị | Nguồn |
|---|---|---:|---|
| F1 | Checkpoint canonical pretrain trên toàn bộ file, gồm test | 81/81 file | `run.log:11` của run `exp71a` (driver đã xoá, xem JOURNAL) |
| F2 | Số canonical hiện công bố | AUC 0.9219 / AP 0.334 / FPR 0.210 / sizing R² −6.21 | `master_benchmark_summary.json` (không còn trong repo) |
| F3 | Số restart tốt nhất | pooled balanced-pixel AUC 0.6417 | `experiments/rebuild/` JSON cũ |
| F4 | Phương sai log-ptp nền theo nhân tố | sensor 75.0 / waveform 14.8 / specimen 2.4 / liftoff 0.4 % | `proofs/premise_measurements.json` |
| F5 | Defect so với nền | 0.50% ptp; tương quan 0.99999 | `proofs/premise_measurements.json` |
| F6 | Phân rã đáp ứng defect | condition 39.8 / specimen 2.2 / tương tác 57.9 % SS | `anchor_anova.json` (driver đã xoá) |
| F7 | Copy đáp ứng nguồn → đích | relerr 0.814 / 1.304 / 1.689 / 1.149 | `anchor_anova.json` (driver đã xoá) |
| F8 | Defect 3 specimen chồng lấn | IoU 0.0147 / 0.0030 / 0.0454 | `data/ground_truth/*/*_gt_mask.npy` |
| F9 | Tỉ lệ cặp đổi specimen trong factorial 81 | 3078/5184 = 59.4% | audit cũ (driver đã xoá) |

Ba kết luận rút ra, dùng cho toàn bộ thiết kế:

- **K1.** Defect là thay đổi **biên độ** 0.5% cùng pha với nền (F5). Mọi phép chuẩn hoá xoá biên
  độ đều xoá tín hiệu.
- **K2.** Không tồn tại luật copy đáp ứng giữa hai condition (F7: 6/7 trường hợp tệ hơn dự đoán 0).
  Bài toán "dự đoán B từ A" là bài toán không có nghiệm ổn định.
- **K3.** Vị trí defect là thuộc tính của specimen, không phải của condition (F8). Dự đoán dense
  trên cặp đổi specimen là không xác định.

> Ghi chú truy vết: sau cắt tỉa 2026-12-17 toàn bộ driver trong
> `experiments/drivers/` đã bị xoá (quyết định của người dùng; bản đầy đủ nằm ở
> commit `388ee83`). Các số trên không còn tái lập được từ code hiện tại — JSON
> đầu ra còn trong `experiments/rebuild/` và `proofs/` là bằng chứng duy nhất.

## 3. Quyết định thiết kế còn sống

| # | Quyết định | Lý do |
|---|---|---|
| D1 | Bỏ `c_B` khỏi predictor | conditioning predictor làm nghiệm của encoder không duy nhất; token phổ không mang gain |
| D2 | Bất biến nằm ở token, không học ở predictor | `encode_separation_requires_tokenizer` |
| D3 | Không đưa metadata vào encoder | condition đã đo được từ nền của chính scan; metadata là thừa và tạo shortcut |
| D4 | Tokenizer một nhánh, **không trừ nền**, giữ biên độ tương đối | xem mục 4.1; tokenizer residual-only đã bị loại (JOURNAL 2026-12-16) |
| D5 | Dense feature = `[h_center, h_center − mean(ring)]` | `cd_r3` thắng mọi biến thể trong readout sweep |
| D6 | Train 16 file pool, test 65 file chia theo số trục lệch k | xem PROTOCOL.md mục 1 |
| D7 | ~~Một estimator duy nhất~~ → **đã xoá 2026-12-17**: `src/evaluation/` bị xoá vì các đánh giá cũ bị thiên kiến; estimator mới phải viết lại khi có protocol mới | ba đường eval cũ đã xoá |
| D8 | Baseline `filtered_ptp` bắt buộc trong mọi bảng — **code `baselines.py` đã xoá cùng evaluation/; định nghĩa giữ làm spec** | chuẩn vật lý của PECT |
| D9 | Task là localization, không phải anomaly detection | 3 mask GT đều khác rỗng ⇒ không có scan bình thường |
| D10 | Lean hậu kiểm, phạm vi hẹp — **đã xây dựng lại 2026-12-17** (17 module, 227 định lý) | xem `proofs/README.md` |
| D11 | Xoá code chết theo gate, không giữ "để tham khảo" | git là cơ chế rollback |
| D12 | ~~Không dùng pair C/M ở pretrain~~ → **sửa 2026-12-17**: train cả 3 họ S/C/M | F8 vẫn đúng cho *dense eval*: mọi đánh giá dense giới hạn họ S; pretrain dùng full 224 cặp |
| D13 | ~~`λ_s` sweep~~ → **đã đóng**: `L_suff`, CARE, SIGReg, Barlow-Twins và toàn bộ khái niệm arm bị xoá 2026-12-17 | A3/A4 không thắng control; objective hiện chỉ còn pred + VICReg |

## 4. Kiến trúc hiện hành

### 4.1 Token

Với mỗi probe `p` trong patch 5×5:

```
b       = median(25 waveform)                 # nền của chính patch, chỉ để đo dấu và thang
tok_p   = [ s * x_p / ptp(b) ,  log(ptp(x_p) / ptp(b)) ]
```

`s` là dấu chung của patch: dấu của đỉnh trội trong waveform nền `b`.

- 128 mẫu waveform gốc đã chuẩn hoá thang + 1 kênh biên độ = **129 kênh**. Tokenizer
  **không trừ nền**: trừ nền median rồi đưa phần dư vào model biến toàn bộ dữ liệu về một hệ quy chiếu nhiễu duy nhất và vứt bỏ hình thái nền — tức chữ ký regime của sensor/waveform/liftoff — nên model học manifold của phần dư
  chứ không học dữ liệu PECT. Nền trong patch chỉ còn vai trò đo dấu và thang.
- **Căn dấu theo nền trong patch:** TMR ngược cực tính so với Hall. Dấu chọn theo
  đỉnh trội của waveform nền median của chính patch xử lý việc này ngay trong
  tokenizer, không cần thông tin ngoài patch.
- Mẫu số `ptp(b)` dùng chung cho cả patch — điều kiện để biên độ tương đối của
  defect so với nền còn nguyên; chia theo thống kê của từng probe (z-score) xoá đúng
  chiều tín hiệu.
- Không đưa `t_peak`, `std`, `mean`, `energy` vào input: đều suy được từ 128 mẫu bằng một lớp conv.

### 4.2 Encoder

```
Linear(129 → 64) + pos(25) → 4 × transformer block (D=64, 4 head) → h ∈ R^{25×64}
```

Không AdaLN, không embedding condition, không nhánh phổ.

### 4.3 Predictor và target

- Predictor: self-attn giữa query target + cross-attn tới latent context của A;
  **không** condition token, không metadata (D1/D3). `src/models/predictor.py`.
- Target: bản EMA của context encoder khi `use_ema_target` (mặc định), hoặc
  stop-grad chính context encoder khi `--no-ema`. Hai cờ chẩn đoán:
  `--no-ema`, `--no-vicreg`.

### 4.4 Dense feature

```
z(pixel) = [ h_center , h_center − mean(h_ring) ]   ∈ R^{128}
```

Ring = 24 probe còn lại (`extract_features` trong `cross_condition_jepa.py`).

### 4.5 Hợp đồng tensor

| Đối tượng | Shape | dtype |
|---|---|---|
| patch vào | `[B, 5, 5, 128]` | float32 |
| nền cục bộ | `[B, 1, 128]` | float32 |
| token | `[B, 25, 129]` | float32 |
| `h` | `[B, 25, 64]` | float32 |
| `z` | `[B, 25, 128]` | float32 |
| target EMA | như `h` | float32 |

## 5. Mục tiêu huấn luyện hiện hành

```
L = pred_loss + vicreg_loss
```

- `pred_loss`: masked latent prediction — wedge context của A, wedge bù của B,
  dự đoán latent của B tại wedge bị che. Loss là L1 thô trên latent
  (`pred_loss_type="l1"`, default từ 2026-12-17); arm chẩn đoán
  `normalized_probe_l1` (z-score từng probe, bất biến scale) còn giữ qua
  `--pred-loss-type normalized_l1`. Cả hai nhánh trong
  `src/models/cross_condition_jepa.py`.
- `vicreg_loss`: hai nhánh, mỗi nhánh = variance + covariance, trung bình
  (`compute_patch_probe_vicreg` + `compute_vicreg_loss` trong
  `src/models/cross_condition_jepa.py`):
  - **Trong-patch**: variance/covariance giữa 16 context probe của cùng patch —
    chống collapse trong-patch (đo smoke 2026-12-17: không VICReg thì std giữa
    probe ~0.001; bản pooled cũ chỉ đạt ~0.02). `var_gamma=0.5`.
  - **Giữa-patch**: VICReg trên patch-mean latent, center theo scan
    (`scan_centered_vicreg`) — đa dạng giữa các scan trong batch mà không
    thưởng cho khác biệt condition.
  Bật mặc định, tắt bằng `--no-vicreg`. Kết quả fold0 12 epoch (JOURNAL
  2026-12-17): var_loss 0.47→0.019, within-patch std ~0.55, pred_loss ổn định
  ~0.46; run `--no-vicreg` cùng fold: pred_loss trôi 0.44→0.64, within-patch
  std ~0.009 — VICReg bản mới là điều kiện cần cho biểu diễn không collapse.

Đây là toàn bộ objective còn lại sau cắt tỉa. Các biến thể đã thử và **loại**
(SIGReg, `L_suff`, CARE-PECT, Barlow-Twins xuyên condition, control const/shuf,
pixel reconstruction, MMD/cosine phân phối) ghi ở JOURNAL.md — không tái lập
nếu không có bằng chứng mới lật lại kết luận.

**Cách đọc kết quả (giữ nguyên):** một downstream head không đo được chất lượng
latent; đánh giá tách ba lớp — (1) động lực huấn luyện, (2) chẩn đoán latent,
(3) đầu đọc downstream — theo mục 6.

## 6. Chấm điểm

### 6.1 Lớp 1 — Động lực huấn luyện (báo cáo trước mọi downstream)

| Phép kiểm tra | Đo bằng | Trả lời | Quyết định khi fail |
|---|---|---|---|
| (a) Đường loss trên train | từng thành phần (pred/var/cov) theo epoch | optimizer có tối ưu được objective đã khai báo không | thành phần chính tăng sau warmup ⇒ xung đột giữa các hạng tử, sửa trọng số/cấu trúc loss |
| (b) Ổn định số học | tail std/mean của 25% epoch cuối; đếm bước `grad = inf/NaN` | quá trình tối ưu có đáng tin không | dao động lớn hoặc inf-grad ⇒ run không được dùng làm bằng chứng |
| (c) `pred_loss` held-out | cặp S dựng từ file val × file train cùng specimen, tập mẫu cố định | alignment có khái quát sang file/condition mới không | train giảm mà held-out tăng ⇒ overfit file hoặc target trôi; sửa objective/target trước mọi downstream |

`trainer.py` ghi `history` gồm `pred_loss/var_loss/cov_loss/vicreg_loss/lr/
grad_norm/ema_drift` và `heldout_pred_loss` (khi truyền `eval_fn`).

### 6.2 Lớp 2 — Chẩn đoán latent

| Phép đo | Định nghĩa | Đo được gì |
|---|---|---|
| Physical decodability | Ridge tuyến tính `z →` các lượng vật lý (`log(ptp/ptp(b))`, năng lượng phần dư, biên độ đỉnh); fit trên train, đo R² trên val | latent còn giữ kênh tín hiệu defect khi chuyển condition; so với RND (encoder ngẫu nhiên) |
| Condition decodability | Logistic probe đoán sensor/waveform/liftoff từ `z` | mặt trái: latent còn mã hoá condition — phải đọc cùng chiều với physical decodability |
| Phân rã nhân tố | ANOVA phương sai của `z` theo 4 nhân tố file | chẩn đoán tập thể, đối chiếu F4/F6 ở mức waveform |
| Cross-condition retrieval | cosine k-NN tại cùng toạ độ `(r,c)` giữa hai file khác condition cùng specimen; báo percentile rank | bất biến cục bộ + tách vị trí; chỉ dùng so sánh tương đối với RND cùng tokenizer |
| Effective rank | phổ latent | sụp rank ⇒ biểu diễn co cụm |

Ngưỡng số tuyệt đối cho retrieval/physical decodability **bị đình chỉ** cho tới
khi hiệu chuẩn: cổng dùng so sánh tương đối với RND cùng tokenizer.

### 6.3 Lớp 3 — Đầu đọc downstream

| Đầu đọc | Định nghĩa | Đo được gì |
|---|---|---|
| D1 Mahalanobis | khoảng cách tới phân phối `z` của pixel sound train | scorer bất thường không nhãn |
| D2 kNN | khoảng cách trung bình tới k pixel sound gần nhất | scorer phi tham số |
| D3 Linear probe | logistic regression cân bằng lớp trên pixel train | **chặn trên thông tin defect trong latent** |
| D4 MLP nhỏ (tuỳ chọn) | 1 hidden layer, ngân sách tham số cố định | thông tin phi tuyến; chỉ chạy khi D3 có tín hiệu |

Mỗi đầu đọc chấm trên cả `center_only` và `center_diff` (D5). Ngưỡng = phân vị
`1 − FPR_mục_tiêu` của score trên pixel sound train (mặc định FPR 5%); không
Otsu.

| Metric | Vai trò |
|---|---|
| AP (prevalence thật) | chính |
| AP / prevalence | chuẩn hoá theo chance |
| POD @ FPR ∈ {1, 5, 10}% | bắt buộc |
| IoU / Dice tại ngưỡng trên | hình dạng |
| AUC | phụ, chỉ để so với tài liệu cũ |

### 6.4 Baseline và control bắt buộc

| # | Baseline/control | Mục đích |
|---|---|---|
| B1 | `filtered_ptp` + per-scan norm | chuẩn vật lý của PECT |
| B2 | `filtered_ptp − median-filter background` | kiểm tra "trừ nền" đã đủ chưa |
| B3 | coordinate prior (chỉ toạ độ + specimen id) | phát hiện nhớ layout |
| RND | encoder ngẫu nhiên chưa train + D1/D3 | nếu trained ≈ random thì training không học được gì; bắt buộc |
| Label permutation | xoay/lật mask hoặc mask specimen khác | model có thật sự định vị không |
| Chance | prevalence | AP có ý nghĩa không |

(C-const/C-shuf thuộc objective cũ, đã xoá cùng arm — xem JOURNAL.)

### 6.5 Cổng quyết định và quy tắc diễn giải

Một run chỉ được tin khi qua (a)–(c) ở lớp 1 và không sụp ở các phép đo có cổng
ở lớp 2. Ngưỡng tuyệt đối bị đình chỉ; cổng so sánh tương đối với RND cùng
tokenizer, ngưỡng tuyệt đối chỉ đặt sau khi có phân phối tham chiếu từ pha
cách ly tokenizer.

- D3 ≈ chance ⇒ latent không chứa tín hiệu defect, dù mọi loss đều đẹp. Dừng ở đây.
- D3 cao nhưng D1/D2 thấp ⇒ latent tốt, scorer lệch ⇒ đổi scorer; **không** kết luận JEPA hỏng.
- Trained ≈ RND ⇒ objective hoặc ngân sách huấn luyện hỏng; sửa training trước khi chấm lại.
- `pred_loss` held-out tăng ⇒ sửa objective/target trước mọi downstream.
- Ngân sách train phải đủ dài để loss đuôi phẳng **và** held-out pred_loss giảm.
  Tuyên bố "tốt hơn" phải qua đủ ba lớp và các control ở 6.4.

## Phụ lục A — Khái niệm đã xét và loại

### A.1 MMD / cosine trên phân phối latent (đã loại)

Bị thoả mãn tầm thường bởi latent hằng, phải kèm variance term, thêm siêu tham số
không có cách chọn, chưa có bằng chứng giúp ích. Nếu quay lại: ablation với exit
criteria rõ.

### A.2 Otsu (đã loại)

Histogram score bị chi phối bởi nền (99.5%), không lưỡng đỉnh; Otsu tính trên scan
calibration có chứa defect nên lớp foreground bị nhiễm (FPR 21% đo được). Thay bằng
phân vị FPR trên pixel sound train.

### A.3 Trimmed loss (đã loại)

Copy trong predictor không làm hỏng encoder (bộ chấm dùng `z` của encoder); vấn đề
thật là encoder không có động lực giữ biên độ — đã được trả lời bằng thực nghiệm
(`L_suff` không thắng, xem JOURNAL).

### A.4 Pixel reconstruction (để khi cần)

Chỉ chạy khi có bằng chứng latent đã giữ biên độ mà bộ chấm vẫn hỏng. Chưa đủ
điều kiện.

### A.5 EMA

`θ_t ← m·θ_t + (1−m)·θ_s`, momentum 0.996→0.999 theo epoch. Ổn định target,
không phải cơ chế chống sụp đổ. Cờ `use_ema_target`.

### A.6 SIGReg (đã loại khỏi code)

Regularizer ép embedding về Gaussian đẳng hướng (LeJEPA). Điều kiện bảo chứng
identifiability không đạt trên PECT (tương tác 57.9%, F6); thực nghiệm cho thấy
không thắng baseline. Giữ mô tả ở đây để tra cứu.
