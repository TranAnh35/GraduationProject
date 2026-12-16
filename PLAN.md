# KẾ HOẠCH — PECT-JEPA

Phiên bản 2 · 2026-12-16 · nhánh `rebuild/core` @ `ef98d0d`
Phạm vi: đường chạy restart (`src/train.py`). Đường canonical (`src/run_pipeline.py`) đã bị
xoá ngay ở G0 cùng toàn bộ `src/pipeline/` trừ `protocols.py`, `model_types.py` và
`pretraining/` (chờ thay ở G1); `src/configs/pipeline.json` còn lại duy nhất làm hợp đồng số
cho test (`grid_stride`, trạng thái đóng băng), không còn đường chạy nào đọc nó.

Tài liệu này là nguồn sự thật cho thiết kế và thứ tự công việc. Thay đổi quyết định: sửa tài liệu
trước, rồi sửa code. Không tạo package song song; rollback bằng git.

---

## 1. Mục tiêu

1. Học biểu diễn PECT từ các cặp scan khác condition, chỉ trên tập train.
2. Downstream chỉ đọc latent; không can thiệp encoder, không dùng nhãn test.
3. Một estimator duy nhất, một protocol, baseline vật lý bắt buộc trong mọi bảng.
4. Không báo cáo số nào nếu encoder đã thấy file test trong lúc train.

Không thuộc phạm vi: mở rộng dữ liệu, thay đổi phần cứng đo, pretrain trên corpus ngoài.

---

## 2. Hiện trạng: các sự kiện đo được

| # | Sự kiện | Giá trị | Nguồn |
|---|---|---:|---|
| F1 | Checkpoint canonical pretrain trên toàn bộ file, gồm test | 81/81 file | `run.log:11` của run `exp71a` |
| F2 | Số canonical hiện công bố | AUC 0.9219 / AP 0.334 / FPR 0.210 / sizing R² −6.21 | `master_benchmark_summary.json:78-96` |
| F3 | Số restart tốt nhất | pooled balanced-pixel AUC 0.6417 | `rect_lam1_eval.json:12` |
| F4 | Phương sai log-ptp nền theo nhân tố | sensor 75.0 / waveform 14.8 / specimen 2.4 / liftoff 0.4 % | `premise_measurements.json:4-7` |
| F5 | Defect so với nền | 0.50% ptp; tương quan 0.99999 | `premise_measurements.json:31,34` |
| F6 | Phân rã đáp ứng defect | condition 39.8 / specimen 2.2 / tương tác 57.9 % SS | `anchor_anova.json:2-6` |
| F7 | Copy đáp ứng nguồn → đích | relerr 0.814 / 1.304 / 1.689 / 1.149 | `anchor_anova.json:12-21` |
| F8 | Defect 3 specimen chồng lấn | IoU 0.0147 / 0.0030 / 0.0454 | `data/ground_truth/*/*_gt_mask.npy` |
| F9 | Tỉ lệ cặp đổi specimen trong factorial 81 | 3078/5184 = 59.4% | `allowed_pair_audit.json:6-21` |
| F10 | Số đường eval không tương thích | 3 | `src/pipeline/evaluation.py`, `src/evaluate.py`, `experiments/drivers/run_restart_eval.py` |

Ba kết luận rút ra từ bảng trên, dùng cho toàn bộ thiết kế:

- **K1.** Defect là thay đổi **biên độ** 0.5% cùng pha với nền (F5). Mọi phép chuẩn hoá xoá biên
  độ đều xoá tín hiệu.
- **K2.** Không tồn tại luật copy đáp ứng giữa hai condition (F7: 6/7 trường hợp tệ hơn dự đoán 0).
  Bài toán "dự đoán B từ A" là bài toán không có nghiệm ổn định.
- **K3.** Vị trí defect là thuộc tính của specimen, không phải của condition (F8). Dự đoán dense
  trên cặp đổi specimen là không xác định.

---

## 3. Quyết định thiết kế

| # | Quyết định | Lý do |
|---|---|---|
| D1 | Bỏ `c_B` khỏi predictor | conditioning predictor làm nghiệm của encoder không duy nhất (`Foundation.lean:1291-1308`); token phổ không mang gain (`PREMISES.md:16`) |
| D2 | Bất biến nằm ở token, không học ở predictor | `Pipeline.encode_separation_requires_tokenizer` (`Foundation.lean:933-936`) |
| D3 | Không đưa metadata vào encoder | condition đã đo được từ nền của chính scan; metadata là thừa và tạo shortcut |
| D4 | Tokenizer một nhánh, giữ biên độ tương đối | nhánh đơn giản nhất đang thắng (0.624/0.642 vs 0.548, `evalAB_bgres_eval.json:12`, `rect_lam1_eval.json:12`, `final_eval.json:12`) |
| D5 | Dense feature = `[h_center, h_center − mean(ring)]` | `cd_r3` 0.601 > `center_only` 0.593 > `full128` 0.530 > `context_only` 0.498 (`readout_sweep.json`) |
| D6 | Train 16 file, test 65 file chia theo số trục lệch k | 81 file = 3×3×3×3; miền train là 2×2×2×2 (`src/data/split.py:27-33`) |
| D7 | Một estimator duy nhất | F10 |
| D8 | Baseline `filtered_ptp` bắt buộc trong mọi bảng | hiện chỉ được vẽ (`src/evaluate.py:1214-1215`), chưa từng được chấm |
| D9 | Task là localization, không phải anomaly detection | 3 mask GT đều khác rỗng ⇒ không có scan bình thường |
| D10 | Lean hậu kiểm, phạm vi hẹp | 249 theorem, 2 cái trụ trên P1/P3 đã bị bác/chưa đo (`Objective.lean:97,350`) |
| D11 | Xoá code chết theo gate, không giữ "để tham khảo" | git là cơ chế rollback |
| D12 | Không dùng pair C/M ở G1 | F8: dense không xác định; global alignment chưa có bằng chứng tác dụng |
| D13 | `λ_s` của `L_suff` **sweep** {0.03, 0.1, 0.3}, chọn trên val | ảnh hưởng của `L_suff` chưa đo; một giá trị cố định là đoán |
| D14 | `experiments/` là kho **read-only**: không xoá/sửa file cũ, không tái lập số cũ; output mới vào `experiments/rebuild/` | số cũ không dùng làm baseline; giữ để tra cứu |
| D15 | Pixel reconstruction chỉ chạy khi `L_suff → 0` mà AP vẫn ở chance | tránh thêm decoder khi chưa biết lỗi nằm ở đâu |

---

## 4. Kiến trúc

### 4.1 Token

Với mỗi probe `p` trong patch 5×5:

```
b       = median(25 waveform)                 # nền của chính patch, chỉ để đo dấu và thang
tok_p   = [ s * x_p / ptp(b) ,  log(ptp(x_p) / ptp(b)) ]
```

`s` là dấu chung của patch: dấu của đỉnh trội trong waveform nền `b`.

- 128 mẫu waveform gốc đã chuẩn hoá thang + 1 kênh biên độ = **129 kênh**. Tokenizer
  **không trừ nền** (quyết định 2026-12-16): trừ nền median rồi đưa phần dư vào model
  biến toàn bộ dữ liệu về một hệ quy chiếu nhiễu duy nhất và vứt bỏ hình thái nền —
  tức chữ ký regime của sensor/waveform/liftoff — nên model học manifold của phần dư
  chứ không học dữ liệu PECT. Nền trong patch chỉ còn vai trò đo dấu và thang.
- **Căn dấu theo nền trong patch:** TMR ngược cực tính so với Hall (cosine nền
  −0.911 và −0.999 ở audit waveform, không phải lật trục thời gian). Dấu chọn theo
  đỉnh trội của waveform nền median của chính patch xử lý việc này ngay trong
  tokenizer, không cần thông tin ngoài patch. Căn dấu cũ theo đỉnh phần dư của
  probe tâm bị loại: nó làm hỏng thông tin defect tuyến tính ở cả hai fold đã đo
  (trần D3 của encoder ngẫu nhiên: fold 0 là 0.063 so với 0.259 không căn dấu kiểu
  cũ; fold 3 là 0.0095 so với 0.0229) vì dấu lật theo defect.
- Mẫu số `ptp(b)` dùng chung cho cả patch. Đây là điều kiện để biên độ tương đối của
  defect so với nền còn nguyên; chia theo thống kê của từng probe (z-score) xoá đúng
  chiều tín hiệu (`zscore_amplitude_lost`, `BlockContracts.lean:118`).
- Không đưa `t_peak`, `std`, `mean`, `energy` vào input: đều suy được từ 128 mẫu bằng một lớp conv.
  Thêm kênh phải chứng minh bằng ablation, không bằng trực giác.

### 4.2 Encoder

```
Linear(129 → 64) + pos(25) → 4 × transformer block (D=64, 4 head) → h ∈ R^{25×64}
```

Không AdaLN, không embedding condition, không nhánh phổ.

### 4.3 Dense feature

```
z(pixel) = [ h_center , h_center − mean(h_ring) ]   ∈ R^{128}
```

Ring = 24 probe còn lại. Đây là hiệu cục bộ, không phải trung bình toàn cục: `mean(h_context)`
pha loãng 24:1 và là biến thể tệ nhất trong sweep (D5).

### 4.4 Hợp đồng tensor

| Đối tượng | Shape | dtype |
|---|---|---|
| patch vào | `[B, 5, 5, 128]` | float32 |
| nền cục bộ | `[B, 1, 128]` | float32 |
| token | `[B, 25, 129]` | float32 |
| `h` | `[B, 25, 64]` | float32 |
| `z` | `[B, 25, 128]` | float32 |
| target EMA | như `h` | float32 |

---

## 5. Mục tiêu huấn luyện

### 5.1 `L_align` — masked latent prediction

Giữ nguyên cơ chế hiện có: wedge context của A, wedge bù của B, dự đoán latent của B tại wedge bị
che. Target là bản EMA của encoder (cờ cấu hình, xem 5.3). Loss là probe-wise normalized L1
(`normalized_probe_l1` trong `src/models/cross_condition_jepa.py`).

### 5.2 `L_suff` — ràng buộc đủ thông tin biên độ

```
L_suff = || W · h_center − log(ptp(x_center) / ptp(b)) ||²
```

`W` là một lớp tuyến tính 64→1, huấn luyện cùng encoder, không dùng nhãn.

**Áp dụng khi triển khai (G1):** ràng buộc tính trên mọi token context (`W·h_p` hồi quy
`log(ptp(x_p)/ptp(b))` của chính token đó), không chỉ `h_center`, vì wedge context không
phải lúc nào cũng chứa probe tâm. Giả thuyết không đổi — latent phải giữ thông tin biên độ
của token nó biểu diễn — và `h_center` ở downstream vẫn là một token như vậy.

**Vấn đề nó giải quyết.** VICReg hiện tại là hinge trên std của latent đã center theo scan
(`cross_condition_jepa.py:125-136`). Defect đóng góp 0.5% phương sai nền (F5), nên một latent chỉ
giữ nền vẫn đạt `std ≈ 1` với biên an toàn lớn. Không có số hạng nào trong loss hiện tại thưởng cho
việc giữ defect. `L_suff` là chặn dưới của thông tin biên độ còn trong latent.

**Cách đọc kết quả.** Nếu `L_suff → 0` mà AP vẫn ở mức chance thì latent **đủ** nhưng **không dùng
được** ⇒ lỗi ở bộ chấm, không phải ở encoder.

### 5.3 Các arm ở G2

Mỗi arm chạy cùng ngân sách epoch, cùng seed, cùng split.

| Arm | Regularizer | Trả lời câu hỏi |
|---|---|---|
| A0 | không có, chỉ stop-grad | có sụp đổ biểu diễn không, khi không có gì chống |
| A1 | VICReg hiện tại | baseline đang có |
| A2 | SIGReg (LeJEPA, arXiv:2511.08544) | có thay được EMA + VICReg không |
| A3 | VICReg + `L_suff` (hồi quy) | giả thuyết mất tín hiệu biên độ |
| A4 | VICReg + CARE-PECT (phân loại) | bản phân loại của cùng giả thuyết |

**A4 — CARE-PECT.** CARE (arXiv:2612.16728) giữ feature yếu bằng một classifier phụ dự đoán độ
khó của token. Bản gốc dùng nhãn "alignment error cao/thấp"; nhãn đó không dùng được ở đây vì
defect **dễ** dự đoán (copy từ context, F5), nên nó không rơi vào nhóm khó. Thay bằng nhãn biên độ:
`d_p = 1[ log(ptp(x_p)/ptp(b)) > median(patch) ]`, head `h_p → d_p` với BCE. Cùng mục tiêu, nhãn
phù hợp dữ liệu hơn.

**Anti-collapse xuyên condition (thêm 2026-12-16, theo chẩn đoán sụp đổ biểu diễn).**
A0 sụp về effective rank 1.01 (PC1 = 99.55% phương sai, η² theo file 0.86) trong khi
VICReg (A1) giữ rank 42 nhưng phá held-out alignment — anti-collapse vô điều kiện
trong scan đánh đổi sai chiều. Thay vào đó, redundancy-reduction được đặt ngay trên
cặp latent cùng toạ độ `(z_A, z_B)` (context của A và target-encoder của B tại cùng
16 probe): chuẩn hoá từng chiều theo batch, ma trận tương quan chéo `C`, loss
`Σ_i (1−C_ii)² + λ·Σ_{i≠j} C_ij²` (Barlow Twins). Hai arm sàng lọc trên nền A0:
C0 chỉ hạng ngoài đường chéo (thuần anti-collapse, alignment vẫn do pred_loss lo),
C1 full cả hai hạng. Cổng qua: held-out pred giảm như A0, effective rank không sụp
dưới RND cùng tokenizer, η² của PC1 theo file giảm rõ rệt so với 0.86.

### 5.4 Control của G2

Control không phải arm. Chúng kiểm tra **alignment term có mang thông tin hay không**, chạy trên
arm tốt nhất:

| Control | Cách làm | Kết luận nếu arm thật không thắng |
|---|---|---|
| C-const | thay target bằng mean của batch | alignment không mang thông tin; JEPA không phù hợp bài toán |
| C-shuf | hoán vị B trong batch | predictor chỉ học marginal; bỏ predictor, giữ encoder |

Đây là hai control bắt buộc theo QuadGlyph-JEPA (arXiv:2612.16795), nơi aligned JEPA không thắng
được target hằng trên dữ liệu SNR thấp.

---

## 6. Chấm điểm

Nguyên tắc (sửa đổi 2026-12-16 theo phản biện của người dùng): **một downstream head
không đo được chất lượng latent.** Đánh giá JEPA tách ba câu hỏi độc lập, theo thứ tự:
(1) quá trình học có đúng objective không; (2) latent chứa thông tin gì; (3) đầu đọc
downstream nào khai thác được thông tin đó. Kết luận về JEPA chỉ rút ra khi cả ba lớp
đã được đo; thắng/thua của một scorer (vd Mahalanobis) một mình không kết luận gì về
biểu diễn. Yup-downstream của các era trước không được giữ mặc định: task nào giữ lại
phải nêu rõ nó đo được gì và không đo được gì.

### 6.1 Lớp 1 — Động lực huấn luyện (bắt buộc báo cáo trước mọi downstream)

Ba phép kiểm tra huấn luyện độc lập nhau, trả lời ba câu hỏi khác nhau — không gộp
chung dưới chữ "ổn định":

| Phép kiểm tra | Đo bằng | Trả lời | Quyết định khi fail |
|---|---|---|---|
| (a) Đường loss trên train | từng thành phần (pred/var/cov/sigreg/suff/care) theo epoch | optimizer có tối ưu được objective đã khai báo không | thành phần chính tăng sau warmup ⇒ xung đột giữa các hạng tử của objective (vd A1: pred tăng vì VICReg kéo ngược), sửa trọng số/cấu trúc loss, không phải tăng epoch |
| (b) Ổn định số học | tail std/mean của 25% epoch cuối; đếm bước `grad = inf/NaN` | quá trình tối ưu có đáng tin không, hay checkpoint cuối là kết quả của nhiễu | dao động lớn hoặc inf-grad ⇒ run không được dùng làm bằng chứng; sửa AMP/clip/LR rồi chạy lại |
| (c) `pred_loss` held-out | cặp S dựng từ file val × file train cùng specimen (file chưa thấy, condition đã thấy), tập mẫu cố định | alignment có khái quát sang file/condition mới không, hay chỉ học thuộc file train | train giảm mà held-out tăng ⇒ overfit file hoặc target trôi theo encoder; held-out tăng ngay cả khi train tăng (A1) ⇒ objective phá alignment |

Effective rank của latent và độ lệch EMA (`||θ_target − θ_ctx||`) là chỉ tiêu phụ
đọc kèm: rank sụp ⇒ biểu diễn co cụm; EMA lệch xa ⇒ target không còn là bản chậm
của encoder. Cả hai không tự kết luận tốt/xấu mà không đối chiếu với (a)–(c).

Bằng chứng đã đo ở G1 (12 epoch, fold 0, từ checkpoint history): A1 có `pred_loss`
tăng 0.26 → 0.65 và `cov_loss` tăng 0.017 → 0.25 trong khi đuôi rất phẳng
(tail_std ≈ 0.001–0.003) — tức huấn luyện ổn định hội tụ về một nghiệm xấu cho
alignment, không phải dao động. A0 đạt `pred_loss` 0.006 nhưng target là chính encoder
đã detach nên chỉ số này tự thoả mãn, không đọc được như bằng chứng bất biến. Mọi
verdict downstream rút ra trước khi đọc bảng này đều bị hoãn.

### 6.2 Lớp 2 — Chẩn đoán latent (độc lập downstream defect)

| Phép đo | Định nghĩa | Đo được gì | Đóng góp quyết định |
|---|---|---|---|
| Physical decodability (pin đo lường vật lý, gồm amplitude) | Ridge tuyến tính `z →` từng lượng vật lý tính từ waveform: `log(ptp(x)/ptp(b))`, năng lượng phần dư `||x−b||`, biên độ đỉnh tại tâm; fit trên pixel train, đo R² trên val | latent còn giữ được các lượng vật lý liên quan defect tới mức nào khi chuyển condition. Chọn các lượng này vì vật lý bài toán: defect là thay đổi biên độ 0.5% cùng pha với nền (F5/K1) — `log ptp` là kênh tải tín hiệu defect rõ nhất, nên nó là phép đo nhạy nhất trong pin, không phải phép đo duy nhất | R² sụp so với RND (encoder ngẫu nhiên giữ gần như nguyên thông tin đầu vào) ⇒ objective đã chủ động vứt kênh tín hiệu; R² giữ cao ⇒ thông tin còn trong latent và chỉ còn là câu hỏi đầu đọc có lấy được ra không. Pin đo nhiều lượng để không kết luận từ một kênh duy nhất |
| Condition decodability | Logistic probe đoán sensor/waveform/liftoff từ `z` của pixel sound | mặt trái của phép đo trên: latent còn mã hoá condition tới mức nào | accuracy cao ⇒ latent không bất biến, kể cả khi downstream tình cờ tốt trên cùng condition; phải đọc cùng chiều với physical decodability (giữ tín hiệu, bỏ condition) |
| Phân rã nhân tố | ANOVA phương sai của `z` (pixel sound) theo 4 nhân tố file | phần trăm SS của condition/specimen; đối chiếu F4/F6 ở mức waveform | chẩn đoán tập thể, bổ sung cho hai probe đơn lẻ ở trên |
| Cross-condition retrieval | Lấy vector tại toạ độ `(r,c)` của file A (condition 1) làm truy vấn, tìm k-nearest trong tập vector của file B (cùng specimen, condition 2, cùng lưới toạ độ): top-1/top-5 có trùng `(r,c)` không; báo cáo thêm hạng phần trăm (percentile rank) của toạ độ đúng thay vì chỉ top-k nhị phân | hai điều kiện cùng lúc: (i) cùng một vị trí vật lý phải gần nhau trong latent dù condition khác (bất biến), (ii) các vị trí khác nhau phải tách được (cục bộ/nội dung). `pred_loss` thấp một mình không chứng minh được điều này: predictor có thể đạt loss thấp bằng cách đoán trung bình phân phối A mà không cần latent của A và B tại cùng toạ độ gần nhau | retrieval ở mức chance ⇒ latent bị chi phối bởi chữ ký condition/file thay vì nội dung vật lý dùng chung — dù downstream hay held-out loss đẹp đến đâu cũng không được gọi là đã học bất biến. Caveat: patch kề nhau tương quan cao và bề mặt specimen chung giữa các condition có thể làm retrieval dễ giả tạo; vì vậy chỉ dùng percentile rank + đối chứng RND cùng tokenizer, **chưa đặt ngưỡng top-1 tuyệt đối** cho tới khi có phân phối tham chiếu theo từng biến thể tokenizer và từng cách model học |
| Effective rank | như 6.1 | — | — |

### 6.3 Lớp 3 — Đầu đọc downstream (nhiều đầu đọc độc lập trên cùng latent)

| Đầu đọc | Định nghĩa | Đo được gì |
|---|---|---|
| D1 Mahalanobis | khoảng cách tới phân phối `z` của pixel sound train | scorer bất thường không nhãn; nhạy với giả định Gaussian/covariance |
| D2 kNN | khoảng cách trung bình tới k pixel sound gần nhất trong `z` đã chuẩn hoá | scorer phi tham số, không giả định Gaussian |
| D3 Linear probe | logistic regression cân bằng lớp trên pixel train (sound/defect), không dùng nhãn val/test | **chặn trên thông tin defect trong latent**; nếu D3 ≫ D1 thì lỗi ở scorer, không phải latent |
| D4 MLP nhỏ (tuỳ chọn) | 1 hidden layer, ngân sách tham số cố định | thông tin phi tuyến trong latent; chỉ chạy khi D3 cho thấy latent có tín hiệu |

Mỗi đầu đọc chấm trên cả hai biến thể feature `center_only` và `center_diff` (D5) khi
đủ ngân sách. Ngưỡng đặt theo FPR mục tiêu trên pixel sound của train (mặc định 5%):
phân vị 95 của score trên train-sound; không dùng Otsu (phụ lục A.2).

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
| B2 | `filtered_ptp − median-filter background` | kiểm tra xem "trừ nền" đã đủ chưa (= scorer S2) |
| B3 | coordinate prior (chỉ toạ độ + specimen id) | phát hiện nhớ layout |
| RND | encoder ngẫu nhiên chưa train + D1/D3 | nếu trained ≈ random thì training không học được gì; bắt buộc |
| C-const / C-shuf | mục 5.4 | alignment có mang thông tin không |
| Label permutation | xoay/lật mask hoặc mask specimen khác | model có thật sự định vị không |
| Chance | prevalence | AP có ý nghĩa không |

### 6.5 Cổng quyết định và quy tắc diễn giải

Mỗi cổng tồn tại vì nó phát hiện một dạng hỏng mà các cổng còn lại không thấy.
Một arm chỉ được train dài/chấm downstream khi qua (a)–(c) ở lớp 1 và không sụp
ở các phép đo có cổng ở lớp 2:

| Cổng | Fail nghĩa là gì | Cho phép làm gì khi pass |
|---|---|---|
| 6.1(a) train loss | objective xung đột nội bộ (các hạng tử kéo ngược nhau) | được xét tiếp các cổng khác |
| 6.1(b) ổn định số học | run không đáng tin làm bằng chứng | checkpoint được dùng làm bằng chứng |
| 6.1(c) held-out pred | alignment không khái quát sang file mới | được coi là bằng chứng bất biến tối thiểu |
| 6.2 physical decodability không sụp so với RND | objective vứt kênh tín hiệu vật lý | defect info còn trong latent |
| 6.2 retrieval trên chance rõ rệt (percentile rank) | latent bị chữ ký condition chi phối | bất biến cục bộ có bằng chứng độc lập với pred_loss |

Ngưỡng số tuyệt đối cho retrieval/physical decodability **bị đình chỉ** cho tới khi
được hiệu chuẩn (2026-12-16, theo góp ý của người dùng): đây là lần đầu áp dụng các
phép đo này cho JEPA PECT, chưa có cơ sở chọn ngưỡng, và giá trị đạt được phụ thuộc
cách model học. Thay vào đó cổng dùng **so sánh tương đối với control RND cùng
tokenizer** (trained phải hơn random chưa train trên cùng token, cùng phép đo), và
ngưỡng tuyệt đối chỉ được đặt sau khi có phân phối tham chiếu từ pha cách ly
tokenizer. Đổi ngưỡng phải ghi lý do vào nhật ký trước khi chạy lại. Các suy luận
bắt buộc khác:

- D3 ≈ chance ⇒ latent không chứa tín hiệu defect, dù mọi loss đều đẹp. Dừng ở đây.
- D3 cao nhưng D1/D2 thấp ⇒ latent tốt, scorer lệch ⇒ đổi scorer; **không** kết luận JEPA hỏng.
- Trained ≈ RND ⇒ objective hoặc ngân sách huấn luyện hỏng; sửa training trước khi chấm lại.
- `pred_loss` held-out tăng (như A1 ở 6.1) ⇒ sửa objective/target trước mọi downstream.
- Ngân sách train phải đủ dài để loss đuôi phẳng **và** held-out pred_loss giảm; số epoch
  cụ thể không có ý nghĩa nếu hai điều kiện này chưa đạt. Tuyên bố "tốt hơn" phải qua đủ
  ba lớp và các control ở 6.4 (AGENTS.md mục 7).

---

## 7. Dữ liệu

### 7.1 Split

81 file = 3 specimen × 3 sensor × 3 waveform × 3 liftoff. Miền train là 2×2×2×2 = 16 file
(`Corrosion, Rivet_v1` × `Hall_Air, Hall_Pot` × `Square, Gaussian` × `z1, z3`), trùng
`cross_specimen` base domain (`src/data/split.py:27-33`).

65 file test chia theo **số trục lệch k** so với miền train, `C(4,k)·2^(4-k)`:

| k | Số ô | File/ô | Tổng | Nội dung |
|---:|---:|---:|---:|---|
| 1 | 4 | 8 | 32 | TMR / Chirp / z2 / Rivet_v2, mỗi trục 8 file |
| 2 | 6 | 4 | 24 | cặp trục |
| 3 | 4 | 2 | 8 | gần ngoài miền hoàn toàn |
| 4 | 1 | 1 | 1 | `Rivet_v2 + TMR + Chirp + z2` |

Báo cáo dạng bảng theo k. k=4 chỉ 1 file nên là giai thoại, không phải headline.

### 7.2 Pair

Chỉ dựng trong train. Luật allowed-pair: đổi 1–3 nhân tố, giữ ít nhất 1 nhân tố.

| Họ | Định nghĩa | Số cặp (16 file) | Dùng ở |
|---|---|---:|---|
| S | cùng specimen, đổi 1–3 condition | 112 | G1, dense |
| C | cùng condition, đổi specimen | 16 | G2, ablation |
| M | đổi cả specimen và condition | 96 | G2, ablation |

Tổng 224 cặp. C/M không dùng dense vì F8: defect 3 specimen gần như rời nhau. C/M chỉ có thể dùng
với objective global, và objective đó chưa có bằng chứng tác dụng (D12).

### 7.3 Val

8 fold leave-one-cell-out trên 16 file: mỗi fold giữ 1 ô `(sensor, waveform, liftoff)` = 2 file.
Val có condition tổ hợp chưa thấy, mọi mức trục đều đã thấy. Dùng cho early stop và chọn siêu
tham số. Không dùng test cho bất kỳ lựa chọn nào.

### 7.4 LOSO nội bộ

2 fold trên chính 16 file train: train trên 8 file của specimen này, đo trên 8 file của specimen
kia. Đây là tín hiệu "specimen mới" sớm nhất, không chạm test, và là phép thử shortcut toạ độ.

---

## 8. Kế hoạch gate

Bốn gate, chạy tuần tự. Mỗi gate kết thúc bằng một báo cáo trong `experiments/rebuild/`.

### G0 — Evaluator và baseline (2 ngày)

| Việc | File | Nội dung |
|---|---|---|
| Estimator hợp nhất | `src/evaluation/estimator.py` (mới, ~580 dòng) | chuyển nguyên mục 0–3 của `src/evaluation/metrics.py:1-579` (dense AUC/AP/IoU/POD@FPR/ngưỡng phân vị); xoá mục 4–11 (object AP, FROC, sizing, `metrics.py:580-1478`) |
| Baseline vật lý | `src/evaluation/baselines.py` (mới) | B1 `filtered_ptp`; B2 `ptp − median background`; B3 coordinate prior |
| Nền | `src/data/background.py` (mới) | median 25 probe (cục bộ), median filter toàn scan |
| Split theo k | `src/data/split.py` (thêm hàm) | `split_by_k`, `leave_one_cell_out` |
| Chạy | `experiments/drivers/run_g0_baselines.py` (mới) | → `experiments/rebuild/g0_baselines.json` + `G0.md` |
| Xoá | `src/evaluate.py` (1601), `src/evaluation/{standard_suite,checkpoint_registry,score,raw_signal_features}.py`, `src/evaluation/metrics.py` mục 4–11, toàn bộ canonical `src/pipeline/` trừ `protocols.py`/`model_types.py`/`pretraining/` | `downstream_benchmarks`, `visualizations`, `cscan_extractor` giữ lại tạm vì `pretraining/trainer.py` còn import; xoá cùng lúc trainer bị thay ở G1 |

Exit: bảng AP/POD@FPR theo k cho B1–B3; test đơn vị của estimator khớp sklearn trên dữ liệu giả.
Nếu B2 đã đạt AP cao hơn mọi thứ hiện có, ghi nhận và vẫn đi tiếp G1 (vì cần biết latent có hơn được không).

### G1 — Tokenizer, encoder, 5 arm (1–2 tuần)

| Việc | File | Nội dung |
|---|---|---|
| Token 129 kênh | `src/models/tokenizer.py` (viết lại) | `[(x−b)/ptp(b), log(ptp/ptp(b))]`, một nhánh |
| Bỏ `c_B` | `src/models/predictor.py` | xoá AdaLN + cross-attn condition |
| Loss mới | `src/models/cross_condition_jepa.py` | xoá `c_B`, `obs_forward_head`, `L_inv`; thêm head `L_suff` và CARE-PECT |
| Pair | `src/data/pairs.py` (mới) | luật allowed-pair, gắn nhãn họ S/C/M |
| Trainer | `src/pipeline/trainer.py` (viết lại) | 5 arm, cờ `ema`, `sigreg`, `suff`, `care`; seed cố định |
| Entry | `src/train.py` (viết lại) | một CLI, một split, không `all_files` |
| Chạy | `experiments/drivers/run_g1_arms.py` (mới) | A0–A4 + C-const/C-shuf + LOSO nội bộ → `G1.md` |
| Xoá | `src/pipeline/` trừ `protocols.py` + `trainer.py` mới; `src/downstream/`; `src/models/legacy_inference/` | giữ harness |

Exit: arm thắng phải thắng A1 **và** thắng C-const trên cùng estimator. Nếu không arm nào thắng
C-const ⇒ dừng nhánh JEPA, chuyển sang S2 (nền + residual).

### G2 — Ablation và dọn code (1 tuần)

| Việc | Nội dung |
|---|---|
| Ablation C/M | thêm `L_global` (~40 dòng) vào trainer, chạy có/không; exit: ≥ 0.03 AP, nếu không xoá |
| Dọn code | phần còn lại của bảng mục 9: `src/diagnose_readouts.py`, Lean tầng C |
| Cập nhật | `AGENTS.md`, `audit/lint_import_boundaries.py`, `tests/test_import_boundaries.py` |

Exit: `src/` ≤ 8k dòng; 4 gate nhanh xanh; chỉ còn một đường eval.

### G3 — Kết luận (1 tuần)

| Việc | Nội dung |
|---|---|
| LOSO 3 fold specimen | train 2 specimen, test specimen thứ ba |
| Label permutation | xoay/lật mask, mask specimen khác |
| Bảng k đầy đủ | 32/24/8/1, k=4 là giai thoại |
| Báo cáo cuối | `experiments/rebuild/final.md` |

Exit: kết luận không phụ thuộc một split; mọi bảng có đủ baseline và control.

Tổng: 4–5 tuần. G0 quyết định phần lớn hướng đi và chỉ tốn 2 ngày.

---

## 9. Dọn code

Hai nguyên tắc:

1. **`experiments/` là kho lưu trữ read-only.** Không xoá, không sửa, không tái lập số cũ (D14).
   Output mới ghi vào `experiments/rebuild/`. Lý do: số cũ không dùng làm baseline, nhưng file vẫn
   là bằng chứng lịch sử.
2. Code trong `src/`, `tests/`, `audit/` thì xoá tại gate mà thứ thay thế đã xong. Git là cơ chế
   rollback.

| Nhóm | File | Dòng | Hành động | Gate |
|---|---|---:|---|---|
| Eval cũ | `src/evaluate.py` | 1601 | xoá | G0 |
| Eval cũ | `src/evaluation/{standard_suite,downstream_benchmarks,visualizations,checkpoint_registry,score,cscan_extractor,raw_signal_features}.py` | 4194 | xoá | G0 |
| Eval cũ | `src/evaluation/metrics.py` mục 4–11 (object AP, FROC, sizing, PureEvaluator) | ~900 | xoá; mục 0–3 chuyển sang `estimator.py` | G0 |
| Canonical | `src/pipeline/` trừ `protocols.py` + `trainer.py` mới | ~9.400 | xoá | G1 |
| Downstream cũ | `src/downstream/` (2056), `src/models/legacy_inference/` (726) | 2782 | xoá | G1 |
| Tokenizer | `src/models/tokenizer.py` 5/6 nhánh | ~380 | xoá, giữ 1 nhánh | G1 |
| Predictor | `src/models/predictor.py` AdaLN + cross-attn condition | ~120 | xoá | G1 |
| JEPA | `src/models/cross_condition_jepa.py` `c_B`, `obs_forward_head`, `L_inv` | ~200 | xoá | G1 |
| Test cũ | 11 file chỉ phủ code đã xoá (`test_pipeline`, `test_standard_suite`, `test_new_metrics`, `test_tta_pipeline`, `test_readout_helpers`, `test_diagnostics`, `test_jepa_v2_options`, `test_exp72_arch`, `test_model_contract`, `test_research_invariants`, `test_trainer_nan_guard`) | ~3.900 | xoá cùng file nguồn | G1 |
| Diagnostic | `src/diagnose_readouts.py` | 629 | xoá | G2 |
| Lean | tầng C | ~1.500 | xoá | G2 |

Giữ lại trong `tests/`: `test_import_boundaries`, `test_proof_contracts`, `test_metric_differential`,
`test_context_audit`, `test_split_protocol`, `test_full_pairing_dataset`, `test_train_cli_contract`
(cập nhật theo CLI mới). Đây là 4 gate nhanh + 3 test hợp đồng dữ liệu.

Tổng: `src/` từ 27.5k dòng còn khoảng 6–8k; `tests/` từ 5.3k còn khoảng 1.2k.

---

## 10. Lean

Chính sách 3 tầng, không chặn code:

| Tầng | Nội dung | CI |
|---|---|---|
| A | tổ hợp/đếm, định nghĩa metric, bất biến chuẩn hoá, identifiability tuyến tính | enforce |
| B | kết quả âm về pipeline | giữ làm tài liệu |
| C | theorem về kiến trúc, hoặc trụ trên P1/P3 | xoá |

Thêm premise linter: theorem nhắc `P1..P10` mà `PREMISES.md` đánh dấu refuted/unmeasured thì CI đỏ.

Thước đo: số quyết định bị thay đổi bởi một chứng minh, không phải số theorem.

---

## 11. Rủi ro và điều kiện dừng

| Rủi ro | Xác suất | Dấu hiệu | Hành động |
|---|---|---|---|
| Tín hiệu 0.5% không học được | cao | S2 ≥ S1 ở G0 | dừng nhánh latent, chuyển hẳn sang nền + residual |
| Số canonical 0.92 là do test exposure | đã xác nhận | pretrain 81/81 file (F1) | **không trích dẫn, không tái lập**; coi như không tồn tại (D14) |
| `L_suff` học tầm thường chính `ptp` của nó | trung bình | AP không tăng dù `L_suff → 0` | sweep `λ_s` (D13); nếu sweep phẳng ⇒ bỏ A3, giữ A4 |
| 16 file train quá ít | trung bình | LOSO nội bộ về chance | báo cáo trung thực, không mở rộng test |
| k=4 chỉ 1 file | chắc chắn | — | không dùng làm headline |
| Alignment không mang thông tin | trung bình | C-const ≥ arm thật | bỏ predictor, giữ encoder + `L_suff` |

---

## 12. Câu hỏi đã chốt

| # | Câu hỏi | Chốt |
|---|---|---|
| Q1 | Ảnh hưởng của `L_suff` | chưa biết ⇒ **sweep** `λ_s ∈ {0.03, 0.1, 0.3}` trên val, chọn theo AP; báo cả 3 điểm (D13) |
| Q2 | Có tái lập số cũ / giữ `src/evaluate.py` | **không tái lập**; xoá `src/evaluate.py` ở G0; giữ nguyên `experiments/` (D14) |
| Q3 | Pixel reconstruction | chỉ chạy khi `L_suff → 0` mà AP vẫn ở chance (D15) |

Câu hỏi còn mở duy nhất: `λ_s` sweep cho ra kết quả phẳng (không điểm nào hơn A1) thì bỏ A3 hay
đổi dạng `L_suff` sang phân loại (A4). Quyết định sau khi có bảng G1.

---

## 13. Nhật ký

- 2026-12-16: tách nhánh `rebuild/core` từ `work/consolidated@ef98d0d`; Lean gate xanh (6906 job,
  249 theorem, 0 `sorryAx`).
- 2026-12-16: bản 1 của kế hoạch. Chốt D1–D9.
- 2026-12-16: bản 2. Bỏ metadata khỏi encoder (D3); bỏ pair C/M khỏi G2 (D12); bỏ trimmed loss;
  thêm A4 (CARE-PECT); chuyển ngưỡng từ Otsu sang phân vị FPR; thêm bảng dọn code và điều kiện
  dừng; viết lại toàn bộ theo dạng kế hoạch.
- 2026-12-16: bản 3. Chốt Q1–Q3 (D13–D15): sweep `λ_s`; `experiments/` read-only, không tái lập số
  cũ; reconstruction là điều kiện. Gộp 5 gate thành 4 gate G0–G3, mỗi gate có danh sách file cụ
  thể. Bỏ gate tái lập canonical (không cần nữa vì số cũ không được trích dẫn).
- 2026-12-16: **G0 xong.** `src/evaluation/estimator.py` (dense duy nhất, ngưỡng bắt buộc,
  không Otsu/object/FROC/sizing), `src/evaluation/baselines.py` (B1/B2/B3),
  `src/data/background.py`, `split_by_k`/`leave_one_cell_out` trong `src/data/split.py`
  (16/32/24/8/1). Xoá canonical: `src/run_pipeline.py`, `src/evaluate.py`, 17 file
  `src/pipeline/` + `deployment/`, các file eval cũ; giữ tạm
  `downstream_benchmarks`/`visualizations`/`cscan_extractor` cho tới G1. Kết quả baseline ở
  `experiments/rebuild/G0.md`: B1 AP/chance 1.52–1.89 theo k, B2 1.28–2.20; B3 (prior toạ độ)
  đạt AP 0.85–0.88 trên specimen đã thấy nhưng 0.087 (AUC 0.835, prior gộp) trên Rivet_v2 —
  latent phải thắng cả B2 lẫn không rớt về B3 mới có ý nghĩa. Không specimen nào cho thấy
  đảo cực nghiêm trọng (AUC định hướng ≤ 0.63, `G0.md:22-33`). 5 test nhanh xanh.
- 2026-12-16: **G1 triển khai xong, verdict tạm ở fold 0.** Token 129 kênh một nhánh +
  căn dấu theo patch (`src/models/tokenizer.py`), bỏ `c_B`/AdaLN/obs/L_inv khỏi predictor
  và model, `L_suff` + CARE-PECT + control const/shuf trong
  `src/models/cross_condition_jepa.py`, `src/data/pairs.py` (S/C/M = 112/16/96, luật giữ
  ≥1 nhân tố), trainer mới `src/pipeline/trainer.py`, CLI mới `src/train.py`. Xoá:
  `pretraining/`, `downstream/`, `legacy_inference/`, 3 file evaluation cũ, 7 test cũ;
  `src/` còn 4.879 dòng. Kết quả val fold 0 (train 14/val 2, `experiments/rebuild/G1.md`):
  A0 0.117, A2 0.090, C-const 0.085, C-shuf 0.085, A1 0.060, A3 (λ=0.03/0.1/0.3)
  0.050/0.053/0.057 dù `L_suff` về 0.021/0.0026/0.0012, A4 0.025; B1 0.013, B2 0.026.
  Đọc: sweep `L_suff` phẳng (latent đủ biên độ nhưng AP không tăng — bộ chấm Mahalanobis
  không khai thác được kênh đó), A4 tệ nhất, và cả hai control thắng chính A1. Mọi CI
  chồng lấp nhau (n=2 file val) nên chưa có arm nào được công nhận thắng C-const theo
  exit của mục 8; đang chạy nốt 7 fold LOCO cho A0/A1/A2/C-const trước phán quyết cuối.
- 2026-12-16: **G1 verdict cuối (CV 8 fold, 16 file val, `experiments/rebuild/G1_cv.md`).**
  A0 0.088 [0.048, 0.135], A1 0.064 [0.040, 0.091], C-const 0.056 [0.033, 0.081],
  A2 0.055 [0.035, 0.079]. Ghép cặp theo file: A1 − C-const = +0.0078 AP (thắng 10/16),
  A0 − C-const = +0.0317 (thắng 10/16, trung bình bị vài file kéo), A0 − A1 thắng 8/16.
  Kết luận: **không arm nào thắng C-const một cách thuyết phục** — alignment mang tín
  hiệu biên nhưng yếu, regularizer (VICReg/SIGReg) không giúp, A3/A4 bị loại. Theo exit
  của mục 8, nhánh JEPA không đạt gate; hướng chính cho G2 là S2 (nền + residual, tức
  phát triển từ B2) thay vì thêm ngân sách cho alignment. A0 được giữ làm ứng viên latent
  duy nhất nếu cần đối chứng ở G3.
- 2026-12-16: **người dùng chọn tăng ngân sách chạy lại trước khi phán quyết.**
  12 epoch với partition K=10 chỉ là ~1.2 lượt duyệt dữ liệu, nên chưa loại trừ việc
  arm chưa hội tụ. Chạy lại A0/A1/A1_const ở 40 epoch (~4 lượt duyệt) trên cả 8 fold
  (`experiments/rebuild/g1_arms_e40_fold<f>.json`), cùng seed/estimator;
  A2/A3/A4 không chạy lại vì A2 đã âm so với C-const ở CV 12 epoch và `L_suff` đã về
  ~0 ở ngân sách cũ. Quyết định cuối theo bảng CV 40 epoch: nếu A1 vẫn không thắng
  C-const thuyết phục thì dừng JEPA, chuyển S2.
- 2026-12-16: **đánh giá được viết lại (mục 6 mới); verdict G1 ở hai mục trên bị hoãn.**
  Người dùng phản biện: một downstream head đo không đủ chất lượng latent, và loss
  phải được xem trước khi downstream. Đã viết lại `PLAN.md` mục 6 thành ba lớp
  (động lực huấn luyện → chẩn đoán latent → nhiều đầu đọc D1/D2/D3 + control RND)
  và triển khai `experiments/drivers/eval_latent_suite.py`. Kết quả trên checkpoint
  fold 0 (12 epoch, stride fit 4 / eval 2) lật ngược cách đọc cũ:
  encoder ngẫu nhiên chưa train giữ amplitude Ridge R² = 0.997 và đạt D1 AP 0.100,
  trong khi A1 đã train có R² = −0.186, A2 −0.083, A3 (λ=0.3) 0.001; A0 giữ R² = 0.993
  nhưng retrieval cùng toạ độ vẫn ở mức chance cho mọi arm (top-1 ≤ 1.7% so với
  chance 0.35%). Ở lớp 1, A1 có `pred_loss` tăng 0.26 → 0.65 và `cov_loss` tăng
  0.017 → 0.25 với đuôi rất phẳng: huấn luyện hội tụ ổn định về nghiệm xấu cho
  alignment, VICReg phá thông tin biên độ tuyến tính. Train dài không cứu được:
  A1 ở 40 epoch vẫn có amplitude R² = −0.174 (D1 AP 0.074). Loạt e40 đã dừng chủ ý
  sau fold 0. Kết luận tạm bị rút lại: không kết luận "JEPA hỏng" hay "JEPA ổn" từ
  downstream nữa; lỗi nằm ở objective/training (lớp 1-2), và các arm tiếp theo phải
  qua lớp 1-2 (held-out pred_loss giảm, amplitude R² không sụp so với RND, retrieval
  vượt chance rõ rệt) trước khi được chấm downstream.
- 2026-12-16: **chẩn đoán lớp 1 hoàn tất** (`experiments/drivers/diagnose_training.py`,
  fold 0, 12 epoch, held-out = 14 cặp val×train cùng specimen, `heldout_pred` tại
  epoch 0 cho cả ba arm cùng 1.1513 rồi rơi xuống 0.05–0.09 ở epoch 1):
  A0 giảm đơn điệu train 0.29 → 0.006 và held-out → 0.0066 — alignment khái quát
  sang file chưa thấy, nhưng suite cho thấy latent A0 ≈ phép chiếu ngẫu nhiên của
  token (amplitude R² 0.993 như RND, downstream ≈ RND): predictor học được vì token
  đã được chuẩn hoá theo nền ở tầng tokenizer, encoder không cần học thêm bất biến.
  A1 ngược lại: held-out chạm đáy ở epoch 1 (0.053) rồi **tăng** lên 0.64 và phẳng
  ở đó, train pred 0.18 (epoch 3) → 0.64 (epoch 12); `ema_drift` đạt đỉnh 3.82 ở
  epoch 3 rồi giảm xuống 0.70, `grad_norm` = inf ở epoch 1 và 3 (các bước này bị
  AMP scaler bỏ qua). Cơ chế đọc được: VICReg ép latent giãn đều chiều (var hinge
  từ 0.94 xuống 0.02, effective rank 42) bằng chi tiết waveform đặc thù condition,
  khiến latent của B không còn đoán được từ A nữa — objective tự phá alignment mà
  nó tuyên bố học. C-const cho held-out đo theo target hằng (driver đã sửa để đo
  lại theo target thật ở các lần chạy sau) nên chỉ đọc nội bộ được. Kết luận chẩn
  đoán: (i) tokenizer đang làm phần việc bất biến, không phải JEPA;
  (ii) VICReg scan-centered hiện tại có hại rõ ràng ở lớp 1-2;
  (iii) retrieval cùng toạ độ gần chance ở mọi arm nên chưa arm nào học được bất
  biến cục bộ thật. Vòng objective tiếp theo (khi được duyệt) phải qua cổng lớp 1-2:
  held-out pred giảm đơn điệu, amplitude R² không dưới RND, retrieval vượt chance
  nhiều lần — trước khi tốn ngân sách train dài và downstream.
- 2026-12-16: **đảo thứ tự thực nghiệm theo góp ý của người dùng: cách ly tokenizer
  trước, objective sau.** Ba điểm được ghi nhận: (1) chưa có cơ sở đặt ngưỡng retrieval
  tuyệt đối ở lần áp dụng đầu tiên — ngưỡng tuyệt đối bị đình chỉ (`PLAN.md` mục 6.5),
  cổng chuyển sang so sánh tương đối với RND cùng tokenizer sau khi có phân phối tham
  chiếu; (2) B3 giữ nguyên nhưng đổi vai trò thành kiểm tra liều–đáp ứng của VICReg
  (0 / liều thấp / liều cũ của A1) để thực sự trả lời VICReg có tác dụng hay có hại;
  (3) bằng chứng hiện có (A0 ≈ RND ở lớp 2) cho thấy phần lớn tính bất biến đo được
  nằm ở tokenizer, nên các thử nghiệm objective trên tokenizer hiện tại có thể vô
  ích nếu trần của tokenizer tự nó đã thấp. Thứ tự mới: pha 0 cách ly tokenizer bằng
  encoder ngẫu nhiên (các biến thể: nền median cục bộ vs nền góc toàn scan, căn dấu
  có/không, chia `ptp(b)` có/không, z-score từng probe) đo retrieval percentile,
  condition decodability và trần D3; pha 1 sàng lọc objective chỉ trên tokenizer
  thắng pha 0; diễn giải cuối bắt buộc tách đóng góp của tokenizer và của training
  (trained phải hơn RND cùng tokenizer, nếu không training không cộng thêm gì).
- 2026-12-16: **rút gọn tokenizer sau phản biện về độ phức tạp nền.** Việc tích hợp
  V5/V6 (căn dấu toàn scan, kênh nền, đường ống `ref_a`/`ref_b`, head `L_suff` trên
  `z`, arm B*) bị dừng và gỡ bỏ: các thành phần này lấy thông tin không nằm trong
  chính patch đầu vào, chồng cơ chế nền lên một hệ thống đã lấy nền làm trung tâm,
  và thay đổi đồng thời tokenizer lẫn objective khiến không tách được nhân quả.
  Tokenizer giữ dạng đơn giản nhất có bằng chứng: trừ nền median trong patch,
  chia `ptp` của nền patch, kênh biên độ, không căn dấu, 129 kênh. Loạt sàng lọc
  objective dở dang bị xoá output; checkpoint chẩn đoán cũ (A0/A1/C-const fold 0)
  giữ làm bằng chứng lớp 1. Mọi cơ chế nền mới sau này phải qua ablation độc lập
  thắng dạng đơn giản này trên cùng phép đo trước khi được đưa vào code.
- 2026-12-16: **bỏ residual khỏi tokenizer (quyết định của người dùng).** Token mới giữ
  nguyên waveform gốc: `s * x_p / ptp(b)` với `b` = median trong patch chỉ để đo dấu
  (đỉnh trội của `b`, xử lý TMR ngược cực) và thang `ptp(b)`; cộng kênh log-biên độ.
  Không trừ nền, không `ref`, không kênh phụ. Trần của encoder ngẫu nhiên trên
  tokenizer mới (suite, `latent_suite_RND_noresid_fold{0,3}.json`): fold 0 D3 AP
  0.298 (cao nhất từng đo ở fold này) nhưng D1 Mahalanobis sụp (0.014) và effective
  rank chỉ 2.0 — nền dùng chung chi phối latent ngẫu nhiên; fold 3 mọi đầu đọc đều
  gần chance (D3 0.022). Đọc: bỏ residual tự nó không giải quyết bài toán, nhưng nó
  đặt lại đúng vai trò cho JEPA — học cách tách nhiễu defect khỏi nền PECT gốc thay
  vì được tokenizer trừ sẵn. Các thử nghiệm trước (G0, chẩn đoán lớp 1, pha 0,
  audit waveform) giữ nguyên giá trị bằng chứng cho tokenizer residual và cho lựa
  chọn thiết kế; chúng không bị xoá bỏ mà là cơ sở để biết residual-only không đủ.
- 2026-12-16: **thí nghiệm quyết định trained-vs-RND trên tokenizer không-residual
  (fold 0+3, A0 stop-grad 12 epoch, cùng đầu đọc D1/D2/D3 và cùng tokenizer với
  RND).** `pred_loss` train tăng (fold 0: 0.41 → 0.65; fold 3: 0.40 → 0.21 ở
  epoch 6 → 0.38) ngay cả không có VICReg — alignment trên waveform thô khó hơn
  hẳn trên residual. Kết quả val: fold 0 trained D1/D2/D3 = 0.009/0.112/0.198 so
  với RND 0.014/0.110/0.298 (trained kém hơn ở D1 và D3); fold 3 trained
  0.011/0.012/0.044 so với RND 0.011/0.012/0.022 (hoà ở D1/D2, hơn nhẹ ở D3 trên
  2 file). Effective rank của latent trained là 1.0–1.1 (nền dùng chung chi phối).
  Kết luận theo cổng đã đăng ký: **JEPA training như hiện tại không cộng thêm giá
  trị đo được so với encoder ngẫu nhiên, trên cả hai tokenizer residual và
  không-residual.** Mọi so sánh trần-đầu-vào trước đây (D3 của RND qua các biến
  thể tokenizer) chỉ đo độ mạnh thông tin đầu vào cho đầu đọc tuyến tính, không
  phải bằng chứng giá trị của training — các kết luận đó được giới hạn lại đúng
  phạm vi này. Hướng đi tiếp theo phải được quyết định tường minh: hoặc objective
  khiến held-out pred giảm thật trên waveform thô, hoặc bỏ JEPA-training và phát
  triển tokenizer + đầu đọc trực tiếp.
- 2026-12-16: **sàng lọc anti-collapse xuyên condition (C0 off-diagonal / C1 full
  Barlow-Twins trên cặp cùng toạ độ, fold 0+3, 12 epoch, tokenizer không-residual).**
  Lớp 1 thay đổi hẳn: held-out pred của C0/C1 giảm xuống 0.031–0.052 ở cả hai fold
  (A0 đối chứng: 0.72 và 0.38), train pred xuống 0.034–0.053 — BT gỡ được tắc nghẽn
  tối ưu của alignment trên waveform thô. Lớp 2 không qua: effective rank của C0 là
  1.09 ở cả hai fold (PC1 95.5% phương sai) dù η² của PC1 theo file chỉ còn 0.004–0.005
  (chiều chủ đạo đã bất biến condition nhưng không mang defect: AUC của 5 PC đầu
  đều ≈ 0.50); C1 rank 2.43/1.52, η² PC1 0.57/0.32. Lớp 3 so với RND cùng tokenizer:
  fold 0 C0 thắng nhẹ D1/D2 nhưng thua D3 (0.254 so với 0.298), C1 thắng D3 (0.321)
  nhưng thua D1/D2; fold 3 mọi đầu đọc đều gần chance và không phân biệt trained/RND.
  Kết luận: BT sửa được tối ưu alignment nhưng latent vẫn sụp chiều và chưa chứng
  minh được giá trị downstream vượt encoder ngẫu nhiên; không arm nào qua cổng đầy
  đủ ở mục 6.5, không train dài. Sụp đổ còn lại nằm ở chỗ một chiều bất biến duy
  nhất thoả mãn cả pred_loss lẫn BT — cần lực ép phân bổ thông tin defect qua nhiều
  chiều, không phải chỉ decorrelate.
- 2026-12-16 (thu hồi): **hướng "ép latent chứa nội dung defect" bị rút lại theo
  phê bình của người dùng.** JEPA học bản chất PECT; defect là việc của downstream
  task huấn luyện trên latent đã học, không phải mục tiêu của pretraining. Ép
  mục tiêu defect/biên độ vào loss pretraining biến JEPA thành giám sát phụ và
  là thiên kiến trong cách trình bày trước đây; câu kết ở mục trên ("cần lực ép
  phân bổ thông tin defect") bị giới hạn đúng phạm vi đó và không còn là hướng
  đi. Tokenizer hiện tại được giữ nguyên. Việc làm lại từ đầu: phân tích cơ chế
  sụp đổ bên trong objective/kiến trúc/tối ưu (bất biến của normalized-L1 theo
  probe, target stop-grad cùng trọng số, predictor không condition, đường tắt
  theo vị trí/nội suy probe kề, hình học đầu vào của tokenizer) bằng chẩn đoán
  không dùng metric defect/downstream làm tiêu chí chính; chỉ khi cơ chế rõ mới
  thiết kế objective mới. Các hướng/đánh giá cũ không bị xoá nhưng không được
  dùng làm tiền đề cho vòng phân tích này.
- 2026-12-16: **chẩn đoán sụp đổ biểu diễn (theo góp ý của người dùng).**
  `experiments/drivers/diagnose_collapse.py` trên latent train của A0
  không-residual fold 0 và RND cùng tokenizer: trained có effective rank 1.01
  (PC1 chiếm 99.55% phương sai), RND là 1.98 (PC1 66.8%); eta² theo nhóm file
  của PC1 là 0.86 (trained) và 0.71 (RND) — hướng chủ đạo của latent là chữ ký
  file/condition, không phải defect (AUC defect của 5 PC đầu đều ≈ 0.50 ở cả
  hai). Kết luận: sụp đổ có hai nguồn cộng lại — tokenizer thô để nền dùng
  chung chi phối (RND đã rank ~2), và tối ưu JEPA làm trầm trọng thêm
  (rank ~2 → ~1). Vì vậy không thể kết luận tokenizer hiện tại ổn hay không
  khi model đang sụp đổ; mọi đánh giá tokenizer bằng encoder đã train đều bị
  nhiễu này. Trong các arm đã đo, chỉ cấu hình VICReg đầy liều giữ được rank
  cao (42) nhưng lại phá held-out alignment và amplitude — tức anti-collapse
  hiện tại đánh đổi sai chiều. Vòng sửa tiếp theo phải lấy phổ latent làm
  chỉ tiêu chính: anti-collapse tác động trực tiếp lên quan hệ A/B cùng toạ độ
  (vd redundancy-reduction xuyên condition) thay vì giãn phương sai vô điều
  kiện trong scan, và chỉ tiêu qua cổng là rank không sụp dưới RND, eta² của
  PC1 theo file giảm, đồng thời held-out pred vẫn giảm.
- 2026-12-16: **pha 0 hoàn tất, dừng triển khai để bàn hướng (theo quyết định của
  người dùng).** Báo cáo đầy đủ: `experiments/rebuild/P0.md`; số thô:
  `experiments/rebuild/p0_tokenizer_fold{0,3}.json`. Ba kết quả chính: retrieval
  percentile ở mọi biến thể đều 0.49–0.55 (chance 0.50) nên phép đo này không
  phân biệt được tokenizer nào; bỏ căn dấu (V1) thắng V0 về trần D3 ở cả hai fold
  và hai mức đọc nhưng độ lớn phụ thuộc fold mạnh; trần tokenizer thấp và dao
  động theo fold (randenc D3 AP 0.26–0.28 ở fold 0, 0.02 ở fold 3) trong khi JEPA
  đã train phá xuống 0.058 ở fold 0. Ba hướng đang mở cho quyết định tiếp theo:
  (A) sửa tokenizer (V1) rồi sàng lọc objective bằng cổng tương đối so với RND;
  (B) bỏ latent training, phát triển trực tiếp trên token + đầu đọc;
  (C) đặt lại giả định alignment tầng patch. Chưa quyết; không train thêm cho tới
  khi hướng được chốt và ghi vào mục 5–6 của kế hoạch này.
- 2026-12-16: **pha 0 hoàn tất trên fold 0 và 3** (`experiments/drivers/run_p0_tokenizer.py`,
  `experiments/rebuild/p0_tokenizer_fold{0,3}.json`, encoder ngẫu nhiên seed 999):
  (i) retrieval percentile ở mọi biến thể và cả hai fold đều 0.49–0.55 (chance 0.5),
  top-1 ≤ 1.4% — kể cả raw token thô; phép đo này hiện không phân biệt được biến thể
  nào (sàn hiệu ứng), nên nó không được dùng làm cổng chọn tokenizer, chỉ giữ làm
  chẩn đoán âm tính: nội dung patch tại cùng toạ độ xuyên sensor/liftoff gần như
  không truy hồi được bằng cosine trên feature tâm ở bất kỳ tokenizer nào đã thử.
  (ii) Trần D3 (linear probe trên val) phụ thuộc fold rất mạnh: fold 0 đạt 0.259 (V1,
  bỏ căn dấu) và 0.279 (V4, z-score) ở mức randenc so với 0.063 của V0, nhưng fold 3
  mọi biến thể chỉ 0.010–0.023. Hướng bỏ căn dấu thắng V0 ở cả hai fold và cả hai mức
  đọc (raw: 0.116/0.015 và 0.014/0.010; randenc: 0.259/0.063 và 0.023/0.0095) nên được
  chọn làm ứng viên tokenizer cho pha 1, với độ lớn thắng lợi chưa khẳng định được
  ngoài hai fold này. (iii) Condition probe trên val một ô đơn lẻ bị suy biến (mỗi
  trục chỉ có một mức trong val) nên chỉ đọc được sau khi gộp CV.
  Kết luận pha 0: trần tokenizer thấp và dao động theo fold; bước tiếp theo có ý
  nghĩa là sàng lọc objective trên V1 (và V0 làm đối chiếu) với cổng tương đối so
  với RND cùng tokenizer, trên ít nhất hai fold, trước khi bất kỳ train dài nào.

---

## Phụ lục A — Khái niệm đã xét

### A.1 MMD / cosine trên phân phối latent (đã loại khỏi G2)

**Là gì.** Với hai tập vector latent `{z_A}` và `{z_B}` (toàn bộ pixel của hai scan), MMD đo
khoảng cách giữa hai phân phối bằng chênh lệch trung bình của một hàm đặc trưng:
`MMD² = ||mean φ(z_A) − mean φ(z_B)||²`. Cosine trên `(mean, var)` là bản rút gọn chỉ so hai moment
đầu.

**Dùng để làm gì.** Với cặp C/M, không có tương ứng từng pixel (defect ở vị trí khác nhau), nên
không thể so điểm. Còn so **phân phối** thì vẫn có nghĩa: nếu biểu diễn thật sự specimen-invariant
thì hai phân phối phải giống nhau.

**Vì sao loại khỏi G2.** Ba lý do: (i) nó bị thoả mãn một cách tầm thường bởi latent hằng, nên phải
đi kèm variance term và làm phức tạp loss; (ii) thêm một siêu tham số không có cách chọn; (iii)
chưa có bằng chứng nó giúp ích. Giữ làm ablation ở G3 với exit criteria rõ (≥ 0.03 AP).

### A.2 Otsu (đã loại)

**Là gì.** Chọn ngưỡng `t` sao cho phương sai **trong lớp** nhỏ nhất, tương đương phương sai
**giữa lớp** lớn nhất:

```
minimize  w0(t)·σ0²(t) + w1(t)·σ1²(t)
```

với `w0, w1` là tỉ lệ pixel dưới/trên ngưỡng. Giả định ngầm: histogram score có hai đỉnh.

**Vì sao loại.** Histogram score ở đây bị chi phối bởi nền (99.5%), nên không lưỡng đỉnh; và Otsu
được tính trên scan calibration **có chứa defect**, nên lớp "foreground" bị nhiễm. Kết quả đo được
là FPR 21% (`master_benchmark_summary.json:90`).

**Thay bằng.** Ngưỡng = phân vị `1 − FPR_mục_tiêu` của score trên pixel sound của train. Trực tiếp
khớp với metric POD@FPR, và không cần giả định hình dạng histogram.

### A.3 Trimmed loss (đã loại)

**Là gì.** Bỏ `q%` mẫu có residual lớn nhất khỏi loss rồi mới backprop (least trimmed squares,
Rousseeuw 1984; trong học sâu dùng để chịu nhãn nhiễu). Mục đích: fit không bị kéo bởi outlier.

**Vì sao đã cân nhắc.** Defect chiếm 0.75–2.9% pixel; nếu để trong loss, predictor có thể "copy"
defect từ context và loss tại đó xấp xỉ 0.

**Vì sao loại.** Copy trong **predictor** không làm hỏng **encoder**: bộ chấm dùng `z` của encoder,
không dùng latent dự đoán. Vấn đề thật là encoder không có động lực giữ biên độ, và `L_suff` xử lý
trực tiếp điểm đó. Thêm trimmed loss là thêm một siêu tham số và một nguồn bất ổn không cần thiết.

### A.4 Pixel reconstruction (để G3)

**Là gì.** Thêm decoder nhỏ tái tạo 128 mẫu waveform tại probe bị che từ latent, loss MSE ở không
gian input.

**Tác dụng.** JEPA chỉ ràng buộc ở latent, nên không bắt buộc giữ chi tiết mức thấp
(arXiv:2612.18609). Defect là thay đổi biên độ mức thấp, nên reconstruction là lực kéo bổ sung.

**Vì sao để G3.** Nó là lực kéo **cùng hướng** với `L_suff` nhưng đắt hơn (decoder, cân bằng loss,
nguy cơ copy lại). Chỉ dùng khi `L_suff` chứng minh latent đã giữ biên độ mà bộ chấm vẫn hỏng.

### A.5 EMA

**Là gì.** Target là bản copy chậm của encoder, cập nhật `θ_t ← m·θ_t + (1−m)·θ_s`.

**Vai trò.** Ổn định target khi target là biểu diễn của chính input dưới encoder đang đổi. Không
phải cơ chế chống sụp đổ.

**Quyết định.** Giữ như cờ cấu hình; A0 tắt, các arm khác bật. Không thiết kế thêm quanh nó.

### A.6 SIGReg

**Là gì.** Regularizer ép embedding về Gaussian đẳng hướng bằng thống kê sketched; thay EMA,
stop-gradient, teacher-student, scheduler (arXiv:2511.08544).

**Điều kiện.** Bảo chứng identifiability cần chuyển tiếp cộng tính + nhiễu cộng
(arXiv:2605.26379); PECT có tương tác 57.9% (F6) nên không đạt. Regularizer này cũng bị chỉ ra là
yếu trong thực tế (arXiv:2611.31216). Vì vậy chỉ chạy như arm A2.
 