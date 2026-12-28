# JOURNAL — nhật ký thực nghiệm PECT-JEPA

Nhật ký các quyết định và số đo theo thời gian. Mục đã bị thay thế được đánh
dấu **[THAY THẾ]**; số liệu dẫn tới driver đã bị xoá ghi **[driver đã xoá]** —
bản driver nằm ở commit `388ee83`, JSON đầu ra còn trong `experiments/rebuild/`
và `proofs/`. File này chỉ ghi lịch sử; quyết định còn sống ở
[DESIGN.md](DESIGN.md) và [PROTOCOL.md](PROTOCOL.md).

---

- 2026-12-16: tách nhánh `rebuild/core` từ `work/consolidated@ef98d0d`; Lean gate xanh (6906 job,
  249 theorem, 0 `sorryAx`).
- 2026-12-16: bản 1 của kế hoạch. Chốt D1–D9.
- 2026-12-16: bản 2. Bỏ metadata khỏi encoder (D3); bỏ pair C/M khỏi G2 (D12); bỏ trimmed loss;
  thêm A4 (CARE-PECT); chuyển ngưỡng từ Otsu sang phân vị FPR; thêm bảng dọn code và điều kiện
  dừng; viết lại toàn bộ theo dạng kế hoạch.
- 2026-12-16: bản 3. Chốt Q1–Q3 (D13–D15): sweep `λ_s`; `experiments/` read-only, không tái lập số
  cũ; reconstruction là điều kiện. Gộp 5 gate thành 4 gate G0–G3, mỗi gate có danh sách file cụ
  thể. Bỏ gate tái lập canonical (không cần nữa vì số cũ không được trích dẫn).
- 2026-12-16: **G0 xong** **[driver đã xoá]**. `src/evaluation/estimator.py` (dense duy nhất, ngưỡng bắt buộc,
  không Otsu/object/FROC/sizing), `src/evaluation/baselines.py` (B1/B2/B3),
  `src/data/background.py`, `split_by_k`/`leave_one_cell_out` trong `src/data/split.py`
  (16/32/24/8/1). Xoá canonical: `src/run_pipeline.py`, `src/evaluate.py`, 17 file
  `src/pipeline/` + `deployment/`, các file eval cũ; giữ tạm
  `downstream_benchmarks`/`visualizations`/`cscan_extractor` cho tới G1. Kết quả baseline ở
  `experiments/rebuild/G0.md`: B1 AP/chance 1.52–1.89 theo k, B2 1.28–2.20; B3 (prior toạ độ)
  đạt AP 0.85–0.88 trên specimen đã thấy nhưng 0.087 (AUC 0.835, prior gộp) trên Rivet_v2 —
  latent phải thắng cả B2 lẫn không rớt về B3 mới có ý nghĩa. Không specimen nào cho thấy
  đảo cực nghiêm trọng (AUC định hướng ≤ 0.63, `G0.md:22-33`). 5 test nhanh xanh.
- 2026-12-16: **G1 triển khai xong, verdict tạm ở fold 0** **[driver đã xoá]**. Token 129 kênh một nhánh +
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
- 2026-12-16: **G1 verdict cuối (CV 8 fold, 16 file val, `experiments/rebuild/G1_cv.md`)**
  **[driver đã xoá]**.
  A0 0.088 [0.048, 0.135], A1 0.064 [0.040, 0.091], C-const 0.056 [0.033, 0.081],
  A2 0.055 [0.035, 0.079]. Ghép cặp theo file: A1 − C-const = +0.0078 AP (thắng 10/16),
  A0 − C-const = +0.0317 (thắng 10/16, trung bình bị vài file kéo), A0 − A1 thắng 8/16.
  Kết luận: **không arm nào thắng C-const một cách thuyết phục** — alignment mang tín
  hiệu biên nhưng yếu, regularizer (VICReg/SIGReg) không giúp, A3/A4 bị loại. Theo exit
  của mục 8, nhánh JEPA không đạt gate; hướng chính cho G2 là S2 (nền + residual, tức
  phát triển từ B2) thay vì thêm ngân sách cho alignment. A0 được giữ làm ứng viên latent
  duy nhất nếu cần đối chứng ở G3.
- 2026-12-16: **người dùng chọn tăng ngân sách chạy lại trước khi phán quyết**
  **[driver đã xoá]**.
  12 epoch với partition K=10 chỉ là ~1.2 lượt duyệt dữ liệu, nên chưa loại trừ việc
  arm chưa hội tụ. Chạy lại A0/A1/A1_const ở 40 epoch (~4 lượt duyệt) trên cả 8 fold
  (`experiments/rebuild/g1_arms_e40_fold<f>.json`), cùng seed/estimator;
  A2/A3/A4 không chạy lại vì A2 đã âm so với C-const ở CV 12 epoch và `L_suff` đã về
  ~0 ở ngân sách cũ. Quyết định cuối theo bảng CV 40 epoch: nếu A1 vẫn không thắng
  C-const thuyết phục thì dừng JEPA, chuyển S2.
- 2026-12-16: **đánh giá được viết lại (mục 6 mới); verdict G1 ở hai mục trên bị hoãn**
  **[THAY THẾ — đọc theo thiết kế 3 lớp hiện hành]**. Người dùng phản biện: một downstream head đo không đủ chất lượng latent, và loss
  phải được xem trước khi downstream. Đã viết lại `PLAN.md` mục 6 thành ba lớp
  (động lực huấn luyện → chẩn đoán latent → nhiều đầu đọc D1/D2/D3 + control RND)
  và triển khai `experiments/drivers/eval_latent_suite.py` **[driver đã xoá]**. Kết quả trên checkpoint
  fold 0 (12 epoch, stride fit 4 / eval 2) lật ngược cách đọc cũ:
  encoder ngẫu nhiên chưa train giữ amplitude Ridge R² = 0.997 và đạt D1 AP 0.100,
  trong khi A1 đã train có R² = −0.186, A2 −0.083, A3 (λ=0.3) 0.001; A0 giữ R² = 0.993
  nhưng retrieval cùng toạ độ vẫn ở mức chance cho mọi arm (top-1 ≤ 1.7% so với
  chance 0.35%). Ở lớp 1, A1 có `pred_loss` tăng 0.26 → 0.65 và `cov_loss` tăng
  0.017 → 0.25 với đuôi rất phẳng
  (tail_std ≈ 0.001–0.003) — tức huấn luyện ổn định hội tụ về một nghiệm xấu cho
  alignment, không phải dao động. A0 đạt `pred_loss` 0.006 nhưng target là chính encoder
  đã detach nên chỉ số này tự thoả mãn, không đọc được như bằng chứng bất biến. Mọi
  verdict downstream rút ra trước khi đọc bảng này đều bị hoãn.
- 2026-12-16: **chẩn đoán lớp 1 hoàn tất** (`experiments/drivers/diagnose_training.py` **[driver đã xoá]**,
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
  trước, objective sau** **[THAY THẾ một phần — pha 0 đã chạy, xem các mục sau]**. Ba điểm được ghi nhận: (1) chưa có cơ sở đặt ngưỡng retrieval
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
- 2026-12-16: **rút gọn tokenizer sau phản biện về độ phức tạp nền** **[THAY THẾ — tokenizer
  hiện hành là bản không residual, xem mục 2026-12-16 "bỏ residual" bên dưới]**. Việc tích hợp
  V5/V6 (căn dấu toàn scan, kênh nền, đường ống `ref_a`/`ref_b`, head `L_suff` trên
  `z`, arm B*) bị dừng và gỡ bỏ: các thành phần này lấy thông tin không nằm trong
  chính patch đầu vào, chồng cơ chế nền lên một hệ thống đã lấy nền làm trung tâm,
  và thay đổi đồng thời tokenizer lẫn objective khiến không tách được nhân quả.
  Tokenizer giữ dạng đơn giản nhất có bằng chứng: trừ nền median trong patch,
  chia `ptp` của nền patch, kênh biên độ, không căn dấu, 129 kênh. Loạt sàng lọc
  objective dở dang bị xoá output; checkpoint chẩn đoán cũ (A0/A1/C-const fold 0)
  giữ làm bằng chứng lớp 1. Mọi cơ chế nền mới sau này phải qua ablation độc lập
  thắng dạng đơn giản này trên cùng phép đo trước khi được đưa vào code.
- 2026-12-16: **bỏ residual khỏi tokenizer (quyết định của người dùng)**. Token mới giữ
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
  RND)** **[driver đã xoá]**. `pred_loss` train tăng (fold 0: 0.41 → 0.65; fold 3: 0.40 → 0.21 ở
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
  Barlow-Twins trên cặp cùng toạ độ, fold 0+3, 12 epoch, tokenizer không-residual)**
  **[driver đã xoá]**.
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
  phê bình của người dùng**. JEPA học bản chất PECT; defect là việc của downstream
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
- 2026-12-16: **chẩn đoán sụp đổ biểu diễn (theo góp ý của người dùng)**
  **[driver đã xoá]**.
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
  người dùng)** **[driver đã xoá]**. Báo cáo đầy đủ: `experiments/rebuild/P0.md`; số thô:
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
- 2026-12-16: **pha 0 hoàn tất trên fold 0 và 3** (`experiments/drivers/run_p0_tokenizer.py` **[driver đã xoá]**,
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
- 2026-12-16: **sàng lọc anti-collapse xuyên condition bổ sung — kết quả fold 0+3 đã
  ghi ở mục "sàng lọc anti-collapse" phía trên; không lặp lại.**
- 2026-12-17: **checkpoint + cắt tỉa lớn (theo đánh giá ngoài và quyết định của
  người dùng).** Commit `388ee83` chốt toàn bộ trạng thái G0/G1/BT làm mốc rollback.
  Sau đó xoá: toàn bộ 30 driver `experiments/drivers/` (kể cả 7 driver lõi tái lập
  PLAN và 2 audit vật lý — người dùng chọn xoá hết, chấp nhận mất khả năng tái lập,
  bản driver khôi phục được từ `388ee83`); `src/configs/{pipeline,pretraining_scope}.json`;
  `src/models/{adaptation,legacy_inference}/`; `src/downstream/`; `src/utils/`;
  `src/pipeline/{protocols,model_types}.py`; `audit/lint_doc_budget.py`;
  `tests/test_{context_audit,proof_contracts}.py`. `src/` từ ~27.5k dòng còn 24 module
  ≈ 2.8k dòng. `config.py` viết lại: bỏ toàn bộ preset arm/control, `L_suff`, CARE,
  SIGReg, Barlow-Twins — objective còn `pred + VICReg`, cờ `--no-ema`/`--no-vicreg`.
  `split.py` chỉ còn `split_by_k` + `leave_one_cell_out`. Tests viết lại:
  `test_split_protocol` (pin split_by_k/LOCO trên cây giả lập), `test_g1_core`
  (tokenizer/model/pairs), `test_train_cli_contract` (CLI mới), ngưỡng
  `test_import_boundaries` hạ 30→20. Quyết định phụ: **D14 cũ (`experiments/`
  read-only) bị thay thế** — drivers là code nên xoá được; artifact JSON/log trong
  `experiments/rebuild/` giữ lại làm bằng chứng nhưng không còn driver tái lập.
  Contract Lean↔code tạm gãy (`Geometry.lean` cite `pipeline.json` đã xoá);
  người dùng yêu cầu **xây dựng lại phạm vi Lean** thay vì vá — xem `proofs/README.md`.
  Tài liệu tách: `PLAN.md` → index + trạng thái; nội dung vào `docs/{DESIGN,
  PROTOCOL,JOURNAL}.md`.
  **Cùng ngày — Lean đã xây dựng lại xong:** xoá `Ranking` (so sánh 4 contract
  legacy), `OptimizerSpecs` (đóng form Adam/momentum generic), `FourierShift` +
  `TimeAlignment` (nhánh phổ/alignment của tokenizer cũ), mục SIGReg trong
  `LossGuarantees`; sửa `Geometry.lean` cite `pipeline.json` → `config.py`;
  tái tạo `Axioms.lean` (229 định lý, 0 `sorryAx`, `lake build` xanh 4300 jobs);
  cập nhật `PREMISES.md` (P6/P7/P9 — P9 nay khớp `split_by_k` nguyên trạng),
  `proofs/README.md` (phạm vi + nợ tài liệu), ngưỡng CI 205→220. Khôi phục mọi
  phần đã xoá từ `388ee83`.
  **Cùng ngày — đợt xoá thứ hai (quyết định người dùng):** người dùng đánh giá
  các thử nghiệm trước bị thiên kiến (residual, eval JEPA, downstream task)
  nên không còn giá trị tham khảo → xoá `experiments/{restart,rebuild,
  cross_condition}` khỏi đĩa, `src/evaluation/` (estimator + baselines),
  `src/data/background.py`, `tests/test_metric_differential.py`, và 8 script
  probe một lần trong `scripts/` (giữ GT tools + đo vật lý). Lean cắt tiếp
  `pipelineNorm` + 2 theorem của composition retired trong `PipelineSpec`
  (227 định lý, build xanh). `src/` còn 20 module ≈ 2.4k dòng; khi quay lại
  thực nghiệm phải viết lại estimator + driver chấm từ đầu (spec ở
  DESIGN.md mục 6).
- 2026-12-17: **rà soát data/tokenizer + đơn giản hoá preprocessing (quyết định
  người dùng).** Trình bày đầy đủ pipeline trong hội thoại; người dùng duyệt:
  (a) rút `CanonicalCoordinateTransformer` (4 chiến lược match + identity
  fallback + `audit_coverage` + sha256 CSV) về dict-transform với match
  basename→timestamp — xác minh trên data thật: 80/81 file khớp, file duy nhất
  không khớp là Rivet_v2/Chirp/z3 ngoài source_pool (fail-closed đúng thiết kế);
  (b) bỏ `fingerprint` sha256 khỏi `split_by_k`/`leave_one_cell_out`, manifest
  ghi `source_pool`/`train_files`/`val_files`; (c) thêm `preprocess_file` làm
  contract public duy nhất TDMS→[270,270,128] cho train/val/test/infer —
  `PairedPECTDataset`, `proofs/measure_premises.py`,
  `proofs/diagnose_interaction.py` đều đi qua nó; PROTOCOL.md thêm mục 1.0.
  Giữ nguyên: `split_by_k` đầy đủ (chờ evaluation), LOCO fold cố định (không
  fold-per-epoch — val metric phải so sánh được), 3 họ pair S/C/M trong code
  (train vẫn chỉ S), `pos_mlp`. **Đo thử VICReg** (`src.train --samples-per-epoch
  8192 --epochs 4 --max-steps-per-epoch 40`, manifest
  `experiments/rebuild/runs/vicreg_probe/`): `vicreg_loss` ≈ 0.49 gần như
  phẳng suốt 4 epoch trong khi `pred_loss` giảm 0.754→0.306 — tức VICReg đã
  vượt pred_loss về magnitude ngay từ epoch 2 và `var_loss` ≈ 0.98 bão hoà
  (hinge `gamma=1.0` không đạt), `cov_loss` ≈ 0. Smoke 160 step chưa kết
  luận được nhưng ủng hộ lo ngại VICReg áp đảo — quyết định trọng số/tắt VICReg
  để sau khi có run dài hơn.
- 2026-12-17: **sửa VICReg theo đúng quần thể + fold mặc định (quyết định
  người dùng).** (a) `--fold` mặc định `-1`→`0`: train mặc định trên 14 file
  LOCO (val 2 file không vào dataset), `-1` chỉ cho run cuối. (b) Điều tra
  file "thiếu CSV": không thiếu — timestamp trong CSV bị ghi sai
  (`hall_aircore_mixed_..._z3`: CSV `20260125_215815` ≈ z1+3s vs file thật
  `20260126_094628`); thêm match strategy `stem` (basename bỏ timestamp) →
  coverage 81/81 (71 basename + 9 timestamp + 1 stem, 0 ambiguity). (c) VICReg:
  smoke A/B phát hiện collapse trong-patch — không VICReg: std giữa 25 probe
  ~0.001, pred_loss trôi lên 0.64/12 epoch; VICReg cũ (pooled batch) chỉ đạt
  ~0.02 vì đo sai quần thể. Sửa: `compute_patch_probe_vicreg` đo variance/cov
  giữa 16 context probe **của cùng patch** + `var_gamma` 1.0→0.5 (thang cũ
  không bao giờ đạt). Kết quả fold0 12 epoch: var_loss 0.47→0.019,
  within-patch std ~0.55 (≈ across-patch 0.57), pred_loss ổn định ~0.46;
  `--no-vicreg` cùng fold: pred_loss 0.44→0.64, within-patch std ~0.009.
  Runs: `experiments/rebuild/runs/{vicreg_probe,novicreg_probe,
  vicreg_patch_probe,fold0_vicreg_new,fold0_novicreg}/`.
- 2026-12-17: **train dùng cả 3 họ pair S/C/M** (D12 sửa trong DESIGN.md).
  `train.py` bỏ lọc `family=="S"`; `PairedPECTDataset` dựng `directed_pairs`
  trực tiếp từ `allowed_file_pairs` qua tra `file_path` (hỗ trợ cặp xuyên
  specimen; `allowed=None` vẫn giữ hành vi cũ = mọi cặp cùng specimen, eval
  driver không đổi). Fold0: 84 → **170 cặp**, universe 786,080 patch-pair.
  `--resume` thêm vào `src.train` (weights+optimizer+scaler+history+LR step);
  tqdm → `rich.progress`. Notebook Colab `colab/train_rebuild.ipynb` dùng
  `subprocess.run` + `--num-partitions 1` (full universe mỗi epoch).
- 2026-12-17: **estimator lớp 2 đầu tiên (`experiments/drivers/eval_latent.py`, spec
  DESIGN.md mục 6).** Đo trên fold0 checkpoint `fold0_vicreg_new` + RND cùng
  config (JSON: `experiments/rebuild/eval/fold0_fold0_vicreg_new/
  latent_diag.json`):
  - held-out `pred_loss` (cặp train→val cùng specimen): trained **0.466** vs
    RND 1.180 — alignment có khái quát.
  - physical decodability (ridge z→3 lượng vật lý per-probe): trained
    **R² mean −1.20** (log_peak −3.59) vs RND **+0.51** — trained **thua
    RND**, tức training làm mất kênh biên độ/vật lý khỏi latent.
  - condition decodability: sensor/waveform val_acc = 1.0 cả hai; liftoff
    val_acc 0.25 < chance 0.56 (cả hai model).
  - effective rank patch-mean: trained 4.49 vs RND 3.16.
  - cross-condition retrieval median percentile: trained 42.3 vs RND 38.5
    (chance = 50 — cả hai dưới chance, mẫu chỉ 14 cặp crossing).
  - collapse sanity: within-patch std trained 0.55 (khỏe), RND 0.003.
  Đọc thận trọng: physical targets hiện tại là lượng vật lý **generic**
  (biên độ/ptp/năng lượng nền), không phải tín hiệu defect — chúng tương
  quan condition nên objective bất biến-condition có động cơ loại chúng.
  Kết luận tạm: VICReg mới chữa collapse nhưng objective hiện tại có thể
  đang xoá đúng kênh vật lý; cần target defect-aware (GT mask) trước khi
  phán "objective hỏng" theo cổng 6.5.
- 2026-12-17: **root-cause thoái hoá biểu diễn theo epoch (ablation S-only).**
  Colab `rebuild_fold0_long` (all-family 170 cặp, 100 epoch): pred_loss min
  0.266 @ep2 → 0.339 @ep100; eval ep100 phys R² mean −9.14, rank 2.48,
  liftoff val 0.00. Ablation local `ablate_s30` (chỉ S, 84 cặp, 30 epoch,
  cùng seed/fold/lr) cho thấy **cùng quỹ đạo thoái hoá** → loại trừ giả
  thuyết "cặp C/M đầu độc objective":
  - phys R² mean: −1.61 (ep5) → −3.23 (ep15) → −6.77 (ep30);
    effective rank 2.72 → 2.23; held-out pred_loss ~0.51-0.56 phẳng.
  - Phân rã phys R²: `log_amp_rel_bg` ≈ 0.00 và `log_resid_energy` ≈ 0.00
    ở MỌI epoch — **chưa từng được encode transferable**; toàn bộ suy giảm
    đến từ `log_peak_rel_bg` (−4.8 → −9.7 → −20.3, anti-transfer ngày càng
    sâu). Tức không phải "mất dần thông tin có sẵn" mà là objective chưa
    bao giờ tạo kênh vật lý transferable, rồi chuyên biệt hoá nó theo
    specimen/pair.
  - liftoff: train_acc ~0.98 / val_acc 0.24→0.04→0.18 — memorization qua
    danh tính file (14 file train), không phải feature transferable.
  - sensor/waveform val_acc = 1.0 cả hai → decode được nhờ cấu trúc scan,
    không liên quan training.
  Cơ chế (từ `cross_condition_jepa.py`): `normalized_probe_l1` z-score từng
  probe theo feature-dim → loss bất biến scale/mean → **không có gradient
  nào ép giữ biên độ/vật lý**; thành phần dự đoán được ổn định duy nhất
  qua các condition là specimen × vị trí probe → encoder nén latent về
  code low-rank (rank ~2.2/64) đúng hai biến đó; VICReg chỉ ràng buộc
  phương sai GIỮA probe, không ràng rank/information theo feature-dim.
  Khi latent co rank, std theo feature-dim nhỏ → z-score khuếch đại nhiễu
  → train pred_loss tăng sau ep2 (hình chữ U) dù alignment thật không xấu
  đi (held-out phẳng ~0.5). Kết luận: thoái hoá là **tính chất của
  objective + giới hạn dữ liệu (14 file/2 specimen)**, không phải bug
  training; early-stop không cứu được vì amp/resid ≈ 0 ngay từ ep5.
  Hướng thử tiếp theo: `pred_loss_type="l1"` (config đã có, chưa expose
  CLI) — L1 thô giữ gradient biên độ; hoặc auxiliary decode loss tới
  physical/defect target; hoặc chấp nhận invariant-condition đúng mục
  tiêu và đổi eval target sang defect-aware (GT mask).
  Drivers: `experiments/rebuild/runs/ablate_s30/`, eval JSON
  `experiments/rebuild/eval/s30_ep{005,015,030}/latent_diag.json`.
- 2026-12-17: **ablation `pred_loss_type=l1` + defect-aware eval — thu hẹp
  root cause.** (a) `src.train` expose `--pred-loss-type {normalized_l1,l1}`
  (config đã có sẵn); run `ablate_s30_l1` (S-only, 30ep, cùng seed):
  pred_loss **giảm đơn điệu** 0.569→0.432 rồi phẳng (không còn hình chữ U
  như normalized_l1: 0.42→0.47); eval ep5/15/30: phys R² −0.93/−2.82/−4.59
  (vs −1.61/−3.23/−6.77), rank 3.14/3.16/3.02 (vs 2.72/2.34/2.23),
  held-out pred_loss 0.40-0.52 (vs 0.51-0.56) → **z-score normalization
  là một phần nguyên nhân** (giảm ~30-40% thoái hoá) nhưng không phải gốc:
  amp/resid vẫn ≈0 ở mọi epoch. (b) `eval_latent.py` thêm defect-aware
  targets từ GT mask (`data/ground_truth/*/[a-z]*_gt_mask.npy`, 270x270
  khớp scan): mật độ defect per-probe (cửa sổ 7x7, integral image) +
  presence per-patch. Kết quả `s30l1_ep030_defect`: trained density_r2
  −0.01, presence val 0.60; **RND density_r2 +0.01, presence val 0.58**.
  Sanity upper-bound: ridge/MLP trực tiếp trên **patch thô** cũng không
  decode được (density R² −0.07; MLP presence val 0.79 ≈ baseline
  all-negative 0.79) → **thông tin defect không decode được từ biểu diễn
  25-probe đơn-pixel ở bất kỳ dạng nào** (kể cả phi tuyến, kể cả input
  thô). Suy ra: model không "huỷ" defect info — nó không tồn tại trong
  patch representation (defect signature cần context không gian lớn hơn
  hoặc xử lý khác; đồng thời latent không nhận toạ độ tuyệt đối nên
  presence theo vị trí cố định vốn không thể suy ra nếu trace không chứa
  signature). Hệ quả: (i) eval physical generic đo đúng thứ biểu diễn có;
  (ii) auxiliary decode loss (hướng 2) **không được biện minh** cho defect
  targets vì input không chứa thông tin đó; (iii) muốn eval defect phải
  đổi input representation (context lớn hơn / feature khác), không phải
  đổi objective. Drivers: `experiments/rebuild/runs/ablate_s30_l1/`,
  `experiments/rebuild/eval/{s30l1_ep005,s30l1_ep015,s30l1_ep030,
  s30l1_ep030_defect}/`.
- 2026-12-17: **eval residual decodability + aux decode loss — kenh vat ly
  bat bien-condition duoc bao toan.** Tiep noi ablation l1:
  (a) `scratch/analyze_invariant.py` do condition-invariance theo tung truc
  tren cap S: liftoff-only moi dai luong |r|>0.89 (ke ca bien do);
  sensor-only timing/tan so |r|>0.9 nhung bien do sap; waveform-only moi
  dai luong |r|~1.0 nhung chu yeu AM (bien doi xac dinh, khong phai nhieu).
  (b) Phat hien phuong phap: trong 1 condition cell, dai luong vat ly hau
  het LA HANG SO theo patch (val std ~0) -> R2 raw vo nghia. `eval_latent`
  them `condition_residuals` (y - mean theo condition-group, rieng train/val)
  -> `physical_resid_decodability_r2` + `invariant_resid_decodability_r2`
  (target constant tren val -> null). Ket qua l1 ep30: log_amp resid
  trained 0.010 vs RND 0.535 -> training huy kenh pattern khong gian.
  (c) Aux decode loss: `aux_decode_weight` (default 0.0) + `aux_head`
  Linear(embed_dim->3) predict 3 physical targets per-probe tu H_ctx_a;
  CLI `--aux-decode-weight`; aux_loss vao LOSS_KEYS. v1 target RAW: raw
  phys R2 -4.6->-1.8, rank 4.25 nhung resid R2 khong doi (0.03) va
  retrieval ve chance 50 -> head chi giu condition-level amplitude.
  v2 target RESIDUAL (physical - mean theo scan_id trong batch,
  `_scan_centered`, singleton giu raw): weight 0.5, S-only 30ep ->
  **log_amp resid R2 = 0.798 (vs RND 0.535, baseline 0.010)**, peak resid
  0.18, retrieval median 73.1 (tot nhat), liftoff val 0.375 (tu 0.0);
  chi phi: heldout pred_loss 0.549 (vs 0.405), log_peak RAW R2 -98.5
  (he qua dung: condition-level component bi loai co chu dich),
  effective rank 1.73. aux_loss plateau ~0.103 (noise floor batch-resid).
  Ket luan: residual aux loss la co che dung de giu thong tin vat ly
  bat bien-condition; can sweep weight {0.1,0.25,0.5,1.0} tim diem can
  bang voi JEPA pred_loss, va kiem chung tren all-family pairs.
  Drivers: `experiments/rebuild/runs/ablate_s30_{aux01,auxr05}/`,
  eval `experiments/rebuild/eval/s30aux{01,r05}_ep030/`,
  `s30auxr05_ep015/`.
- 2026-12-17: **weight sweep aux residual + kiem chung all-family.** Sweep
  S-only 30ep ep30 (eval_latent resid metrics): weight 0.1/0.25/0.5/1.0 ->
  amp resid R2 0.109/0.519/0.798/0.506; peak resid 0.044/0.120/0.182/0.217;
  resid_energy 0.078/0.099/0.111/0.375; heldout pred_loss
  0.610/0.585/0.549/0.571; retrieval 73.1/65.4/73.1/69.2; liftoff val
  0.25/0.00/0.375/0.285. **Weight 0.5 la diem ngot** cho amp resid;
  weight 1.0 bat dau bat on (grad=inf ep30). heldout pred_loss moi aux
  weight ~0.55-0.61 vs 0.405 baseline -> danh doi co dinh.
  All-family (S,C,M 170 cap) aux 0.5 30ep: amp resid CHI CON 0.133
  (vs 0.798 S-only) nhung resid_energy 0.474 (tot nhat), liftoff val
  0.422, retrieval 69.2, rank 5.40, heldout pred_loss 0.751 (xau nhat);
  co grad=inf ep17/ep30 + ema_drift spike ~ep15. Ket luan: aux residual
  co ich ro tren S-only nhung benefit giam manh khi them cap xuyen
  specimen — objective bat bien-specimen danh doi voi giu physical
  pattern theo specimen. Day la trade-off can quyet dinh o muc tieu
  nghien cuu: invariance manh hon (C/M) hay preservation manh hon (aux).
  Drivers: `experiments/rebuild/runs/ablate_s30_auxr{01,025,10}/`,
  `ablate_all30_auxr05/`; eval `experiments/rebuild/eval/
  s30auxr{01,025,10}_ep030/`, `all30auxr05_ep030/`.
- 2026-12-17: **Task A eval (anomaly detection) + gradient conflict — ket
  luan quan trong.** Driver moi `experiments/drivers/eval_anomaly.py`:
  anomaly score = per-patch prediction residual ||H_pred_b - H_tgt_b||
  (mean/max tren 9 target probe) + latent_gap ||z_a - z_b|| + baseline
  tin hieu tho (3 dai luong vat ly mean/max), cham AP/AUC vs GT mask
  tren 28 cap crossing train<->val (fold0, ~31k patch, 2 mask rounds,
  coord_stride=4). Ket qua fold0 ep30: **pred_err AP=0.240 ~ dung bang
  frac_pos=0.240 (chance), latent_gap ~chance, ca RND cung chance** —
  cho ca s30l1 (S-only) lan s30auxr05 (S+aux0.5). Score tot nhat la
  `sig_log_resid_energy_max` AP=0.506/AUC=0.709 — thong ke tin hieu THO,
  khong qua model. Ket luan: latent JEPA hien tai KHONG chua tin hieu
  defect anomaly — nhat quan voi phat hien truoc (defect khong decode
  duoc tu 25 probe ke ca phi tuyen). Aux loss cung khong cuu duoc
  Task A. Driver `experiments/drivers/grad_conflict.py`: cosine giua
  grad aux va grad (pred+vicreg) tren encoder params ~ +0.007 (S-only)
  / +0.045 (all-family) — **gradient gan truc giao, KHONG xung dot
  toi uu** -> suy giam pred_loss do aux la danh doi thong tin/capacity,
  khong phai interference fixable bang weighting. Hau qua: huong anomaly
  detection can input representation khac (context khong gian lon hon
  hoac C-scan image), khong phai them loss.
- 2026-12-17: **all-family baseline all30 (S,C,M aux=0) hoan tat + Task A
  xac nhan tren moi cau hinh.** all30 ep30: pred_loss 0.329, heldout
  pred_loss 0.578, retrieval 61.5, liftoff val 0.0, amp resid R2 -0.003,
  resid_energy resid 0.080, rank 3.26 — sach, khong grad=inf (khac auxr05
  co spike). Task A anomaly eval (eval_anomaly.py, fold0): pred_err AP
  ~0.24 = chance tren CA 4 cau hinh (all30, all30auxr05, s30l1,
  s30auxr05) va RND; aux khong thay doi ket luan. Score tot nhat van la
  tin hieu tho sig_log_resid_energy_max AP=0.506/AUC=0.709. Ket luan
  Task A: KHONG cau hinh nao cho defect anomaly signal trong latent —
  nut that la input representation 25-probe, khong phai loss/objective.
- 2026-12-17: **eval_downstream.py — downstream probe suite (linear
  probing) dao nguoc ket luan Task A.** Protocol: encoder freeze, probe
  Ridge/LogReg/KNN train tren latent file train fold, cham file val
  (unseen condition combo); feature sets latent/rnd/raw cung budget;
  label tu GT mask (per-probe density, patch presence, condition clf).
  fold0 ep30, 512 patch/file: **defect_patch_presence logreg —
  all30auxr05 AP=0.623/AUC=0.765 (KNN 0.566/0.737), s30auxr05
  0.539/0.674, all30 0.355/0.571, s30l1 0.385/0.592, rnd 0.281/0.542,
  raw 0.264/0.544** (prevalence 0.253). defect_probe_clf (prevalence
  0.048): all30auxr05 AP=0.198/AUC=0.760 vs no-aux ~0.055/0.54,
  rnd 0.277/0.784. Ket luan then chot: **aux_decode_weight=0.5 la
  thanh phan BAT BUOC cho defect signal** — khong aux thi latent mat
defect presence gan nhu hoan toan (AUC~0.57); aux khong chi cai thien
  proxy metric ma tao ra bieu dien dung cho downstream. **To hop
  all-family + aux la tot nhat** — dung du doan tu test protocol
  (can invariance specimen + preservation vat ly). Gioi han: val la
  unseen COMBO cua muc da thay, test that con kho hon (TMR/Chirp/z2/
  Mixed); per-probe localization van yeu (RND ngang trained).
- 2026-12-19: **8-fold LOCO eval_downstream (all30auxr05, aux=0.5) —
  ket qua that te hon fold-0 nhieu.** Train 7 checkpoint fold 1-7
  (runs/fold{k}_all30auxr05, 30ep moi fold) + eval downstream moi fold.
  defect_patch_presence logreg AUC: fold0 0.765, f1 0.701, f2 0.446,
  f3 0.556, f4 0.757, f5 0.799, f6 0.462, f7 0.523 -> mean 0.626±0.135,
  AP mean 0.447±0.192 (prevalence 0.253 moi fold). **Phan tich theo
  val cell: waveform la nhan to chi phoi** — val Gaussian (f0,f1,f4,f5)
  AUC 0.70-0.80; val Square (f2,f3,f6,f7) AUC 0.45-0.56 ~ chance.
  Sensor/liftoff gan nhu khong anh huong. Per-probe clf cung sup theo
  fold: Square-val co fold RND > trained (f2: 0.728 vs 0.516) -> training
  LOAI bo defect-correlated info ma random projection giu duoc. Raw
  signal ~chance moi fold -> Square scan co the von yeu defect signature
  trong 25-probe, hoac model that bai transfer waveform. Hau qua cho
  test that: Chirp la waveform LEVEL chua thay — fold Square la canh bao
  waveform la truc yeu nhat cua defect detection. Can chan doan: defect
  signal co trong Square scan khong (raw-based, khong qua model).
- 2026-12-21: **MLP downstream probe + aux channel weights — xac nhan
  boundary vat ly.** eval_downstream them MLPClassifier(64) cho patch
  presence: 8-fold all30auxr05 mean AUC logreg 0.626 / knn 0.568 /
  mlp 0.643 — phi tuyen chi them chut it, Square-val van ~chance ->
  probe capacity khong phai nut that. Thi nghiem (b): aux_channel_weights
  [0.2,1,0.2] nhan kenh log_resid_energy (defect-sensitive), aux=0.5,
  fold0+fold2 30ep. Ket qua downstream: **fold0 (Gaussian-val)
  logreg AUC 0.824 vs 0.765 (+0.059), probe_clf 0.811 vs 0.760,
  densR2 0.032 vs 0.019 — cai thien ro**; **fold2 (Square-val)
  logreg 0.420/mlp 0.493 vs 0.446/0.454 — khong cuu duoc, tham chi te
  hon nhe**. Ket luan: aux nhan kenh defect-sensitive giu tot hon tin
  hieu DA CO, nhung khong the tao tin hieu khong ton tai trong input —
  boundary la SNR theo o (specimen x sensor x waveform), khong phai
  objective. Code: config.aux_channel_weights + CLI
  --aux-channel-weights; trainer resume drift-check them aux fields.
- 2026-12-21: **auxresid [0.2,1,0.2] du 8 fold — cai thien nhat quan,
  ap dung duoc.** Downstream patch-presence logreg AUC mean 0.626 ->
  0.674 (+0.048; Gaussian-val 0.755->0.820, Square-val 0.497->0.528);
  MLP mean 0.643 -> 0.642 (trung tinh). Fold0 latent metrics auxresid
  vs auxr05: amp resid R2 0.225 vs 0.133, resid_energy 0.499 vs 0.474,
  heldout_pred_loss 0.574 vs 0.751 (tot hon!), retrieval 76.9 vs 69.2,
  liftoff 0.516 vs 0.422, rank 10.6 vs 5.4 — auxresid TOT HON gan nhu
  moi metric ke ca pred_loss. Nhanh: grad=inf 2-4 lan/run (nhieu hon
  auxr05) — mild instability can luu y khi train dai. Ket luan: channel
  weights [0.2,1,0.2] la improvement hop le cho aux arm; khong cuu
  duoc o Squre-val (boundary SNR du lieu dung nguyen). Ung vien config
  cho final train 16 file: all-family + aux 0.5 + channel [0.2,1,0.2].
- 2026-12-21: **Final train 16 file + zero-shot test 65 file — ket qua
  that, co bat ngo quan trong.** Train `final_all16_auxresid` (fold -1,
  224 cap S,C,M, aux 0.5 + channel [0.2,1,0.2], 30ep; pred_loss=0.545,
  aux_loss=0.075, grad=inf vai lan — mild instability da biet). Driver
  moi `experiments/drivers/eval_test.py`: probe LogReg/KNN/MLP train
  tren latent 16 file pool (~8k patch, 512 patch/file), cham ZERO-SHOT
  65 file test k-axis (33,280 patch); baseline rnd/raw cung budget;
  nhan theo k-group, specimen, truc lech don. Ket qua defect patch
  presence (prevalence 0.262): **latent MLP AUC=0.574, logreg 0.538,
  KNN 0.564; rnd ~0.49-0.50; raw ~0.49-0.51 — raw CHANCE tren MOI
  nhom.** Breakdown latent/mlp theo truc lech: k1|liftoff(z2) AUC=0.800,
  k1|specimen(Rivet_v2) 0.738 — transfer TOT; k1|sensor(TMR) 0.545,
  k1|waveform(Chirp) 0.484 ~ chance; moi combo chua waveform+sensor deu
  ~0.5; k4 0.607. Doi chieu raw/mlp: liftoff 0.497, specimen 0.485 —
  raw khong transfer gi ca. **Ket luan trung tam: JEPA latent dat
  invariance dung muc tieu — defect info song sot xuyen liftoff/specimen
  o muc raw khong song sot; waveform Chirp va sensor TMR pha huy defect
  signature o muc khong the phuc hoi — gioi han vat ly cua du lieu,
  khong phai objective.** Luu y trung thuc: (1) raw baseline la
  patch-mean trace 128 kenh — feature don gian co y, khong phai upper
  bound; (2) k1 group ~8 file/nhom, patch trong file tuong quan — AUC
  co file-level variance chua uoc luong; (3) day la danh gia 1 lan tren
  model final, khong co fold-variance phia test. JSON:
  `experiments/rebuild/eval/final_all16_auxresid_test/test.json`.
- 2026-12-22: **Phan tich Chirp/TMR sau zero-shot test — boundary KHONG
  phai vang tin hieu, ma la transfer condition-specific.** Ba lop do
  tren cung patch set (256-512 patch/file, 81 file):
  (1) `scratch/analyze_chirp_tmr.py`: raw_resid (resid_energy THO,
  within-file AUC) tren test files — waveform means: Chirp 0.784,
  Gaussian 0.759, Square 0.725; sensor: TMR 0.749 ~ Hall_Pot 0.801;
  nhieu file Chirp/TMR raw_resid 0.87-0.98 (tmr_rivet_chirp 0.977).
  -> defect signature TON TAI MANH trong tin hieu tho cua Chirp/TMR,
  khong kem hon pool. Dong thoi lat_mlp tren cac file do 0.34-0.66 —
  latent probe fail ke ca khi raw SNR cao nhat.
  (2) `scratch/analyze_chirp_latent_channels.py`: ridge pool->
  log_resid_energy tren per-probe latent — pred_resid AUC: Chirp 0.488,
  Gaussian 0.605, Square 0.578, TMR 0.551 -> kenh aux KHONG transfer
  sang level moi (ke ca khi train probe tren latent, khong phai aux
  head truc tiep).
  (3) `scratch/analyze_within_condition.py`: 2-fold CV TRONG dieu kien
  (train tren nua file Chirp -> cham nua kia, latent patch-mean):
  waveform=Chirp lat_lr 0.661 / lat_mlp 0.523 (rawtr ~0.50);
  Gaussian 0.748-0.760; Square 0.626-0.676; sensor=TMR lat_lr 0.655;
  specimen=Rivet_v2 0.689-0.693. -> **latent TREN input Chirp van
  chua defect info** (AUC 0.66 > rawtr 0.50), nhung ma hoa theo cach
  condition-specific ma probe pool-trained khong doc duoc.
  Ket luan sua doi: boundary khong phai "khong co tin hieu" ma la
  "defect signature la condition-covariant — info ton tai trong latent
  nhung khong o dang condition-invariant ma probe chung doc duoc".
  JEPA invariance da transfer duoc liftoff/specimen (0.74-0.80) nhung
  waveform/sensor thay doi vat ly defect response nen concept defect
  khong invariant theo nghia ma probe can. Artifacts:
  experiments/rebuild/eval/chirp_tmr_analysis.json,
  chirp_tmr_latent_channels.json, within_condition_cv.json.
- 2026-12-22: **Tokenizer variants (conv stem / MLP projection) + probe
  suite mo rong — bottleneck KHONG nam o front-end.** Them
  config.tokenizer_type {linear|mlp|conv} + CLI --tokenizer-type;
  ConvStemProjector (2x conv1d tren 128 mau song + nhanh log_amp) va
  MLPProjector (129->256->128->64) giu nguyen token_features 129 kenh.
  Masking wedge va predictor no-condition-B giu nguyen theo quyet dinh.
  Train final_all16_auxresid_{conv,mlp} fold -1, 30ep, cung recipe
  auxresid. Driver moi experiments/drivers/eval_probe_suite.py: phys9
  ridge R2 (9 dai luong vat ly patch-level), cond_clf pool-split,
  defect presence + per-file AUC, severity regression — cache feature
  npz theo tag.
  KET QUA so voi linear baseline (final_all16_auxresid):
  - Self-supervised: conv pred_loss=0.135, mlp=0.204 vs linear=0.545
    (latent std ~0.91-0.96 ca ba -> khac biet la that, conv/mlp du doan
    target latent TOT hon 3-4x; cov_loss cung cao hon -> latent co the
    redundant hon).
  - Downstream defect presence zero-shot: linear logreg 0.549/mlp
    0.560; conv 0.527/0.526; mlp-tok 0.520/0.532 -> KHONG cai thien,
    hoi te hon. Tren file Chirp rieng: mlp-tok mlp-probe 0.547 > linear
    0.520 nhung TMR thi conv te hon (0.47 vs 0.56) — khong nhat quan.
  - phys9 zero-shot test R2: ca ba deu ÂM tren moi dai luong (train R2
    ~0.93-0.99) -> mapping vat ly khong transfer sang level moi o bat ky
    tokenizer nao; conv/mlp con te hon linear tren nhieu kenh.
  - cond_clf (pool file split): linear waveform=0.990 (ro ri),
    liftoff=0.734; conv giam ro ri (wf 0.579, lf 0.691); mlp-tok sensor
    =0.954 (ro ri sensor). Invariance khong dong nhat giua variants.
  - severity density: ca ba ~0 (pearson |r|<0.02).
  KET LUAN: giai thuyet "Linear(129->64) la bottleneck" BI BAC BO —
  projector sau hon giup JEPA prediction nhung KHONG giup thong tin
  defect/physics transfer sang condition level moi. Gioi han nam o
  tinh condition-covariant cua defect signature + task, khong phai
  capacity front-end. Linear tokenizer giu lam canonical.
- 2026-12-22: **M1 masking sweep num_target_rays {2,4} — ti le target/context
  dieu chinh duoc diem invariant, rays3 van toi uu cho defect AUC.**
  Train final_all16_auxresid_{rays2,rays4} fold -1 30ep cung recipe
  (topologies.py tong quat: r tia x 3 ring -> 3r target; r=2: 6tgt/19ctx,
  r=4: 12tgt/13ctx; 16 partition giu nguyen). Eval probe_suite +
  eval_test zero-shot:
  - defect presence test (mlp probe): rays3 0.574 / rays2 0.547 /
    rays4 0.546 -> canonical tot nhat, chenh ~0.03.
  - NHUNG k-breakdown rays2 (mlp): k3 groups 0.557-0.589 vs rays3
    0.457-0.612; k4 0.697 vs 0.607 -> rays2 TOT HON RO tren nhom lech
    nhieu truc (unseen nang); bu lai k1|sensor (TMR) 0.495 vs 0.545.
  - cond_clf pool-split: rays2 lam latent BAT BIEN hon ro — waveform
    0.990->0.500, liftoff 0.734->0.534, specimen->0.500; nhung sensor
    0.515->0.832 (ro ri sensor tang — TMR polarity la tin hieu re de
    predict). rays4: waveform 0.500, liftoff 0.636.
  - phys9 zero-shot test R2: rays2 la variant DAU TIEN co kenh duong —
    ptp 0.711, resid_energy 0.598, t_rise50 0.336, decay_slope 0.272
    (train R2 ~0.996); rays3/rays4 am tren moi kenh. => prediction task
    de hon (6 target) khien encoder it ma hoa condition-specific hon,
    latent lo ra dai luong vat ly theo cach transfer duoc tren mot so
    kenh.
  - pred_loss: rays2 0.370 / rays4 0.468 / rays3 0.545 (khong so truc
    tiep duoc vi tap target khac nhau).
  Ket luan: ty le masking la MOT dial dieu chinh invariant-vs-detail —
  it target hon -> latent invariant hon, tot hon duoi shift nang nhung
  mat defect tren truc sensor. Khong co variant thang tuyet doi; rays3
  giu canonical cho defect detection, rays2 la operating point thu vi
  cho extreme-shift. Buoc tiep: M2 input scale (star_radii/grid_stride)
  — footprint patch hien tai chi +-7px tren scan 270px.
- 2026-12-22: **M2 input scale star_radii {4,8,14} va {8,16,28} — footprint
  lon hon dat sensor-invariance nhung defect AUC khong cai thien.**
  Footprint patch canonical chi +-7px/scan 270px; 2 run fold -1 30ep
  cung recipe auxresid, --star-radii override (canonical (2,4,7) trong
  config/Lean/tests khong doi). LUU Y: task defect-presence DOI khi
  radii lon — 25 probe trai rong hon -> prevalence 0.262->0.543 (r414)
  ->0.758 (r81628), AUC khong so truc tiep duoc giua cac scale.
  Ket qua eval_test (mlp, prevalence khac nhau):
  - r414: AUC 0.526, k1|liftoff 0.781, k1|specimen 0.626 (te hon
    baseline 0.738), k4 0.419.
  - r81628: AUC 0.478-0.532, k1|liftoff 0.622, k1|specimen 0.484 —
    footprint qua lon lam mat defect localization.
  - cond_clf: sensor -> 0.500 (chance) ca hai — sensor-invariance dat
    duoc nho context khong gian lon hon; waveform van ro ri 0.89-0.99.
  - phys9: r81628 lai co kenh duong ptp 0.342 / resid_energy 0.623
    (giong rays2) — pattern lap lai: variant invariant-hon -> dai
    luong bien do transfer duoc.
  TONG HOP M1+M2: masking ratio va input scale deu la dial
  invariant-vs-detail; ca hai huong invariant-hon (rays2, radii lon)
  deu cho phys9 kenh duong nhung KHONG cai thien defect AUC zero-shot.
  Ket luan: representation knobs da quet (tokenizer, masking ratio,
  spatial scale) — khong cai nao mo duoc cross-waveform defect
  detection; boundary condition-covariance dung vung. Canonical giu
  nguyen: linear tokenizer + rays3 + radii (2,4,7).
- 2026-12-24: **Input audit theo tang pipeline (scratch/audit_pipeline_stages.py,
  audit_transfer_rawfeat.py; JSON: eval/pipeline_audit.json,
  eval/rawfeat_transfer.json).** Tra loi cau hoi "thong tin vat ly bi mat o
  tang nao" — khong train, ridge decode phys9 (9 dai luong, target tinh
  tren song 128 mau pre-lowpass), random 80/20 split theo mau.
  Audit A (per-pixel, 16 file pool): resample 500->128, lowpass 2500Hz,
  normalize_global_peak deu LOSSLESS — phys9 R2 ~1.00 o moi stage
  (chi t_peak ~0.72, zcr ~0.97 do ban chat phi tuyen cua dai luong).
  Audit B (patch-level): token_features 25x129 decode phys9 R2=1.00 —
  tokenizer input khong mat thong tin nao ma probe tuyen tinh doc duoc.
  Audit C (zero-shot transfer): ridge train tren pool token_features ->
  cham 65 file test: R2 test AM sau (-1 den -126, k4 toi -1e24 do
  ngoai suy tau tuyen tinh tren feature OOD) — nghia la DAU VAO THO
  cung khong transfer duoc phys9 sang condition level moi.
  DOI CHIEU latent canonical (suite.json): phys9 test R2 -0.16..-2.48 —
  am nhung BIEN HON rawfeat rat nhieu (encoder nen latent vao khong
  gian chan, khong no extrapolation).
  KET LUAN: pipeline + tokenizer khong phai nut that; tinh
  condition-covariance cua dai luong vat ly/defect signature da co san
  trong du lieu o muc feature tho — encoder JEPA chi co the hoc phan
  bat bien-condition, khong the tao ra thong tin khong ton tai.
  Dieu nay dong khung cho moi quyet dinh input/masking tiep theo:
  cai thien representation chi co gia tri neu no giup encoder TIM
  DUOC cau truc bat bien tot hon, khong phai vi input thieu thong tin.
- 2026-12-25: **Hai phep do quyet dinh huong di (scratch/analyze_probe_agreement.py,
  audit_defect_rawfeat.py; JSON: eval/probe_agreement.json,
  eval/rawfeat_defect.json).**
  Do 1 — probe agreement: train probe defect RIENG tung condition level
  tren latent (cache suite_feat canonical), cham cheo level->level.
  Ket qua AUC ma tran (off-diag = probe level i cham level j):
  waveform 0.531 / sensor 0.531 / liftoff 0.610 / specimen 0.573.
  Liftoff off-diag CAO HON diag (0.610 vs 0.556) — bat bien that su;
  waveform/sensor yeu nhat. => TON TAI invariant structure mot phan,
  manh theo truc liftoff/specimen, yeu theo waveform/sensor. Headroom
  con lai nho, tap trung o truc da biet la yeu.
  Do 2 — defect classification tren token_features tho 25x129 (3225d,
  feature day du truoc encoder, cung patch/label voi eval_test):
  logreg AUC 0.516 / mlp 0.528 vs latent 0.549/0.574. => Raw feature
  day du cung fail zero-shot defect; JEPA latent TOT HON rawfeat
  ~+0.05 AUC — bang chung cong bang bit lo hong "raw baseline yeu".
  KET LUAN TONG: invariant content cua defect signature la CO THAT
  nhung YEU va khong deu theo truc; JEPA da khai thac phan lon phan
  doc-tuyen-tinh-duoc; tran con lai la gioi han du lieu, khong phai
  method. Huong hop ly: chap nhan tran zero-shot, dinh nghia lai
  "ban chat" = perturbation cuc bo condition-relative (resid_energy
  AUC 0.78-0.98 moi condition) + few-shot adaptation tren latent.
- 2026-12-25: **BUOC 1+2 cua chuong trinh reset do luong (model-free).**
  Buoc 1 — defect_extent (scratch/measure_defect_extent.py, JSON
  eval/defect_extent.json): radial profile cua log(resid_energy/median)
  quanh GT mask, 81 file. Ket qua: defect observable BIEN DOI theo
  condition — excess_mass z1=0.876 vs z2=0.270/z3=0.304 (~3x),
  extent50 z1=2.37px > z2=1.63/z3=1.89. Huong la SNR (liftoff gan ->
  signature defect manh hon), KHONG phai blur hinh hoc don thuan.
  Xac nhan: label GT-vat-ly != defect-observable, divergence phu
  thuoc condition — moi task defect truoc day chia se gia dinh nay.
  Buoc 2 — factorial_anova (scratch/factorial_anova.py, JSON
  eval/factorial_anova.json): OLS day du 81 file factorial, 14 dac
  trung/pixel, 32.4k mau, eta2 partial drop-one. Ket qua chinh:
  waveform dieu khien dac trung thoi gian/phep (t_peak 0.034,
  t_rise50 0.038, dom_freq 0.037, zcr 0.038, bp_mid 0.061);
  sensor dieu khien bien do (ptp 0.050, bp_high 0.058,
  log_ptp_rel 0.139); liftoff eta2 ~0.000 MOI dac trung — vi
  normalize_global_peak da xoa main-effect liftoff khoi tin hieu
  (preprocessing co chu dich); specimen hieu ung yeu, chu yeu nam
  trong TUONG TAC sensor:specimen (0.093), sensor:waveform (0.092),
  sensor:liftoff (0.091) cua log_ptp_rel. Y nghia: "ban chat" PECT
  phan ra duoc = (dang song kich thich) x (dap ung sensor) x
  (vat lieu/liftoff) — va normalization da chon loc san liftoff.
- 2026-12-25: **BUOC 4 — within-file anomaly paradigm (model-free).**
  scratch/within_file_anomaly.py, JSON eval/within_file_anomaly.json,
  81 file. v1 pixel-level: AUC ~0.49-0.58 (gan chance) — xac nhan
  truc giac defect signature qua yeu o 1 pixel, can tong hop khong gian.
  v2 spatial pooling (gauss sigma {4,10}, max-filter {9,21}) x mask
  dilation {0,3,8}: best = ptp_log|max9|d3, mean AUC=0.604
  CI95=[0.585,0.625], median 0.611, 53% file >0.6. Breakdown:
  waveform Square=0.520 (gan chance), Chirp=0.644, Gaussian=0.650;
  liftoff z1=0.640>z2=0.598>z3=0.576 (don dieu, khop B1 SNR);
  sensor ~0.59-0.62 ngang nhau; specimen Corrosion=0.557 yeu nhat,
  rivet ~0.63. Y nghia: (a) defect detection trong file KHA THI
  nhung yeu — khong dat nguong production; (b) observability defect
  phu thuoc condition ca trong paradigm within-file; (c) so sanh
  voi eval_anomaly sig_* 0.78-0.98 truoc day: khac protocol (patch-
  level aggregation + defect-density label), KHONG mau thuan nhung
  khong duoc tron lan. Day la tran tham chieu model-free cho moi
  latent-based anomaly score tiep theo.
- 2026-12-28: **HUONG 1 — disentanglement probe (dinh nghia 'ban chat'
  moi: condition x material factorization).** scratch/disentangle_probe.py,
  cache scratch/disentangle_feat.npz (20736 mau, 81 file, latent 64d +
  rawfeat 3225d + y/dens + metadata), JSON eval/disentangle_probe.json.
  Ket qua: (A) latent GIU condition gan nhu hoan hao — decodability
  sensor 0.997, waveform 0.997 (raw ~1.0/0.994); liftoff 0.359 > raw
  0.133 (JEPA trich duoc liftoff tot hon probe tuyen tinh tren raw);
  specimen 0.419 ~ raw 0.406. (B) defect readout in-distribution:
  lat 0.635 vs raw 0.597 (+0.038, nhat quan +0.05 zero-shot); NHUNG
  conditioning KHONG giup (lat+cond 0.628 <= lat 0.635; raw+cond
  0.596 <= raw 0.597). (C) dim attribution: sensor/waveform R2~0.99
  — latent bi condition DOMINATE; dens R2~0, max |corr dim,dens|
  =0.057. (D) defect-probe weight alignment 27 cell: cos mean=0.09
  — khong co shared defect direction. KET LUAN: latent la condition-
  dominated joint code; factorized material subspace KHONG ton tai
  o dang probe-doc-duoc; conditioning khong mo khoa material info.
- 2026-12-28: **HUONG 1b/2/3 bo sung tren cache — latent within-file
  anomaly + dens regression.** scratch/latent_within_file.py, JSON
  eval/latent_within_file.json. Within-file anomaly (score = L2
  distance toi centroid cua file, patch-level): latent 0.651
  [0.626,0.678] vs rawfeat 0.651 [0.616,0.686] — NGANG NHAU, JEPA
  khong them gia tri anomaly. Diem sang: latent on dinh hon rawfeat
  tren Square (0.619 vs 0.494). Dens regression (material magnitude
  proxy): latent R2=-0.02, rawfeat R2=-1.83 — material magnitude
  khong doc duoc tu patch-mean latent. TONG KET 3 huong: du lieu co
  material signal yeu va condition-mixed; JEPA bao toan no ngang raw
  nhung khong khuech dai; khong co representation trick nao tao ra
  tin hieu khong co san. Huong production thuc te = within-file
  anomaly statistics (khong can JEPA).
