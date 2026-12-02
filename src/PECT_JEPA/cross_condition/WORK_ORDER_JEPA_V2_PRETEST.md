# WORK ORDER: PECT-JEPA V2 Pre-Test — Chuẩn hóa Downstream 5-Task & Tiền Kiểm Vật lý Đầu vào / Kiến trúc

**Trạng thái:** Gate 1 (Input Physics Pre-Test trên 81 file TDMS thật) ĐÃ HOÀN TẤT; Bộ đánh giá 5-Task chuẩn ([standard_suite.py](evaluation/standard_suite.py)) ĐÃ KIỂM THỬ (5/5 PASS). Chưa chỉnh sửa bất kỳ file kiến trúc JEPA nào trong `models/` và chưa chạy train GPU dài.  
**Nhánh Git:** `feat/standard-suite-and-physics-pretest`

---

## 1. Bản đồ Git Lịch sử (Historical Code Recovery Map)

Các nhánh thử nghiệm cũ từ `exp44`–`exp69` đã được lược bỏ khỏi cây mã nguồn chính ở `HEAD`, nhưng vẫn lưu toàn vẹn trong lịch sử git để đối chiếu/khôi phục khi cần:

| Commit SHA | Ngày | Nội dung & Thành phần có thể khôi phục | Lưu ý rủi ro / Bằng chứng thực nghiệm |
|---|---|---|---|
| `131889a` | 2026-10-24 | Mã nguồn `exp44`–`exp69` (`latent_disentanglement`, `two_stream_backbone`, `diffusion_attention`, `exp60`, `exp62`, `exp63`) | Đạt đỉnh Zero-shot 16-file cũ ở `exp63` (`LP 0.6435`) và `exp62` (`Maha 0.7549`), nhưng `Chirp` kẹt ở `0.551` và `c_B` không đi qua `extract_features` (`FM31`). |
| `c479683` | 2026-10-20 | `exp66`: Toán tử chuyển đổi miền tương đối $T(c_A, c_B)$ + `pure_film` (multiplicative FiLM không bias cộng) | **Bị phân kỳ sớm ở epoch 16–19**: `val_loss` tăng `0.100 -> 0.537`, `zc_cond_loss` tăng `0.009 -> 0.473` (nhiễu bởi `two_stream_backbone` + `pool_var_weight=1.0`). |
| `23455b5` | 2026-10-21 | `exp68`: Unified 64D OPF-JEPA + chữ ký phổ Dodd–Deeds `c_B` + `normalized_l1` | Chữa sập hạng `FM22` (`R_eff = 61.81D / 64D`), nhưng Zero-shot 16-file vẫn kẹt (`Test LP 0.5945`). |
| `08df9b9` | 2026-10-25 | Explicit pretrain scope + chỉ giới hạn `L_inv` (không cap VICReg — sửa `FM22`) | Giữ ổn định VICReg khi phối hợp `L_inv`. |
| `cd946b0` | 2026-10-25 | `exp71a/b`: Per-file `scan_id` cho VICReg + patch-level VICReg | Đẩy probe transfer 81-file lên `AUROC 0.922–0.932`, nhưng đánh đổi Zero-shot vì pretrain trên cả 81 file. |
| `a0648da` | 2026-10-26 | `exp72a/b`: Radial spatial pool (`FM35`) + Multiscale Conv Tokenizer + `continuous_phasor` (`FM36`) | Chứng minh 1D CNN thô với global pooling làm rò rỉ đường bao sóng kích thích (`val_sound_var` giảm 73×, `Test LP` tụt về `0.6086`). |

---

## 2. Kết quả Gate 1 — Input Physics Pre-Test trên 81 File TDMS Thật

Nguồn số liệu: `experiments/pretest_input_physics_v2/pretest_report.md` và `pretest_summary.json` (0% training JEPA, đánh giá toàn lưới `270x270`).

### 2.1. Chọn $\lambda_{\text{reg}}$ cho Wiener Relative Scattering Transfer Function (RTF)
Quét $\lambda_{\text{reg}} \in \{10^{-3}, 10^{-2}, 5\cdot 10^{-2}, 10^{-1}\}$ trên `wiener_rtf_spec` (16 harmonics):
- **$\lambda_{\text{reg}} = 0.001$ đạt tối ưu** (không bùng phát nhiễu stopband): `d_src Chirp = 3.692`, `d_src TMR = 3.649`, `Raw CNR = 0.2188`, `Same-Flaw Centered Cos = 0.5647`, `Top-1 Retrieval = 0.1354`. Tăng $\lambda$ lên `0.1` làm `Same-Flaw Cos` giảm còn `0.4023` và `d_src Chirp` tăng lên `5.030`.

### 2.2. Bảng So sánh Gate 1A–1C (Hình học Đầu vào & Độ rò rỉ Điều kiện)

| Biểu diễn đầu vào | Dim | `d_src` Chirp | `d_src` TMR | `d_src` z2 | Raw CNR (`z1/z2/z3`) | Same-Flaw Cos (Overall / Wave / Sensor / Lift) | Top-5 Retr | Domain Leakage LOSO (Sensor / Wave / Lift) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `current_tokenizer_raw` | 183 | 5.75 | 3.88 | 3.68 | 0.1856 (`0.264/0.153/0.139`) | 0.0225 (`-0.063 / 0.128 / 0.043`) | 0.2108 | **99.77% / 100.00% / 54.04%** |
| `fft_64` | 64 | 4.47 | 2.88 | 3.03 | 0.1357 (`0.188/0.124/0.095`) | 0.4581 (`0.394 / 0.584 / 0.860`) | 0.4092 | 98.16% / 99.99% / 38.93% |
| `bg_sub_residual` | 132 | 2.77 | 3.77 | 2.21 | 0.2128 (`0.275/0.175/0.188`) | 0.0995 (`0.023 / 0.172 / 0.887`) | 0.3308 | 26.47% / 41.68% / 41.90% |
| `wiener_rtf_spec_lam0.001` | 80 | 3.69 | 3.65 | 2.49 | 0.2188 (`0.255/0.209/0.193`) | 0.5647 (`0.626 / 0.543 / 0.888`) | 0.4769 | 33.30% / 81.81% / 38.14% |
| `wiener_rtf_impulse_lam0.001` | 128 | 2.99 | 3.13 | 2.04 | 0.1984 (`0.218/0.202/0.175`) | **0.5898** (`0.628 / 0.639 / 0.900`) | 0.4631 | **23.89% / 37.77% / 32.15%** |
| `wiener_rtf_hybrid_lam0.001` | 85 | 3.37 | 3.38 | 2.47 | **0.2214** (`0.313/0.188/0.163`) | 0.5881 (`0.667 / 0.541 / 0.851`) | **0.4738** | 29.87% / 79.40% / 38.21% |

*(Ngẫu nhiên 3 lớp cho Domain Leakage là `0.3333`.)*

### 2.3. Gate 1D — Hiệu năng True Zero-Shot 5-Task (Không qua JEPA)

| Split / Biểu diễn | Maha ObjAP | Maha FROC | LP PixAUC | LP ObjAP | LP FROC | Rivet AUC (Maha / LP) | Size D MAE (mm) | Size D R² | Size D $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cross_specimen` (12/4/65)** `current_tokenizer_raw` | 0.0524 | 0.0089 | **0.6835** | **0.3201** | 0.0650 | 0.5654 / 0.6380 | 3.5586 | -1.9006 | -0.2009 |
| `cross_specimen` `bg_sub_residual` | **0.1093** | 0.0119 | 0.6283 | 0.2600 | **0.0685** | **0.7284** / **0.6388** | 2.7822 | -1.0851 | 0.1377 |
| `cross_specimen` `wiener_rtf_spec` | 0.0814 | 0.0126 | 0.5562 | 0.0561 | 0.0169 | 0.6299 / 0.4605 | 2.2107 | -0.4827 | 0.3580 |
| `cross_specimen` `wiener_rtf_impulse` | 0.0770 | **0.0145** | 0.5293 | 0.0475 | 0.0135 | 0.6353 / 0.3291 | 2.9737 | -1.2839 | -0.0262 |
| `cross_specimen` `wiener_rtf_hybrid` | 0.0885 | 0.0113 | 0.6658 | 0.2421 | 0.0541 | 0.6457 / 0.6119 | **2.2003** | **-0.4696** | **0.3627** |
| **`cross_condition` (18/6/57)** `current_tokenizer_raw` | 0.0567 | 0.0091 | **0.6991** | 0.2418 | 0.0454 | — / 0.7937 | 3.2850 | -1.6051 | -0.1045 |
| `cross_condition` `bg_sub_residual` | **0.1038** | 0.0125 | 0.6623 | **0.2561** | **0.0528** | — / 0.7744 | 2.4703 | -0.7475 | 0.3089 |
| `cross_condition` `wiener_rtf_hybrid` | 0.0846 | 0.0128 | 0.6763 | 0.2326 | 0.0490 | — / **0.7958** | **1.6159** | **+0.1211** | **0.6044** |

### 2.4. Kết luận Rút ra từ Gate 1 (Chưa cần viết 1 dòng model mới đã thấy rõ 4 sự thật)
1. **Đầu vào `current_tokenizer_raw` hiện tại làm rò rỉ 100% điều kiện đo**: `sensor = 99.77%`, `waveform = 100.00%`, và căn chỉnh cùng khuyết tật xuyên điều kiện gần như bằng 0 (`0.0225`, `cross_waveform = -0.0633`).
2. **Phép trừ nền cộng tính (`bg_sub_residual`) KHÔNG đủ cho đa dạng sóng**: dù giảm leakage còn 26–42%, căn chỉnh khuyết tật xuyên dạng sóng vẫn bằng `0.0226` vì đáp ứng đo là *tích chập* của kích thích và tán xạ.
3. **Khử phổ nền Wiener (`wiener_rtf_impulse` / `wiener_rtf_hybrid`) mở khóa vật lý xuyên điều kiện**: đưa `Same-Flaw Cos` từ `0.0225 -> 0.5898` (`cross_waveform` lên `0.628–0.667`), hạ leakage `wiener_rtf_impulse` xuống ngưỡng ngẫu nhiên (`23.9% / 37.8% / 32.2%`), tăng mạnh **Depth/Volume Sizing** (`wiener_rtf_spec` Depth MAE `0.1735 mm`, R² `+0.4028`, $\rho = 0.7157$; `wiener_rtf_hybrid` Volume $\rho = 0.7090$, `cross_condition` Diameter R² `-1.605 -> +0.121`, $\rho = 0.604$), và tăng **Unsup Maha ObjAP** (`0.0524 -> 0.0885`).
4. **Hạn chế quan trọng của Wiener RTF thuần (vì sao vẫn cần JEPA phi tuyến)**: `wiener_rtf_spec` và `wiener_rtf_impulse` đơn lẻ mất khả năng tách tuyến tính trực tiếp (`LP ObjAP` tụt xuống `0.048–0.056`) vì pha tán xạ phức có dấu phụ thuộc độ sâu/loại khuyết tật (đặc biệt trên `Rivet_v2`), và ở phép đo `cross_condition`, `operating_pod` tại ngưỡng truyền từ `val` bị tụt thấp (`0.032–0.125`) — khẳng định **Object AP / FROC** phải là thước đo chính và JEPA phải đóng vai trò **học biểu diễn phi tuyến không gian 25 điểm** kết hợp cả scattering RTF lẫn spatial energy contrast (`wiener_rtf_hybrid` / `wiener_rtf_impulse`).

---

## 3. Gate 2 — Đánh giá Rủi ro Kiến trúc JEPA V2 (Pre-Implementation Audit)

Mọi thay đổi bên dưới phải đặt sau cờ cấu hình **mặc định TẮT (`default OFF`)** để checkpoint `exp70`/`exp71a` nạp `strict=True`. Không triển khai đại trà; chỉ chạy **Micro-Ablation 5 epoch trên Source-Only (16 file `cross_specimen` & 24 file `cross_condition`)**.

### Option 1 — Physics-Canonicalized Tokenizer + Unified JEPA Hiện tại (Rủi ro thấp nhất, cô lập 1 biến)
- **Thiết kế**: Thêm nhánh `tokenizer_arch="wiener_rtf"` nhận cặp `(wiener_rtf_impulse(128) + wiener_rtf_spec(16) + local/global spatial energy contrasts)` vào `DualDomainTokenizer`, giữ nguyên toàn bộ `ContextEncoder` / `Predictor` / `normalized_probe_l1` / `scan_centered_vicreg` của `exp71a`.
- **Kiểm tra rủi ro trước khi train**:
  - `R2a` Mask Dependence: `y_bg` lấy từ 4 góc cố định toàn scan, **không** dùng giá trị target probes ẩn bên trong sao 25 điểm (sạch hơn `e_context`). Vẫn phải giữ `e_context` chỉ trên visible context hoặc loại bỏ phụ thuộc target ẩn khi `contiguous_masking=True`.
  - Cấm dùng `conv_avg`/`conv_max` toàn dải để không tái phát `FM36`.

### Option 2 — `c_A`-Deconditioned Encoder + `c_B` Predictor (Giải quyết Nghịch lý EMA–`c_B` nhưng vẫn Inference 1 file)
- **Thiết kế**: Khi pretrain và inference chỉ có 1 file $A$, vẫn có sẵn chữ ký phổ nền sạch $c_A$ trích từ 4 góc của chính file $A$ (`corner_median_ref_patch`, 0% nhãn).
  - Đưa `c_A` vào `ContextEncoder` ở dạng **điều biến nhân không bias cộng (`scale-only gating`: `h * (1 + 0.5 * tanh(W c_A))`)** để Encoder chủ động *khử* đặc trưng điều kiện $A$ trước khi xuất $z_{\text{phys}}$, còn Predictor vẫn nhận `c_B` để dự đoán điều kiện $B$.
- **Điểm chết phải phòng tránh (từ lịch sử `exp66` `c479683`, `FM8`, `FM17`)**:
  1. Tuyệt đối **không dùng** `two_stream_backbone` hay `pool_var_weight > 0` (nguyên nhân làm `exp66` phân kỳ ở ep 16).
  2. Tuyệt đối **không có bias cộng $\beta(c_A)$** để chặn đường tắt DC-needle (`FM8`).
  3. Bắt buộc qua bài test `c_A` swap trên scan hằng số (`R2d` spatial variance phải $= 0.0$) và kiểm tra `domain_leakage` giảm rõ rệt so với Option 1.

### Option 3 — Asymmetric / Factorized Target JEPA (Triệt tiêu Nghịch lý EMA–`c_B` về mặt Toán học)
- **Thiết kế**: Giữ `ContextEncoder(x_A) -> z_phys` không phụ thuộc `c_A`, tách mục tiêu thành 2 nhánh dự đoán:
  1. **Nhánh bất biến không gian**: `Predictor_inv(z_phys_ctx(A), pos_tgt) -> stopgrad(EMA(x_B))` **không dùng `c_B`** (ép `EMA(ContextEncoder)` chỉ giữ cấu trúc vật lý bất biến chung giữa $A$ và $B$).
  2. **Nhánh vật lý thuận phụ thuộc điều kiện**: Đầu phụ nhẹ `g_obs(z_phys_ctx(A), pos_tgt, c_B) -> R_obs(x_B)` dự đoán trực tiếp đặc trưng tán xạ quan sát của điều kiện $B$ trong không gian đầu vào (tách khỏi `EMA`). Nhờ vậy `c_B` giải quyết bài toán một–nhiều mà **không bao giờ ép `EMA(ContextEncoder)` phải mã hóa điều kiện $B$**.
- **Điểm chết phải phòng tránh (`FM21`, `FM22`)**:
  - Khống chế trọng số $\lambda_{\text{obs}} \le 0.25$ để tránh `FM21` gradient hijack; tuyệt đối **không cap VICReg** (`FM22`).

---

## 4. Bảng Tiêu chí KILL / PASS cho Micro-Ablation 5 Epoch (Source-Only 16 / 24 file)

Mọi ứng viên Option 1 / 2 / 3 phải vượt qua toàn bộ 3 cổng sau ở **epoch 5** (hoặc **epoch 15** cho Gate 2C) trước khi được phép chạy full 100 epoch / 3 seeds:

| Cổng | Chỉ số kiểm tra | Ngưỡng **KILL** (Dừng ngay, không chạy tiếp) | Ngưỡng **PASS** (Đạt điều kiện mở rộng) |
|---|---|---|---|
| **Gate 2A: Sập hạng & Đường tắt** (Epoch 5) | `effective_rank` (trên 64D), `val_sound_var`, `R2d` constant-scan var, `pred_loss` vs `val_auc` | `R_eff < 20D` OR `val_sound_var < 0.05` OR `R2d_var > 1e-4` OR (`pred_loss < 0.05` & `val_auc < 0.60`) | `R_eff >= 30D`, `val_sound_var >= 0.15`, `R2d_var < 1e-5`, gradient `spec_cond_proj` khác `None` |
| **Gate 2B: Bất biến Vật lý** (Task 1, Epoch 15) | `domain_leakage_loso` (Sensor / Waveform), `Same-Flaw Centered Cos` | `Waveform leakage > 0.85` OR `Same-Flaw Cos < 0.30` | Giảm leakage rõ rệt so với `current_tokenizer_raw` (`< 0.55`) VÀ `Same-Flaw Cos >= 0.55` |
| **Gate 2C: Hiệu năng True Zero-Shot** (Tasks 2–5, Epoch 15, `cross_specimen` 16-file) | `Unsup Maha ObjAP`, `LP ObjAP`, `LP MeanFROC`, `Size D Spearman` | Không vượt nổi baseline không-JEPA (`Unsup Maha ObjAP <= 0.0885` và `LP ObjAP <= 0.3201`) | Vượt **cả hai** `current_tokenizer_raw` và `wiener_rtf_hybrid` trên True Zero-Shot 16-file (`Unsup Maha ObjAP > 0.12`, `LP ObjAP > 0.35`, `Size D R² > 0.15` / `rho > 0.65`) |
