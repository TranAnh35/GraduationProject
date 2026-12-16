# PECT — chứng minh hình thức (Lean 4 + Mathlib)

Chân lý duy nhất là `Proofs/*.lean` và `Proofs/Axioms.lean`. File này chỉ ghi cách dựng, cách
kiểm tra, và **phạm vi hiện hành sau khi xây dựng lại 2026-12-17**. Trạng thái thực nghiệm của
từng tiền đề chịu tải nằm ở `PREMISES.md`, số đo thô ở `premise_measurements.json` (script:
`proofs/measure_premises.py`).

## Phạm vi sau tái cấu trúc (2026-12-17)

Nguyên tắc: Lean hậu kiểm cho **hợp đồng sống** — tổ hợp/đếm, bất biến chuẩn hoá, định danh
của bài toán dự đoán, hình học che phủ — chứ không spec lại implementation đã chết.

**Giữ (17 module):** `Foundation` (phương trình nền + pipeline hợp), `Setup` (đếm/đo lường),
`Normalization` (chuẩn hoá per-scan xoá biên độ), `Geometry` (che phủ không gian, contract
star-patch hiện tại ở §5), `Objective` (minimiser/residual/variance floor + bản ε-robust),
`Downstream` (metric), `ConditionLattice` (split/pair strata/finite difference — khớp
`split_by_k`/`build_pairs` hiện hành), `PredictorClasses` (blind vs conditioned),
`BlockContracts`, `OperatorSpecs`, `OptimizationDynamics`, `LossGuarantees` (normalized-L1),
`SpatialContrast`, `DataProcessing`, `PipelineSpec`, `Identifiability`, `WedgeBank`.

**Đã xoá:** `Ranking` (so sánh 4 contract input legacy — phần sống đã nằm ở `Geometry` §5),
`OptimizerSpecs` (đóng form Adam/momentum — toán generic, không premise nào phụ thuộc),
`FourierShift` + `TimeAlignment` (máy móc shift/DFT của nhánh phổ tokenizer đã xoá),
mục SIGReg trong `LossGuarantees` (regularizer đã xoá khỏi code). Tất cả khôi phục được từ
commit `388ee83`.

**Còn nợ tài liệu:** `BlockContracts`/`PipelineSpec` còn mô tả một phần operator của
tokenizer cũ (z-score + anchors); `PipelineSpec.lean` đầu file đã đánh dấu phần retired.
`Setup.grid_card = 90300` lệch 1 điểm so với 90299 stream thật (P6, không ảnh hưởng bất đẳng
thức). Mirror test `tests/test_proof_contracts.py` đã xoá cùng đợt cắt tỉa — hằng số
`grid_stride`/`star_radii` hiện chỉ được pin bởi `tests/test_g1_core.py`; khôi phục mirror
cho các hằng số còn lại là việc tiếp theo của lớp Lean.

## Dựng

```powershell
$env:PATH = "C:\Users\VoDanhDay\.elan\bin;$env:PATH"
cd proofs
lake build                          # toàn bộ module trong Proofs.*
lake env lean Proofs/Axioms.lean    # in axiom của toàn bộ định lý (229)
```

`lake exe cache get` **không** chạy được trong sandbox Windows này: initializer
`leantarSysrootBin` spawn tiến trình con và bị chặn. Olean Mathlib `v4.36.0` phải chép từ
`Research/Biomedicine/formal/mgdan/.lake/packages`. `proofs/.lake/` bị gitignore, nên một clone
sạch **không** build được trước khi chép olean. Trên CI (`.github/workflows/gates.yml`, job
`lean`) lỗi spawn này không xảy ra: job tải Mathlib bằng `lake exe cache get` rồi build và đối
chiếu axiom audit.

## Kiểm tra "không có sorry"

`Proofs/Axioms.lean` in `#print axioms` cho **mọi** định lý của bản phát triển (229/229).

## Cấu trúc

`Proofs/Foundation.lean` là điểm vào: một phương trình nền `obs = N(c) + S(p) + I(c,p)`, bài toán biến phân JEPA, và pipeline thành một phép hợp `readout ∘ encode ∘ tokenize ∘ load` với các luật bảo toàn tách biệt qua từng tầng. Các module còn lại là thể hiện cụ thể của các toán tử trong lõi (spec theo code) hoặc phân tích một hệ quả của phương trình nền. Muốn kiểm tra một thay đổi kiến trúc (thêm/bớt module, đổi luồng), phát biểu nó như thay một thừa số của phép hợp hoặc một lớp predictor trong bài toán nền rồi áp các luật tách biệt/phạm vi tối ưu — không viết module rời mới.
Axiom hợp lệ chỉ được là `propext`, `Classical.choice`, `Quot.sound`; xuất hiện `sorryAx` nghĩa
là chứng minh chưa xong. Job `lean` trên CI fail khi có `sorryAx` hoặc số dòng audit giảm.

## Điều các định lý KHÔNG nói

- Không nói mạng nào sẽ hội tụ tới nghiệm nào — đó là câu hỏi thực nghiệm.
- Không có phát biểu nào về generalization trên 81 scan.
- Các kết luận định lượng (minimiser, residual, variance floor) có điều kiện trên các tiền đề
  được ledger ở `PREMISES.md`; bản ε-robust trong `Objective.lean` và `PipelineSpec.lean` cho
  biết mức suy giảm khi tiền đề đúng xấp xỉ.
