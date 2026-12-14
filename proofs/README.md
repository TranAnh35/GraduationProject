# PECT — chứng minh hình thức (Lean 4 + Mathlib)

Chân lý duy nhất là `Proofs/*.lean` và `Proofs/Axioms.lean`. File này chỉ ghi cách dựng và cách
kiểm tra; kết luận chọn hướng nằm trong `Proofs/Ranking.lean` (phân biệt rõ contract legacy
và contract star-patch hiện tại ở §4). Trạng thái thực nghiệm của từng tiền đề chịu tải nằm ở
`PREMISES.md`, số đo thô ở `premise_measurements.json` (script: `proofs/measure_premises.py`).

## Dựng

```powershell
$env:PATH = "C:\Users\VoDanhDay\.elan\bin;$env:PATH"
cd proofs
lake build                          # toàn bộ 20 module trong Proofs.*; gồm WedgeBank
lake env lean Proofs/Axioms.lean    # in axiom của toàn bộ 251 định lý
```

`lake exe cache get` **không** chạy được trong sandbox Windows này: initializer
`leantarSysrootBin` spawn tiến trình con và bị chặn. Olean Mathlib `v4.36.0` phải chép từ
`Research/Biomedicine/formal/mgdan/.lake/packages`. `proofs/.lake/` bị gitignore, nên một clone
sạch **không** build được trước khi chép olean. Trên CI (`.github/workflows/gates.yml`, job
`lean`) lỗi spawn này không xảy ra: job tải Mathlib bằng `lake exe cache get` rồi build và đối
chiếu axiom audit.

## Kiểm tra "không có sorry"

`Proofs/Axioms.lean` in `#print axioms` cho **mọi** định lý của bản phát triển (251/251).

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
