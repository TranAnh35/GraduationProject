# PECT — chứng minh hình thức (Lean 4 + Mathlib)

Chân lý duy nhất là `Proofs/*.lean` và `Proofs/Axioms.lean`. File này chỉ ghi cách dựng trong
sandbox này và cách kiểm tra; **không** mô tả lại hay xếp hạng định lý — mọi phát biểu nằm
trong `.lean`, kết luận chọn hướng ở `Proofs/Ranking.lean` (`only_cross_condition_admissible`).

## Dựng

```powershell
$env:PATH = "C:\Users\VoDanhDay\.elan\bin;$env:PATH"
cd proofs
lake build                          # 8 file .lean
lake env lean Proofs/Axioms.lean    # in axiom của 46 định lý trọng tâm
```

`lake exe cache get` **không** chạy được trong sandbox: initializer `leantarSysrootBin` spawn
tiến trình con và bị chặn. Olean Mathlib `v4.36.0` phải chép từ
`Research/Biomedicine/formal/mgdan/.lake/packages`. `proofs/.lake/` bị gitignore, nên một clone
sạch **không** build được trước khi chép olean.

## Kiểm tra "không có sorry"

`Proofs/Axioms.lean` in `#print axioms` cho từng định lý. Axiom hợp lệ chỉ được là
`propext`, `Classical.choice`, `Quot.sound`; xuất hiện `sorryAx` nghĩa là chứng minh chưa xong.

## Điều các định lý KHÔNG nói

- Không nói mạng nào sẽ hội tụ tới nghiệm nào — đó là câu hỏi thực nghiệm.
- Không có phát biểu nào về generalization trên 81 scan.
