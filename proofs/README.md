# PECT — chứng minh hình thức (Lean 4 + Mathlib)

Mục tiêu: loại các hướng JEPA bằng **định lý**, không bằng trực giác. Mỗi định lý nói về
một *lớp mô hình*, không nói về một mạng đã train. Vì vậy kết quả ở đây là điều kiện
cần/không thể, còn "SGD có học được không" vẫn là câu hỏi thực nghiệm.

```
lake build          # dựng toàn bộ
lake exe cache get  # một lần: tải olean dựng sẵn của Mathlib (~5 GB)
```

## Kết luận: hướng nào sống sót

Toán không xếp hạng được "hướng nào học tốt hơn" — đó là optimization/generalization. Toán chỉ
trả lời được: **input map của hướng nào làm mất thông tin vật lý nào**. Đó là một bộ lọc điều
kiện cần, và nó loại 3/4 hướng.

| Hướng | Input thực tế (đọc từ code) | Bị loại bởi | Kết luận |
|---|---|---|---|
| `cross_condition` | C-scan **PTP** — trục thời gian bị collapse | `cscan_indistinguishable` (định lý): tồn tại hai measurement lệch pha π/2 cho **cùng** input C-scan | **LOẠI**: mù pha; thêm `phase_ratio_invariant` ⇒ nếu dùng biên độ thì cũng không bất biến liftoff |
| `spatiotemporal_5x5` | **25 điểm lưới** × 128 mẫu thời gian | `masked_predictor_blind` + số học: 25 điểm cho 73,000 pixel; ô 67.5 px trong khi khuyết ∅10 px | **LOẠI**: khuyết chỉ chiếm 0.007% diện tích được đọc |
| `temporal_1d` | **1 pixel** × 500 mẫu, không ngữ cảnh không gian | `masked_predictor_blind` với `\|M\| = 1`: output tại mỗi pixel độc lập với mọi pixel khác | **LOẠI**: giữ được pha nhưng không mã hoá được cấu trúc không gian của khuyết |
| `spatiotomporal_3d` | 64 mẫu thời gian × lưới **30×30** (9 px/ô) | không bị loại | **SỐNG SÓT duy nhất** |

Điều kiện để 3D thực sự dùng được, cũng từ định lý: `phase_ratio_invariant` nói **pha** mới bất
biến liftoff, biên độ thì không. Nên 3D phải giữ thông tin pha/phổ, không được rút về PTP — nếu
không nó tái phạm đúng lỗi của `cross_condition`.

Giới hạn phải nói rõ: 30×30 trên 270 px = **9 px/ô**, còn khuyết ∅10 mm = **9 px đường kính**.
Nghĩa là mỗi ô đúng bằng một khuyết ⇒ nằm sát ngưỡng nhận biết, không có biên an toàn. Định lý
chỉ nói "không mất thông tin như ba hướng kia", **không** nói nó học được. Muốn vượt ngưỡng thì
phải tăng độ phân giải không gian, không phải đổi kiến trúc.

## Bảng định lý và giá trị thật của từng cái

| Định lý | Nội dung | Giá trị |
|---|---|---|
| `cscan_indistinguishable` | hai measurement khác pha ⇒ cùng input C-scan | **có nội dung** — đây là định lý loại `cross_condition` |
| `phase_ratio_invariant`, `norm_smul_pos`, `coeff_smul` | gain dương ⇒ pha bất biến, biên độ scale | **có nội dung** — loại mọi đặc trưng biên độ khi test cross-liftoff |
| `vicreg_condition_only_witness` | tồn tại nghiệm VICReg thoả sàn phương sai mà mù khuyết | **có nội dung** — giải thích Gate 2 (AUC 0.50, sensor decoding 0.92) |
| `masked_predictor_blind` | hàm của mask không thấy ngoài mask | đúng nhưng **nông** — là bổ đề, không phải kết quả |
| `exists_defect_free_mask` | tồn tại mask toàn ô không khuyết | đúng nhưng **nông** — hệ quả hình học của `masked_predictor_blind` |
| `lattice_blind` | hai đĩa 4.5 px không chạm điểm lưới 67.5 px | **tautology** — chỉ là thể hiện cụ thể của việc "model chỉ nhận 25 số". Giữ lại làm ví dụ, **không** dùng làm lý lẽ |
| `probe_separates` | hai transfer function khác nhau ⇒ có phiếm hàm tách | **yếu** — chỉ nói thông tin nằm trong (Re H, Im H) |
| `ptp_wave_eq`, `ptp_phase_blind` | envelope `[-A, A]` ⇒ PTP `= 2A` | bổ trợ cho `cscan_indistinguishable` |


## Hằng số dùng trong proof (đo từ `data/`, không giả định)

| Ký hiệu | Giá trị | Nguồn |
|---|---|---|
| `gridSpacing` | 67.5 px | lưới 5×5 trên trường 270 px |
| `defectRadius` | 4.5 px | khuyết ∅10 mm, 1.111 mm/px |
| `A`, `φ` | biên độ / pha | mô hình tuyến tính đã chốt: `X = g·A·cos(ωt+φ) + b` |
| nhiễu động khuyết | 3.2% residual, corr 0.999 | đo trên `TMR/Corrosion/Chirp/z1` |

## Điều các định lý này **không** nói

- Không nói mạng cụ thể nào sẽ hội tụ tới nghiệm nào; `vicreg_condition_only_witness` chỉ
  chỉ ra rằng nghiệm xấu **tồn tại và thoả ràng buộc**, không nói SGD sẽ chọn nó.
- Không có định lý nào về generalization error trên 81 scan.
- `lattice_blind` nói về lưới 5×5 như một *cảm biến*, không nói về kiến trúc mạng dùng
  thêm thông tin ngoài lưới.
- `probe_separates` chỉ nói *tồn tại* một phiếm hàm tuyến tính tách hai transfer function —
  nó **không** nói phiếm hàm đó biểu diễn được bằng mạng cụ thể nào. Đây là phát biểu yếu nhất
  trong bộ, và được giữ lại đúng vì nó chỉ khẳng định "thông tin nằm trong (Re H, Im H)".
- T5 phát biểu sàn phương sai qua `spreadVar` (phương sai 2 điểm) thay vì tổng bình phương trên
  batch, vì Mathlib bản này không có `Finset.sum_bool`; nội dung toán học không đổi: giá trị
  ±√γ cho phương sai đúng bằng γ.

## Trạng thái build

| Bước | Trạng thái |
|---|---|
| `lean-toolchain` + `lakefile.toml` | xong |
| `lake update` (Mathlib v4.36.0 + 7 dep) | xong |
| oleans Mathlib (5.96 GB, 113,503 file) | **copy từ `Research/Biomedicine/formal/mgdan`** (cùng toolchain, cùng rev `fc4f59e`) |
| `lake build Proofs` | **✔ 18258 jobs, build completed successfully** |
| `lake build Proofs.Axioms` | **9/9 định lý chỉ phụ thuộc `propext`, `Classical.choice`, `Quot.sound`** |

Vì sao phải copy: `lake exe cache get` không chạy được trong sandbox này. Mọi binary Lean **đã
biên dịch** mà spawn tiến trình con đều chết ở đây (`cache.exe --help` → `error code: 2`), do
initializer `leantarSysrootBin` gọi `lean --print-prefix`. Trong khi đó project Biomedicine đã
có sẵn Mathlib build đúng rev — nên chỉ cần chép `.lake/packages/*/.lake` sang. `lake build`
không hề rebuild Mathlib (đã kiểm chứng: chỉ biên dịch 3 file `Proofs/*`).

Kết quả kiểm tra axiom:

```
'PECT.ptp_wave_eq'                       depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.ptp_phase_blind'                   depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.probe_separates'                   depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.coeff_smul'                        depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.phase_ratio_invariant'             depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.norm_smul_pos'                     depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.lattice_blind'                     depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.vicreg_condition_only_witness'     depends on axioms: [propext, Classical.choice, Quot.sound]
'PECT.exists_defect_free_mask'           depends on axioms: [propext, Classical.choice, Quot.sound]
```


## Kiểm tra "không có sorry"

```lean
#print axioms PECT.ptp_phase_blind
#print axioms PECT.probe_separates
#print axioms PECT.phase_ratio_invariant
#print axioms PECT.lattice_blind
#print axioms PECT.vicreg_condition_only_witness
#print axioms PECT.exists_defect_free_mask
```
Mỗi dòng phải chỉ liệt kê `propext`, `Classical.choice`, `Quot.sound` — nếu thấy `sorryAx`
thì chứng minh đó chưa xong.
