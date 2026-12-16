# JEPA literature — thu thập phục vụ PECT-JEPA

Mỗi mục ghi: ý tưởng cốt lõi, điều kiện để áp dụng, điểm phải kiểm chứng lại trên PECT trước khi dùng. Mọi ý tưởng lấy từ đây phải qua quy trình Lean **hậu kiểm** trong `AGENTS.md` (chứng minh sau khi hành vi đã chốt), không phải Lean-first.

## Nền tảng

- LeCun (2022), *A Path to Autonomous Machine Intelligence* (technical report). JEPA = học world model trong latent space, tránh sinh dữ liệu ở mức chi tiết không dự đoán được. Hệ quả cho PECT: mục tiêu là latent của đáp ứng condition-invariant, không phải tái tạo waveform.
- Assran et al. (2023), *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA, ICCV 2023), arXiv:2301.08243. Dự đoán latent của target blocks từ một context block phân bố không gian; masking scale lớn và context thông tin là thiết kế lõi. Điều kiện: encoder dùng chung context/target qua EMA teacher.
- Bardes et al. (2024), *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA), arXiv:2404.08471. Chỉ dùng feature prediction, không pretrained encoder, không text, không negative, không reconstruction. Downstream dùng frozen backbone + probe nhẹ đứng được như bằng chứng representation tự nó mang thông tin.
- Assran et al. (2025), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, arXiv:2506.09985. Pretrain action-free quy mô lớn, rồi post-train world model có điều kiện hành động bằng rất ít dữ liệu tương tác. Bài học: tách "hiểu thế giới" (pretrain) khỏi "điều khiển" (post-train ngắn, có điều kiện).
- Mur-Labadia et al. (2026), *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*, arXiv:2603.14482. Dense predictive loss (cả token thấy và token bị mask đều đóng góp tín hiệu), deep self-supervision trên nhiều lớp encoder trung gian, tokenizer đa phương thức. Bài học trực tiếp cho PECT: readout dày đặc rẻ hơn là vá ở downstream.

## Chống collapse và mục tiêu latent

- Grill et al. (2020), *Bootstrap Your Own Latent* (BYOL), arXiv:2006.07733. Online network dự đoán target network (EMA, stop-gradient), không cần negative. Nền của EMA teacher + predictor bất đối xứng.
- Baevski et al. (2022), *data2vec*, arXiv:2202.03555. Tự-distillation: masked view dự đoán latent ngữ cảnh hoá của full input từ teacher EMA. Khác I-JEPA ở chỗ target là toàn cục, không phải block riêng.
- Bardes, Ponce & LeCun (2022), *VICReg: Variance-Invariance-Covariance Regularization* (ICLR 2022), arXiv:2105.04906. Ba số hạng tường minh thay cho mánh kiến trúc chống collapse: variance hinge theo từng chiều, invariance MSE, covariance decorrelation.
- Mo & Tong (2024), *Connecting JEPA with Contrastive SSL* (C-JEPA), arXiv:2410.19560. Chỉ ra EMA của I-JEPA không đủ ngăn collapse toàn phần; ghép VICReg vào JEPA ổn định huấn luyện và cải thiện linear probe. Điều kiện kiểm chứng trên PECT: collapse từng chiều latent (hiệu lực rank) phải được đo, không mặc định.
- Balestriero & LeCun (2025), *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, arXiv:2511.08544. Thay toàn bộ heuristic (EMA teacher, stop-gradient, scheduler) bằng **SIGReg** — ép embedding về Gaussian đẳng hướng bằng một thống kê sketched; chỉ còn 1 siêu tham số, ~50 dòng code. Điều kiện để áp dụng cho PECT: cần kiểm tra (a) phân phối latent hiện tại có gần Gaussian không, (b) alignment và regularizer có xung đột ở chiều tín hiệu 0.5% không. Không được mặc định SIGReg thay được VICReg trên dữ liệu này.
- Kappiyath, Zhu & Yin (2026), *Mitigating Feature Suppression in JEPA through Temporal Discrimination and Difficulty Prediction*, arXiv:2612.16728. JEPA **ưu tiên feature dễ dự đoán và đàn áp phần còn lại**; đề xuất auxiliary classifier lấy target từ chính alignment error của mô hình (CARE) để giữ feature yếu. Đây là tên gọi chính xác cho lỗi của PECT: nuisance 99.5% đàn áp defect 0.5%. Điều kiện: phải đo được "feature yếu" trước khi thêm loss.
- Reddy (2026), *QuadGlyph-JEPA: Matched Pretraining Controls, and an Empirical Test of Target Alignment*, arXiv:2612.16795. Kết quả **âm, đăng ký trước**: trên dữ liệu SNR thấp, JEPA alignment không thắng **target hằng (training mean)**, và arm shuffled-target còn tốt hơn aligned. Bài học bắt buộc cho PECT: mọi arm JEPA phải có đối chứng "constant target" và "shuffled target", nếu không thì không kết luận được gì.
- Crespo-Aguirre et al. (2026), *Decoding JEPAs in Ultrasound Imaging* (DecJEPA), arXiv:2612.18609. JEPA bỏ qua chi tiết không gian mức thấp; ghép latent prediction với pixel reconstruction giúp chịu được artifact thu nhận. Điều kiện cho PECT: defect là thay đổi biên độ mức thấp, nên cần đo riêng xem latent có giữ được nó không trước khi thêm nhánh reconstruction.
- Klindt, LeCun & Balestriero (2026), *When Does LeJEPA Learn a World Model?*, arXiv:2605.26379. Alignment + Gaussian regularisation (SIGReg) khôi phục tuyến tính latent thật của thế giới, với điều kiện chuyển đổi cộng tính + nhiễu cộng và latent phân phối Gaussian là duy nhất cho bảo chứng. Điều kiện cho PECT chưa đạt hai điểm: tương tác condition×specimen không nhỏ ở mức đáp ứng defect, phân phối latent chưa đo.
- Das & Chaudhari (2026), *LeJEPA Features Are Not Isotropic, and Should Not Be*, arXiv:2611.31216. Mau SIGReg thực tế yếu và mục tiêu isotropic Gaussian xung đột với alignment; đề xuất PolarReg chỉ ép biên độ/hướng. Bài học: trước khi bật SIGReg phải đo tính đẳng hướng của latent hiện tại.

## Downstream và dense prediction

- Oquab et al. (2024), *DINOv2*, arXiv:2304.07193. Frozen features dùng cho cả task toàn cục lẫn pixel-level (segmentation, depth) bằng probe nhẹ; chất lượng dữ liệu curated quan trọng không kém thuật toán. Bài học cho PECT: đánh giá encoder bằng probe theo từng nhóm task, không gộp một con số.
- Kim et al. (2024), *Mask-JEPA*, arXiv:2407.10733. Dùng transformer decoder làm predictor để huấn luyện đồng thời pixel decoder cho segmentation toàn cục. Bài học: nếu downstream chính là segmentation/detection, predictor và readout phải được thiết kế cùng nhau ngay từ pretraining, không vá sau.

## Cách dùng thư mục này

1. Trước ý tưởng mới: tìm mục liên quan tại đây, ghi rõ paper + điều kiện của paper.
2. Kiểm tra điều kiện đó trên dữ liệu 81 scan (đo trực tiếp, ghi vào `proofs/PREMISES.md` nếu liên quan Lean).
3. Chỉ khi điều kiện đạt và ablation thắng baseline đã pin mới đưa vào code canonical.
