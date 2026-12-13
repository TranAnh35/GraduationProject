# AGENTS.md — PECT-JEPA

- Trả lời tiếng Việt, gọn. Mọi khẳng định dẫn `file:line`.
- Hai đường chạy không trộn lẫn: canonical `src/run_pipeline.py` với `src/configs/pipeline.json` (JEPA đóng băng; pretraining tắt), và restart `src/train.py`. Báo cáo phải nêu đường chạy.

## Lean-first

1. Ý tưởng mới: tra `references/JEPA.md`, ghi paper và điều kiện áp dụng của nó.
2. Viết spec trong `proofs/Proofs/Foundation.lean` trước: toán tử mới là một thừa số của phép hợp pipeline hoặc một lớp predictor của bài toán nền; ghi hợp đồng, tiền đề chịu tải và bản suy giảm định lượng.
3. Chứng minh hoàn chỉnh: `lake build` xanh, `proofs/Proofs/Axioms.lean` không in `sorryAx`.
4. Nối Lean với code bằng mirror test trong `tests/test_proof_contracts.py`: hằng số phải bằng hằng số code, hành vi phải khớp định lý được nêu tên. Thêm theorem vào danh sách enforced.
5. Được gọi là "được Lean bảo chứng" chỉ khi: (3) và (4) đạt, và tiền đề tương ứng trong `proofs/PREMISES.md` có trạng thái đo là đạt. Tiền đề bị bác hoặc chưa đo phải nêu rõ khi trình bày.
6. Được gọi là "tốt hơn hiện tại" chỉ khi thí nghiệm thắng baseline đã pin trong `pipeline.json` trên protocol zero-shot, cùng ngân sách dữ liệu.

## Gate

- Lean: `cd proofs; lake build; lake env lean Proofs/Axioms.lean`
- Fast (CPU, không dữ liệu): `python -m unittest discover -s tests -p "test_import_boundaries.py"`, `-p "test_proof_contracts.py"`, `-p "test_metric_differential.py"`, `-p "test_context_audit.py"`
- Audit: `python audit/lint_import_boundaries.py --root .`, `python audit/lint_doc_budget.py`, `python audit/lint_doc_links.py --repo-root .`, `python -m ruff check --no-cache src tests audit`
- Verify: `python src/run_pipeline.py verify`

## Bất biến

- `src/configs/pipeline.json` và `tests/` là bất biến số. Thay hằng số phải sửa cả Lean, config và test trong cùng một thay đổi.
- Tầng import: `configs, utils < data < models, evaluation < downstream < pipeline` (`audit/lint_import_boundaries.py`); danh sách `BASELINE` chỉ được thu hẹp.
- Không thêm file `.md` trong `src/`. Tài liệu nghiên cứu để ở `references/`, trạng thái tiền đề ở `proofs/PREMISES.md`.
- Không commit artifact: `*.pt`, `*.zip`, `proofs/.lake/`, đầu ra trong `experiments/` và `results/` (driver trong `experiments/drivers/` là code, được commit).
- Thí nghiệm thăm dò để ở `experiments/drivers/`; chỉ giữ lại thay đổi thắng baseline theo mục 6 ở trên, phần còn lại không đưa vào canonical.
- CI đỏ: `gh run list -L 3`, rồi `gh run view <id> --log-failed`.
