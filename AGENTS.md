# AGENTS.md — PECT-JEPA

- Trả lời tiếng Việt, gọn. Mọi khẳng định dẫn `file:line`.
- Một đường chạy duy nhất: restart `src/train.py`. Canonical `src/run_pipeline.py` đã xoá ở G0; `src/configs/pipeline.json` chỉ còn là hợp đồng số cho test. Báo cáo phải nêu đường chạy.

## Cách làm việc và tài liệu

- **Hội thoại trình bày đầy đủ**: phân tích, đề xuất, kết quả đo trình bày đủ trong hội thoại kèm dẫn chứng; không rút gọn thành vài câu với lý do "đã có trong file".
- **File `.md` chỉ cho thông tin dùng lại lâu dài, cần chính xác ở phiên sau**: `AGENTS.md`, quyết định đã chốt trong `PLAN.md`, hằng số/protocol, số liệu kèm driver tái lập. Không tạo file cho thông tin tạm thời/đang bàn.
- Quyết định chốt trong hội thoại thì sửa `PLAN.md`/`AGENTS.md` ngay cùng lượt và nêu rõ thay đổi. Số đo phải dẫn tới driver/JSON, không dẫn tới file `.md` tự tạo.

## Nguồn sự thật

- `PLAN.md` là nơi chốt quyết định. Quyết định mới: sửa `PLAN.md` trước, rồi mới sửa code. Không tạo package song song; rollback bằng git.

## Lean (hậu kiểm, không chặn code)

1. Lean dùng **sau** khi hành vi đã chốt; không viết spec trước khi code.
2. Phạm vi hợp lệ: tổ hợp/đếm, định nghĩa metric (AP/AUC/pooling), bất biến chuẩn hoá, identifiability của mô hình tuyến tính. Không chứng minh về kiến trúc.
3. Chứng minh hoàn chỉnh: `lake build` xanh, `proofs/Proofs/Axioms.lean` không in `sorryAx`.
4. Nối Lean với code bằng mirror test trong `tests/test_proof_contracts.py`: hằng số phải bằng hằng số code, hành vi phải khớp định lý được nêu tên. Thêm theorem vào danh sách enforced.
5. Theorem trụ trên tiền đề trong `proofs/PREMISES.md` bị bác hoặc chưa đo thì không được dẫn như bảo chứng; phải nêu trạng thái tiền đề.
6. Ý tưởng mới: tra `references/JEPA.md`, ghi paper và điều kiện áp dụng của nó.
7. Được gọi là "tốt hơn hiện tại" chỉ khi thắng baseline đã pin trên **cùng estimator** và cùng ngân sách dữ liệu, kèm đủ control ở `PLAN.md` mục 6.5.

## Gate

- Lean: `cd proofs; lake build; lake env lean Proofs/Axioms.lean`
- Fast (CPU, không dữ liệu): `python -m unittest discover -s tests -p "test_import_boundaries.py"`, `-p "test_proof_contracts.py"`, `-p "test_metric_differential.py"`, `-p "test_context_audit.py"`
- Audit: `python audit/lint_import_boundaries.py --root .`, `python audit/lint_doc_budget.py`, `python audit/lint_doc_links.py --repo-root .`, `python -m ruff check --no-cache src tests audit`

## Bất biến

- `src/configs/pipeline.json` và `tests/` là bất biến số. Thay hằng số phải sửa cả Lean, config và test trong cùng một thay đổi.
- Tầng import: `configs, utils < data < models, evaluation < downstream < pipeline` (`audit/lint_import_boundaries.py`); danh sách `BASELINE` chỉ được thu hẹp.
- Không thêm file `.md` trong `src/`. Tài liệu nghiên cứu để ở `references/`, trạng thái tiền đề ở `proofs/PREMISES.md`.
- Không commit artifact: `*.pt`, `*.zip`, `proofs/.lake/`, đầu ra trong `experiments/` và `results/` (driver trong `experiments/drivers/` là code, được commit).
- Thí nghiệm thăm dò để ở `experiments/drivers/`; chỉ giữ lại thay đổi thắng baseline theo mục 6 ở trên, phần còn lại không đưa vào canonical.
- CI đỏ: `gh run list -L 3`, rồi `gh run view <id> --log-failed`.
