# AGENTS.md — PECT-JEPA

- Trả lời tiếng Việt, gọn. Mọi khẳng định dẫn `file:line`.
- Một đường chạy duy nhất: `python -m src.train`. Báo cáo phải nêu đường chạy.

## Cấu trúc tài liệu

- `PLAN.md` — index + "Trạng thái hiện tại" (quyết định còn sống).
- `docs/DESIGN.md` — mục tiêu, quyết định thiết kế, kiến trúc, loss, chấm điểm.
- `docs/PROTOCOL.md` — split/pair/val, gate G0–G3, rủi ro, câu hỏi mở.
- `docs/JOURNAL.md` — nhật ký thực nghiệm; mục bị thay thế đánh dấu **[THAY THẾ]**.
- `proofs/PREMISES.md` — trạng thái tiền đề của chứng minh Lean.
- `proofs/README.md` — phạm vi Lean hiện hành.

## Cách làm việc và tài liệu

- **Hội thoại trình bày đầy đủ**: phân tích, đề xuất, kết quả đo trình bày đủ trong hội thoại kèm dẫn chứng; không rút gọn thành vài câu với lý do "đã có trong file".
- **File `.md` chỉ cho thông tin dùng lại lâu dài, cần chính xác ở phiên sau**. Không tạo file cho thông tin tạm thời/đang bàn. Tài liệu nghiên cứu để ở `references/`.
- Quyết định chốt trong hội thoại thì sửa `docs/DESIGN.md`/`docs/PROTOCOL.md`/`PLAN.md` ngay cùng lượt và nêu rõ thay đổi. Số đo phải dẫn tới driver/JSON; driver đã xoá thì ghi rõ commit chứa nó (`388ee83` cho đợt cắt tỉa 2026-12-17).

## Nguồn sự thật

- `docs/` + `PLAN.md` là nơi chốt quyết định. Quyết định mới: sửa tài liệu trước, rồi mới sửa code. Không tạo package song song; rollback bằng git.

## Lean (hậu kiểm, không chặn code)

Phạm vi đang được xây dựng lại — xem `proofs/README.md`. Nguyên tắc giữ nguyên:

1. Lean dùng **sau** khi hành vi đã chốt; không viết spec trước khi code.
2. Phạm vi hợp lệ: tổ hợp/đếm, định nghĩa metric (AP/AUC/pooling), bất biến chuẩn hoá, identifiability của mô hình tuyến tính. Không chứng minh về kiến trúc.
3. Chứng minh hoàn chỉnh: `cd proofs; lake build` xanh, không in `sorryAx`.
4. Nối Lean với code bằng mirror test trong `tests/`: hằng số phải bằng hằng số code, hành vi phải khớp định lý được nêu tên.
5. Theorem trụ trên tiền đề trong `proofs/PREMISES.md` bị bác hoặc chưa đo thì không được dẫn như bảo chứng; phải nêu trạng thái tiền đề.
6. Ý tưởng mới: tra `references/JEPA.md`, ghi paper và điều kiện áp dụng của nó.
7. Được gọi là "tốt hơn hiện tại" chỉ khi thắng baseline đã pin trên **cùng estimator** và cùng ngân sách dữ liệu, kèm đủ control ở `docs/DESIGN.md` mục 6.4.

## Gate

- Lean: `cd proofs; lake build; lake env lean Proofs/Axioms.lean`
- Fast (không dữ liệu, không torch): `python -m unittest discover -s tests -p "test_import_boundaries.py"`, `-p "test_metric_differential.py"`, `-p "test_split_protocol.py"`
- Audit: `python audit/lint_import_boundaries.py --root .`, `python audit/lint_doc_links.py --repo-root .`, `python -m ruff check --no-cache src tests audit`
- Có torch + `data/` (env `ndt`): thêm `test_g1_core.py`, `test_train_cli_contract.py`, `test_full_pairing_dataset.py`

## Bất biến

- `src/configs/config.py` và `tests/` là bất biến số. Thay hằng số phải sửa cả Lean (khi theorem tương ứng còn tồn tại), config và test trong cùng một thay đổi.
- Tầng import: `configs, utils < data < models, evaluation < downstream < pipeline` (`audit/lint_import_boundaries.py`); danh sách `BASELINE` chỉ được thu hẹp.
- Không thêm file `.md` trong `src/`.
- Không commit artifact: `*.pt`, `*.zip`, `proofs/.lake/`, đầu ra trong `experiments/` và `results/` (driver trong `experiments/drivers/` là code, được commit — hiện thư mục này đang trống sau cắt tỉa).
- CI đỏ: `gh run list -L 3`, rồi `gh run view <id> --log-failed`.
