# CV04 · Sáu trường hợp đối chiếu nguồn

Các ví dụ dưới đây minh họa sự khác nhau giữa [lựa chọn của giám khảo](../evaluation/eval_report.md), [độ phủ từ khóa](quantitative.md) và nội dung [văn bản gốc](../../data/processed/corpus_docs.jsonl). Mã câu liên kết với [bộ câu hỏi](../../data/eval/eval_questions.jsonl).

## 1. Tổng hợp liên sách · q_036

Câu hỏi về Tam giáo đồng nguyên cần tư liệu từ cả ba sách. Các đoạn của NaiveRAG tập trung trong `VPO_02_doc_008`. Full truy xuất thêm các miền liên quan đến Nho giáo và Thiền học. Qwen2.5 và Aya cùng chọn Full ở cả hai thứ tự trả lời. Đây là một trường hợp chuỗi nhãn giúp mở rộng phạm vi tư liệu.

## 2. Chi tiết bị bỏ qua khi tóm tắt · q_061

Câu hỏi yêu cầu đối chiếu hai thiên truyện về phép trị dân. Full khớp 2/5 cụm từ khóa, NaiveRAG 4/5 và Hybrid 5/5. Tóm tắt của Full nêu nguyên tắc trị dân nhưng thiếu những hình ảnh cụ thể như lửa và nước. Hai đoạn từ `VPO_01_doc_001` và `VPO_01_doc_002` bổ sung chi tiết cho Hybrid. Khi chuyển sang [sinh hai lượt](../stage5_evidence/README.md), câu trả lời lại thiếu tên Chu Lệ Vương.

## 3. Biến thể dấu thanh · q_074

Nhãn đồ thị ghi “Thưởng sĩ ngữ lục” thay vì “Thượng sĩ ngữ lục”. Từ dữ liệu đã xử lý, chưa xác định được lỗi xuất hiện ở bước nào. NaiveRAG truy xuất hai tài liệu tiểu sử và khảo đính (`VPO_03_doc_018` và `VPO_03_doc_045`). Cả hai giám khảo đều chọn NaiveRAG trước Full ở hai thứ tự. Hybrid nhắc đến 49 bài thơ và các năm in nhưng thiếu vai trò của người biên tập.

## 4. Mã sách gây khớp nhầm · q_082

NaiveRAG chỉ lấy đoạn từ VPO_02, bỏ sót sứ thần thời Trần trong VPO_03. Full và Hybrid cùng đạt 3/4 cụm từ khóa, dù đều thiếu Mạc Đĩnh Chi và năm 1308. Chữ số 03 trong mã sách đã đủ để vượt qua một phần điều kiện về số. [Strict KFR](kfr_strict/README.md) loại mã sách và yêu cầu năm đi cùng chủ thể.

## 5. So sánh quan niệm trị dân · q_080

Để liên hệ phép trị dân khoan và mãnh với các tác phẩm thời Trần cần đọc VPO_01 và VPO_03. Full đạt 4/4 cụm từ khóa, NaiveRAG đạt 3/4. Qwen2.5 chọn Full. Các hệ thống dùng chung dữ liệu, nên ví dụ này không đo riêng tác động của khâu dóng hàng.

## 6. Gộp nhãn tác giả · q_007

Khi bỏ dấu, Nguyễn Dữ và Nguyễn Du có cùng dạng chữ. Nhật ký ghi nhận việc gộp hai tác giả này. Cách lấy dạng xuất hiện đầu tiên làm chuẩn còn có thể thay một tên đúng bằng lỗi chính tả. [Kiểm tra ngoại tuyến](ocr_merge_audit.md) chặn 7 trong 178 quy tắc và đảo chiều 55 trong 171 quy tắc còn lại. Trong các lỗi đã biết, cách kiểm tra này phát hiện một trong ba trường hợp gộp nhầm và sửa cả năm trường hợp đảo chiều.
