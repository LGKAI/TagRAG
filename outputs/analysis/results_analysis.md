# Step 5.2 — Phân Tích Định Tính & Đối Chiếu Nguồn Trên Ngữ Liệu CV04 (6 Case Studies)

Tài liệu đối chiếu trực tiếp câu trả lời, ngữ cảnh truy xuất và văn bản nguồn trong [corpus_docs.jsonl](../../data/processed/corpus_docs.jsonl) (129 docs / 746 chunks chuẩn dóng hàng CV04) cùng tập mở rộng [outputs/extra/extra_eval_report.md](../extra/extra_eval_report.md).

---

## 1. Case Study 1 — `q_036` (`CROSS`, Group A): Ưu thế tổng hợp liên sách của TagRAG
- **Câu hỏi:** Xây dựng chuyên khảo về *Tam giáo đồng nguyên* ở Việt Nam có thể trích xuất và đối chiếu những lớp tư liệu gốc nào từ ba công trình trên?
- **Phiếu Judge (đảo vị trí A/B):** **Cả `Qwen2.5-14B` và `Aya-8B` đều đồng thuận tuyệt đối chọn `TagRAG Full` thắng `NaiveRAG`** ở cả hai chiều.
- **Đối chiếu ngữ cảnh:** `NaiveRAG` bị kẹt cục bộ trong **1 tài liệu duy nhất** (`VPO_02_doc_008`), thiếu hẳn chiều sâu Thiền học `VPO_03` và Nho học cổ điển `VPO_01`. Ngược lại, `TagRAG Full` kích hoạt chuỗi nhãn miền liên sách (L3 *TAM TỀ THỰC LỤC* → chuỗi cha Nho–Phật–Thiền thời trung đại), cho phép hệ thống tổ chức khung chuyên khảo bao quát cả ba bộ sách.

## 2. Case Study 2 — `q_061` (`VPO_01`, Group B): Mất chi tiết ở tóm tắt & Phục hồi 5/5 bằng `TagRAG-Hybrid`
- **Câu hỏi:** Quan điểm dùng khoan hòa với uy vũ và ví von miệng dân như dòng sông trong hai thiên truyện của Tả Khâu Minh ở đầu *Hán Văn Tinh Túy* (`Tử Sản` & `Thiệu Công`).
- **Kết quả Lớp 1:** `TagRAG Full` chỉ khớp **2/5** ý (`ROUGE-L 0.1075`); `NaiveRAG` khớp **4/5** (`0.1394`); **`TagRAG-Hybrid` khớp tuyệt đối 5/5 (100%, `ROUGE-L 0.1947`, `Sem 1`)**.
- **Nguyên nhân:** Bản tóm tắt L3 của `TagRAG Full` (*PHÉP TRỊ DÂN KHOAN VÀ MÃNH*) trừu tượng hóa câu chuyện thành khái niệm quản trị chung, bỏ rơi các hình ảnh ẩn dụ cụ thể (*lửa hừng/nước yếu*, *lấp miệng dân khó hơn lấp sông*). Khi `TagRAG-Hybrid` ghép trực tiếp 2 đoạn gốc `VPO_01_doc_001` và `VPO_01_doc_002` vào khung tóm tắt miền trong đúng ngân sách `3,200` tokens, toàn bộ 5/5 dữ kiện được khôi phục hoàn hảo.

## 3. Case Study 3 — `q_074` (`VPO_03`, Group B): Lỗi dấu OCR trên tên miền (`THƯỞNG SĨ NGỮ LỤC`) & NaiveRAG thắng tuyệt đối
- **Câu hỏi:** Thân thế, vai trò quân sự – ngoại giao và cấu trúc bộ *Thượng sĩ ngữ lục* của Trần Tung (Tuệ Trung Thượng Sĩ).
- **Phiếu Judge:** **Cả `Qwen2.5-14B` và `Aya-8B` đều đồng thuận chọn `NaiveRAG` thắng `TagRAG Full`** ở cả hai chiều (`Full` chỉ đạt `1/4` lex, `ROUGE-L 0.1440`).
- **Đối chiếu ngữ cảnh:** Nhãn miền L2 mục tiêu mà `TagRAG Full` truy xuất bị lỗi dấu thanh OCR ngay từ khâu xây đồ thị (**`THƯỞNG SĨ NGỮ LỤC`** thay vì *Thượng sĩ ngữ lục*) và tóm tắt miền bị loãng về khái quát văn học thế kỷ XI–XVIII. `NaiveRAG` truy xuất đúng hai văn bản tiểu sử/khảo đính (`VPO_03_doc_018`, `VPO_03_doc_045`), còn `TagRAG-Hybrid` đạt hiệu năng cao nhất ở Lớp 1 (**`ROUGE-L 0.2266`, `BERTScore 0.8541`, `2/4` lex, `2/4` sem**).

## 4. Case Study 4 — `q_082` (`CROSS`, Group B): Bẫy đơn sách của NaiveRAG (`0/4`) vs. TagRAG (`3/4`)
- **Câu hỏi:** Tổng hợp các tác giả tiếp sứ hoặc đi sứ Trung Hoa trong `VPO_02` và `VPO_03` (Ngô Chân Lưu, Phan Huy Ích, Phan Huy Chú, Mạc Đĩnh Chi...).
- **Kết quả Lớp 1:** `NaiveRAG` chỉ đạt **0/4** ý (`ROUGE-L 0.1019`) vì top chunks chỉ kéo từ `VPO_02` (`VPO_02_doc_007`, `VPO_02_doc_009`), bỏ sót toàn bộ mảng sứ thần thời Trần ở `VPO_03`. Cả **`TagRAG Full` (3/4)** lẫn **`TagRAG-Hybrid` (3/4, `ROUGE-L 0.1158`, `BERTScore 0.8418`)** đều nhắc đến hai bộ sách. Tuy nhiên, cả hai thiếu năm 1308. Mã `VPO_03` đóng góp số `03` nên vẫn qua ngưỡng khớp 1/2 số trong dữ kiện về Mạc Đĩnh Chi. Vì thế, 3/4 là số khớp từ khóa và cần kiểm tra lại bằng chứng trước khi kết luận đúng đủ.

## 5. Case Study 5 — `q_080` (`CROSS`, Group B): Hiệu quả của ngữ liệu chuẩn dóng hàng CV04
- **Câu hỏi:** Liên kết tư tưởng trị dân khoan–mãnh giữa `VPO_01` và các tác phẩm triều Trần trong `VPO_03`.
- **Kết quả:** Trên ngữ liệu chuẩn dóng hàng CV04, **`TagRAG Full` đạt 4/4 (100%) key facts (`BERTScore 0.8533`)** và thắng `NaiveRAG` (`3/4`) dưới giám khảo `Qwen2.5-14B`, cho thấy chất lượng dóng hàng bản in giúp cải thiện trực tiếp tính nhất quán thực thể khi trích xuất đồ thị.

## 6. Case Study 6 — `q_007` & Kiểm toán OCR-Merge (`VPO_01..03` + Mở rộng `VPO_04` `v3 → v4`)
- **Phát hiện từ nhật ký gộp nhãn `tagrag_v3` (`387` sự kiện / `178` quy tắc dấu thanh):**
  1. **Đảo chiều chuẩn hóa (First-seen inversion):** Do thuật toán chọn dạng xuất hiện đầu tiên làm nhãn chuẩn, nhiều cụm đúng bị gộp ngược vào dạng lỗi dấu OCR (`LỊCH SỬ THỜI TRUNG ĐẠI → LỊCH SỬ THỜI TRƯNG ĐẠI`: 33 lần; `TRẦN ANH TÔNG → TRẦN ẢNH TÔNG`: 10 lần; `PHẠM TÚ CHÂU → PHẠM TỨ CHÂU`: 9 lần).
  2. **Va chạm thực thể khác biệt:** `NGUYỄN DỮ` (tác giả *Truyền kỳ mạn lục*, thế kỷ XVI) bị gộp vào `NGUYỄN DU` (thế kỷ XVIII–XIX, 2 sự kiện).
- **Hiệu quả kiểm toán Context-Gated + Frequency-Guided ([ocr_merge_audit.md](ocr_merge_audit.md)):** Chặn **7/178** quy tắc va chạm (gồm `NGUYỄN DỮ → NGUYỄN DU`) và đề xuất đảo chiều **55/171** quy tắc (`109` sự kiện). Kiểm toán ngoại tuyến phát hiện 1/3 ca gộp nhầm, xử lý đúng 5/5 ca kiểm tra chiều chuẩn hóa.
- **Xác thực trên tập mở rộng sạch (`VPO_04` & `EXT_01`):** Khi cập nhật tăng dần **`v3 → v4`** thêm 91 chunks *Truyền kỳ mạn lục* (`VPO_04`), đồ thị đạt tỷ lệ tái sử dụng **`96.53%`** (`4,513/4,675` miền không cần tóm tắt lại), phát sinh **`0`** va chạm `Nguyễn Dữ / Nguyễn Du` mới, và trên văn bản sạch không nhiễu OCR này, **`TagRAG-Hybrid` thắng cả `TagRAG Full` (`62.50%`) lẫn `NaiveRAG` (`56.25%`)** dưới `Qwen2.5-14B`. Mỗi tập mở rộng chỉ có 8 câu. Ảnh hưởng của chú giải và nhiễu OCR cần được kiểm tra trên cùng bộ câu hỏi với và không có phần chú giải.
