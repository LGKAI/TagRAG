# Báo Cáo Bộ Câu Hỏi Đánh Giá TagRAG (`data/eval/questions.jsonl`)

## 1. Tổng quan & Cấu trúc Tập Dữ Liệu

Bộ câu hỏi đánh giá gồm **84 câu hỏi tiếng Việt** được sinh và kiểm chứng tự động qua [build_eval_dataset.py](file:///Users/khoa/study/nam_3_ky_1/nlp/LAB/lab_cki/src/build_eval_dataset.py), chia làm 2 nhóm bám sát [Experiment_Plan.md](file:///Users/khoa/study/nam_3_ky_1/nlp/LAB/lab_cki/docs/Experiment_Plan.md) và Appendix C của bài báo TagRAG:

| Nhóm | Số câu | Mục tiêu & Thước đo | Trường dữ liệu bổ sung |
| :--- | ---: | :--- | :--- |
| **Group A (`q_001`–`q_060`)** | **60** | Global QFS QA: chấm cặp đôi *LLM-as-a-Judge* (4 tiêu chí, bắt buộc đảo vị trí A/B) | `user_persona`, `task` (5 × 4 × 3), `source_doc_ids` |
| **Group B (`q_061`–`q_084`)** | **24** | Grounded Multi-fact QA: tính `ROUGE-L`, `BERTScore`, `Key-Fact Recall` + *LLM-as-a-Judge* | `reference_answer` (194–220 từ), `key_facts` (4–5 ý/câu, tổng 99 ý), `source_doc_ids` |
| **Tổng cộng** | **84** | Đánh giá toàn diện cả mức độ bao quát toàn cục lẫn độ chính xác dữ kiện | 100% đối chứng trên [corpus_docs.jsonl](file:///Users/khoa/study/nam_3_ky_1/nlp/LAB/lab_cki/data/processed/corpus_docs.jsonl) |

---

## 2. Phân Bố Theo Phạm Vi Sách & Thí Nghiệm Incremental

| `scope` | Group A | Group B | Tổng | Vai trò đánh giá |
| :--- | ---: | ---: | ---: | :--- |
| `VPO_01` (*Hán Văn Tinh Túy*) | 12 | 6 | **18** | Kiểm thử đồ thị vòng `v1` (`artifacts/tagrag_v1/`) và `v3` |
| `VPO_02` (*Thể Loại Từ Việt Nam Thời Trung Đại*) | 15 | 6 | **21** | Cùng `VPO_01` tạo thành tập **39 câu** đánh giá vòng `v2` (`artifacts/tagrag_v2/`) |
| `VPO_03` (*Thơ Văn Lý – Trần Tập II, Quyển Thượng*) | 15 | 6 | **21** | Đánh giá đồ thị hoàn chỉnh `v3` + kiểm tra kháng nhiễu OCR |
| `CROSS` (Liên sách 2–3 tác phẩm) | 18 | 6 | **24** | Phép thử tổng hợp tri thức liên văn bản (ưu thế cốt lõi của TagRAG so với NaiveRAG) |
| **Tổng cộng** | **60** | **24** | **84** | Phủ đều đơn sách và đa sách |

---

## 3. Ma Trận Persona × Task (Group A — 5 × 4 × 3 = 60 câu)

Mỗi giao điểm `(Persona, Task)` có đúng **3 câu hỏi** phân bố cân bằng giữa đơn sách và liên sách:

| Đối tượng người dùng (`user_persona`) | Tác vụ 1: Tư tưởng & Chủ đề | Tác vụ 2: Thể loại & Thi pháp | Tác vụ 3: Lịch sử & Tác gia | Tác vụ 4: Giảng dạy & Khảo cứu | Tổng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Nhà nghiên cứu văn học trung đại Việt Nam | 3 | 3 | 3 | 3 | **12** |
| 2. Giảng viên giảng dạy văn học Hán–Nôm bậc đại học | 3 | 3 | 3 | 3 | **12** |
| 3. Học giả nghiên cứu lịch sử tư tưởng Nho–Phật–Đạo Đông Á | 3 | 3 | 3 | 3 | **12** |
| 4. Biên tập viên chuyên khảo & dịch giả văn bản cổ | 3 | 3 | 3 | 3 | **12** |
| 5. Sinh viên cao học viết luận văn về thể loại và thi pháp cổ điển | 3 | 3 | 3 | 3 | **12** |
| **Tổng cộng** | **15** | **15** | **15** | **15** | **60** |

---

## 4. Kết Quả Kiểm Chứng Tự Động (`--verify`)

Chạy `python3 src/build_eval_dataset.py --verify` đạt **PASS (0 lỗi, 0 cảnh báo)**:
- **Độ đa dạng câu hỏi:** Jaccard similarity tối đa giữa mọi cặp câu hỏi trong toàn bộ 84 câu là **`0.3800`** (thấp hơn nhiều ngưỡng trùng lặp `0.55`).
- **Độ phủ & đối chứng văn bản gốc:** 100% trường `source_doc_ids` tồn tại hợp lệ trong `corpus_docs.jsonl`; 100% câu `CROSS` (24/24) liên kết từ 2 đến 3 đầu sách khác nhau.
- **Kiểm chứng Group B:** Độ dài `reference_answer` đạt **194–220 từ** (trung bình **205.2 từ**); tổng cộng **99 `key_facts`** nguyên tử (4–5 ý/câu); 100% mốc niên đại và từ khóa nội dung đối khớp trực tiếp trên văn bản nguồn sau tiền xử lý.
- **Không rò rỉ thuật ngữ phương pháp:** 0 câu hỏi chứa các từ khóa nội bộ của TagRAG (`domain tag`, `object tag`, `DAG`, `knowledge fusion`).

---

## 5. Giao Thức Chấm Điểm Open-Weights LLM-as-a-Judge (Bước 4)

Để đảm bảo tính khách quan (tránh dùng `Qwen/Qwen3-4B` tự chấm mình) và chạy hoàn toàn bằng mô hình mở trên Kaggle `GPU T4 x2` không cần API trả phí:
- **Backbone sinh câu trả lời chung (TagRAG + Ablations + Baselines):** `Qwen/Qwen3-4B` (`enable_thinking=false`) + `BAAI/bge-m3`.
- **Cặp 2 Judge Models open-weights (khác họ & tham số lớn hơn backbone):**
  1. **Judge 1:** `Qwen/Qwen2.5-14B-Instruct-AWQ` (14B INT4 AWQ, Apache 2.0, ungated).
  2. **Judge 2:** `Orion-zhen/aya-expanse-8b-AWQ` (Cohere Aya Expanse 8B INT4 AWQ, họ mô hình độc lập, tối ưu 23 ngôn ngữ gồm tiếng Việt, ungated; phương án dự phòng nếu cần: `casperhansen/mistral-nemo-instruct-2407-awq`).
- **Chống thiên lệch vị trí:** Mọi cặp so sánh `(Method A vs Method B)` đều bắt buộc chạy đủ 2 chiều **xuôi (A|B)** và **ngược (B|A)** ở `temperature=0.0` qua 4 tiêu chí (*Comprehensiveness, Diversity, Empowerment, Overall Winner*) kèm báo cáo tỷ lệ đồng thuận giữa 2 Judge (*inter-judge agreement*).
