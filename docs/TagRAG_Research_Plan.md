# Kế hoạch nghiên cứu TagRAG trên ngữ liệu Hán–Việt

Cập nhật ngày 15/12/2026 · Nhóm Khoa, Hiếu, Kin và Khánh

**Step 1–4 đã hoàn tất. Khánh phụ trách toàn bộ Step 5.** Thực hiện lần lượt từng mục 5.1–5.5 và đánh dấu khi đã kiểm tra đầu ra. Việc tiếp theo là lập bảng phân tích ở 5.1.

## Mục tiêu và câu hỏi nghiên cứu

Với đầu vào là câu hỏi tiếng Việt và kho văn bản Hán–Việt trung đại, hệ thống cần tổng hợp câu trả lời có căn cứ, giữ đúng tác giả, tác phẩm và sự kiện. Nhóm triển khai phương pháp từ [Tao và cộng sự, ACL Findings 2026](https://aclanthology.org/2026.findings-acl.321/) trên ba bộ tư liệu Việt Nam. Mục tiêu là giải thích kết quả trong phạm vi thực nghiệm của nhóm.

| Câu hỏi | Bằng chứng cần dùng |
|---|---|
| RQ1. Khi nào TagRAG hỗ trợ tổng hợp tốt và khi nào bỏ sót dữ kiện? | So với Zero-shot, NaiveRAG, LightRAG theo nhóm A/B và phạm vi sách. Đối chiếu câu trả lời với nguồn. |
| RQ2. Chuỗi nhãn và tóm tắt tri thức đóng góp ra sao? | So sánh Full với w/o Chain và w/o Fusion, xét cả độ dài ngữ cảnh. |
| RQ3. Mở rộng kho tài liệu ảnh hưởng thế nào đến chất lượng và chi phí? | So v1, v2, v3 trên cùng tập câu hỏi, tách phạm vi đã có nguồn. Đo thời gian lập chỉ mục và truy vấn. |
| RQ4. Việc gộp nhãn gần dấu xử lý nhiễu OCR và gây nhầm tên riêng thế nào? | Truy vết quyết định gộp, đoạn gốc, ngữ cảnh truy xuất và câu trả lời. |

## Step 1 — Chuẩn bị ngữ liệu và bộ đánh giá ✓

- [x] Chuẩn hóa ba bộ VPO_01–03 bằng [preprocess_corpus.py](../src/preprocess_corpus.py). Lưu 99 tài liệu và 543 đoạn trong [data/processed](../data/processed/). Giữ mã nguồn tài liệu để tra cứu.
- [x] Dùng [build_eval_dataset.py](../src/build_eval_dataset.py) tạo [84 câu tiếng Việt](../data/eval/questions.jsonl). Nhóm A gồm 60 câu tổng hợp. Nhóm B gồm 24 câu có đáp án tham chiếu và 99 ý cần đối chiếu. CROSS là phạm vi liên sách, có thể xuất hiện ở cả hai nhóm.
- [x] Kiểm tra mã câu hỏi, trùng lặp và liên kết nguồn. Xem [báo cáo dữ liệu](../data/eval/EVAL_DATASET_REPORT.md). Khi viết bài, phân biệt kiểm tra tự động với thẩm định thủ công.

## Step 2 — Xây dựng và phân tích đồ thị ✓

- [x] Dùng [notebook 01](../notebooks/01_kaggle_tagrag_build.ipynb) với Qwen3-4B, BGE-M3 và nano-vectordb. Trích xuất nhãn và quan hệ, chuẩn hóa biến thể OCR, tạo chuỗi nhãn miền, kiểm tra chu trình và tóm tắt tri thức.
- [x] Xây v1 từ VPO_01 (47 đoạn), thêm VPO_02 thành v2 (220 đoạn), thêm VPO_03 thành v3 (543 đoạn). Lưu [thống kê xây dựng](../outputs/graph/tagrag_build_metrics.json).
- [x] Kiểm tra DAG v3 gồm 2.724 nhãn đối tượng, 3.637 nhãn miền và 3.935 cạnh miền. Dùng [phân tích đồ thị](../outputs/graph/graph_analysis_report.md) và [DAG mẫu](../outputs/graph/dag_sample.svg) để giải thích đường truy xuất.

## Step 3 — Sinh câu trả lời và đo hiệu năng ✓

- [x] Chạy [notebook 02](../notebooks/02_kaggle_stage2_experiments.ipynb) cho Zero-shot, NaiveRAG, TagRAG Full (v3), w/o Chain, w/o Fusion, v1 và v2. Hai phiên bản đầu nằm chung trong `tagrag_inc_v1_v2.jsonl`, phân biệt bằng trường `method`.
- [x] Chạy [notebook 03](../notebooks/03_kaggle_lightrag_baseline.ipynb) cho LightRAG. Đủ 8 phương pháp × 84 câu = 672 câu trả lời. Ghép các bản ghi theo `qid` và `method`.
- [x] Tổng hợp [bảng hiệu năng](../outputs/efficiency/efficiency_comparison.md). Tách thời gian xây dựng, độ trễ trung bình và P95 từng truy vấn, thời gian chạy cả lô, số lần gọi và số token. Ghi rõ khác biệt về mức song song và các giá trị thiếu.

## Step 4 — Đánh giá và kiểm tra kết quả ✓

- [x] Chạy [notebook 04](../notebooks/04_kaggle_evaluation.ipynb) trên Kaggle T4 × 2, mã nguồn [5d785fa](https://github.com/LGKAI/TagRAG/commit/5d785fa), chế độ full. [Hướng dẫn chạy lại](../README.md#5-chạy-lại-đánh-giá-trên-kaggle).
- [x] Tính [ROUGE-L, BERTScore, cosine BGE-M3 và Key-Fact Recall](../outputs/evaluation/eval_auto_metrics.json) trên nhóm B. KFR từ khóa và KFR ngữ nghĩa (ngưỡng 0,72) là hai phép đo riêng. Kiểm tra cách diễn đạt tương đương và phủ định khi đọc từng ca.
- [x] Qwen2.5-14B và Aya Expanse 8B chấm 7 cặp trên 84 câu theo độ bao quát, đa dạng, khả năng hỗ trợ người đọc và lựa chọn tổng thể. Đảo thứ tự hai đáp án, cho A lần lượt 1, 0,5 hoặc 0 điểm nếu A được chọn ở hai, một hoặc không lượt nào.
- [x] Kiểm tra 14 file phiếu, mỗi file 84 dòng. Có 1.176 phiếu sau đảo vị trí và 588 trường hợp đối chiếu giữa hai giám khảo. [Báo cáo](../outputs/evaluation/eval_report.md) và [số liệu chi tiết](../outputs/evaluation/eval_summary.json) đã được lưu trong Git.

## Step 5 — Phân tích và hoàn thiện bài nộp · Khánh

### 5.1. Phân tích định lượng — thực hiện trước

- [ ] Viết `src/analyze_results.py` đọc dữ liệu Step 1–4. Kiểm tra đủ mã câu, phương pháp, cặp và giám khảo trước khi tính. Xuất bảng và hình vào `outputs/analysis/`.
- [ ] So sánh các phương pháp trên cùng 24 câu B. Kiểm tra vì sao NaiveRAG khớp 52/99 ý theo từ khóa còn TagRAG Full khớp 35/99. Ghi riêng kết quả nhóm A và CROSS.
- [ ] Lập bảng điểm từng judge và điểm gộp, kèm số thắng, hòa, thua sau đảo thứ tự. Phân biệt điểm gộp 56,85% trước NaiveRAG và 70,24% trước LightRAG với tỷ lệ thắng cả hai lượt.
- [ ] Phân tích độ nhạy theo giám khảo. Aya chọn vị trí thứ hai 1.070/1.176 lượt Overall, có 488/588 phiếu hòa. Hai judge đồng thuận 37,93%, κ = 0,0881. Ghi rõ 1.173 lượt Overall của Aya thiếu giải thích. Xem thêm các ca hai judge bất đồng.
- [ ] So sánh Full với hai biến thể, v2 với v1 và Full với v2. Tách câu VPO_01 khi so cả ba phiên bản. Phân tích riêng câu mà tài liệu cần thiết chỉ xuất hiện ở phiên bản sau.
- [ ] Đối chiếu thời gian lập chỉ mục TagRAG và LightRAG (3,36 và 9,20 giờ) với độ trễ trung bình (64,54 và 39,11 giây/câu). Ghi rõ cách đo và giới hạn so sánh.

**Hoàn thành khi** có thể tạo lại bảng, hình và nhận xét từ dữ liệu trong Git. Đối chiếu từng số chính với báo cáo Step 4 và chọn danh sách ca cho 5.2.

### 5.2. Phân tích định tính và lỗi

- [ ] Chọn 4–6 ca tiêu biểu. Bắt đầu với `q_061` (chi tiết trị dân), `q_075` (sự kiện lịch sử), `q_078` (vai trò chuỗi nhãn), `q_082` (ngoại giao liên sách) và `q_007` (tên riêng). Bổ sung ca TagRAG trả lời tốt có bằng chứng từ nguồn.
- [ ] Với từng ca, đối chiếu câu hỏi, `source_doc_ids`, trích đoạn gốc, đáp án tham chiếu nếu có, ngữ cảnh truy xuất, câu trả lời và phiếu chấm. Xác định thông tin bị thiếu từ lúc truy xuất hay lúc sinh. Ghi “chưa xác định” khi thiếu bằng chứng.
- [ ] Kiểm tra cả ví dụ sửa OCR thành công và trường hợp gộp nhầm như Nguyễn Dữ với Nguyễn Du. Chỉ quy lỗi câu trả lời cho OCR khi truy vết được ảnh hưởng.

**Đầu ra** gồm `outputs/analysis/case_studies.json` và `outputs/analysis/results_analysis.md`. Chọn hai ca ngắn có nguồn rõ nhất cho bài viết.

### 5.3. Báo cáo tiếng Anh theo ACL Short Paper

- [ ] Đối chiếu [hướng dẫn học phần](Hướng%20dẫn%20đề%20tài%20LM.pdf) và [mẫu ACL](https://github.com/acl-org/acl-style-files). Tối đa 4 trang nội dung chính, tài liệu tham khảo tính riêng.
- [ ] Dự kiến trang 1 trình bày bài toán, ví dụ đầu vào/đầu ra và nghiên cứu liên quan. Trang 2 mô tả dữ liệu, sơ đồ, phương pháp và thiết lập. Trang 3 dành cho kết quả chính và ablation. Trang 4 dành cho phân tích lỗi, giới hạn, kết luận, cải tiến và liên kết dữ liệu.
- [ ] Trích dẫn bài gốc, ngữ liệu, mô hình, thư viện, mã và hình kế thừa. Phân biệt kết quả nhóm đo với giả thuyết về nguyên nhân. Kiểm tra liên kết Drive sau bước 5.5.

**Đầu ra** gồm `paper/main.tex`, `paper/references.bib`, hình và `paper/main.pdf`. Kiểm tra bố cục, giới hạn trang, trích dẫn và số liệu.

### 5.4. Slide và trình bày

- [ ] Tối đa 20 slide kể cả tiêu đề và tài liệu tham khảo. Dự kiến 16 slide gồm 3 slide mở đầu và ví dụ, 4 về dữ liệu và phương pháp, 2 về thiết lập, 5 về kết quả và lỗi, 2 về kết luận và nguồn.
- [ ] Chuẩn bị lời nói và câu hỏi phản biện về lựa chọn baseline, độ tin cậy của judge, tác động của OCR và chi phí. Đối chiếu số liệu giữa slide, bài viết và bảng gốc.

**Đầu ra** gồm `slides/TagRAG_Presentation.pptx` và ghi chú thuyết trình.

### 5.5. Đóng gói và bàn giao

- [ ] Cập nhật README với môi trường, thứ tự notebook, cách dùng snapshot và cách tái tạo bảng. Kiểm tra trên bản clone sạch bằng `python -B src/evaluate.py --stage check` và `python -B -m unittest discover -s tests`.
- [ ] Đưa kết quả chia sẻ trong `outputs/` lên Git. Đối chiếu kết quả đã giải nén với bản trên Git trước khi xóa ZIP. Kiểm tra danh sách file trước khi commit.
- [ ] Đóng gói mã, cấu hình, dữ liệu, notebook, kết quả, báo cáo, slide và snapshot cần thiết. Kiểm tra quyền truy cập Drive, cập nhật liên kết vào bài, mở thử gói nộp và xác nhận phiên bản cuối.

**Hoàn thành khi** thành viên khác có thể lấy kết quả, truy vết các bảng về dữ liệu gốc và mở được toàn bộ tài liệu nộp.
