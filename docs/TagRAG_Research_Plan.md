# Kế hoạch nghiên cứu TagRAG trên ngữ liệu Hán–Việt

Cập nhật ngày 16/12/2026

| Họ và tên | MSSV | Vai trò |
|---|---|---|
| Lê Gia Khánh | 24122005 | Nhóm trưởng |
| Trần Trung Hiếu | 24122033 | Thành viên |
| Phạm Chấn Khoa | 24122038 | Thành viên |
| Cái Hoàng Bảo Kin | 24122040 | Thành viên |

**Step 1–4, 5.1 và 5.2 đã hoàn tất. Khánh phụ trách toàn bộ Step 5.** Thực hiện lần lượt từng mục 5.1–5.5 và đánh dấu khi đã kiểm tra đầu ra. Việc tiếp theo là viết báo cáo ACL ở 5.3.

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

### 5.1. Phân tích định lượng ✓

- [x] Viết `src/analyze_results.py` đọc dữ liệu Step 1–4. Kiểm tra đủ mã câu, phương pháp, cặp và giám khảo trước khi tính. Xuất bảng và hình vào `outputs/analysis/`.
- [x] So sánh các phương pháp trên cùng 24 câu B. Kiểm tra vì sao NaiveRAG khớp 52/99 ý theo từ khóa còn TagRAG Full khớp 35/99. Ghi riêng kết quả nhóm A và CROSS.
- [x] Lập bảng điểm từng judge và điểm gộp, kèm số thắng, hòa, thua sau đảo thứ tự. Phân biệt điểm gộp 56,85% trước NaiveRAG và 70,24% trước LightRAG với tỷ lệ thắng cả hai lượt.
- [x] Phân tích độ nhạy theo giám khảo. Aya chọn vị trí thứ hai 1.070/1.176 lượt Overall, có 488/588 phiếu hòa. Hai judge đồng thuận 37,93%, κ = 0,0881. Ghi rõ 1.173 lượt Overall của Aya thiếu giải thích. Xem thêm các ca hai judge bất đồng.
- [x] So sánh Full với hai biến thể, v2 với v1 và Full với v2. Tách câu VPO_01 khi so cả ba phiên bản. Phân tích riêng câu mà tài liệu cần thiết chỉ xuất hiện ở phiên bản sau.
- [x] Đối chiếu thời gian lập chỉ mục TagRAG và LightRAG (3,36 và 9,20 giờ) với độ trễ trung bình (64,54 và 39,11 giây/câu). Ghi rõ cách đo và giới hạn so sánh.

[Bảng, hình và các ca cần kiểm tra](../outputs/analysis/quantitative.md) · [Chi tiết từng phiếu bất đồng và từng ý](../outputs/analysis/quantitative.json). Chạy lại bằng `python -B src/analyze_results.py` với Matplotlib.

### 5.2. Phân tích định tính và lỗi ✓

- [x] Đối chiếu sáu câu q_007, q_061, q_075, q_078, q_080 và q_082 với ngữ liệu, ngữ cảnh, câu trả lời và phiếu chấm.
- [x] Kiểm tra gộp OCR đúng và sai. Chưa xác nhận được quan hệ nhân quả giữa gộp nhầm tên và q_007.
- [x] Chọn q_080 (sai tên đã có trong ngữ cảnh) và q_082 (chi tiết có nguồn ngoài danh sách tham chiếu) cho báo cáo.

[Báo cáo phân tích lỗi](../outputs/analysis/results_analysis.md) · [Bằng chứng theo từng câu](../outputs/analysis/case_studies.json).

### 5.3. Báo cáo tiếng Anh theo ACL Short Paper

- [x] Đối chiếu [hướng dẫn học phần](Hướng%20dẫn%20đề%20tài%20LM.pdf) và [mẫu ACL](https://github.com/acl-org/acl-style-files). Học phần cho phép 4 trang nội dung chính và tính riêng tài liệu tham khảo. Nhóm chọn gói gọn toàn bộ PDF trong 4 trang.
- [x] Trang 1 trình bày bài toán, ví dụ đầu vào/đầu ra và nghiên cứu liên quan. Trang 2 mô tả dữ liệu, phương pháp và thiết lập. Trang 3 dành cho kết quả chính và ablation. Trang 4 dành cho phân tích lỗi, giới hạn, kết luận, cải tiến, liên kết dữ liệu và tài liệu tham khảo.
- [x] Trích dẫn bài gốc, ngữ liệu, mô hình và công cụ. Dùng hình từ bước 5.1 và phân tích các câu 78, 80, 82. Báo cáo liên kết tới phiên bản GitHub 3e96a13.
- [ ] Sau bước 5.5, thêm liên kết Google Drive của gói mã nguồn và dữ liệu nén vào mục 9 theo hướng dẫn học phần. Kiểm tra quyền tải và biên dịch lại để đảm bảo PDF vẫn có 4 trang.

**Đầu ra** gồm [báo cáo PDF](../paper/main.pdf), [mã LaTeX](../paper/main.tex), [tài liệu tham khảo](../paper/references.bib) và [hình](../outputs/analysis/judge_scores.png). Từ thư mục gốc, chạy `tectonic paper/main.tex` trên máy có Times New Roman.

### 5.4. Slide và trình bày

- [ ] Chốt kịch bản 16 slide (giới hạn 20, kể cả tiêu đề và tài liệu tham khảo).
  - 1–3. Giới thiệu nhóm, bài toán và câu 82 làm ví dụ về bằng chứng cần tìm.
  - 4–7. Ba cuốn sách, quá trình tạo nhãn, cách mở rộng ngữ cảnh và cập nhật v1–v3.
  - 8–9. Tám cấu hình, 84 câu hỏi, 99 dữ kiện và quy tắc đảo thứ tự câu trả lời.
  - 10–14. Độ phủ 35/99 so với 52/99, điểm ưu tiên 56,85% và tỷ lệ thắng 29,17%, độ nhạy với thứ tự, ablation và chi phí, đối chiếu câu 80 và 82 với văn bản gốc.
  - 15–16. Kết luận, cải tiến đề xuất và tài liệu tham khảo.
- [ ] Chuẩn bị lời nói và câu hỏi phản biện về lựa chọn baseline, độ tin cậy của judge, tác động của OCR và chi phí. Đối chiếu số liệu giữa slide, bài viết và bảng gốc.

**Đầu ra** gồm `slides/TagRAG_Presentation.pptx` và ghi chú thuyết trình.

### 5.5. Đóng gói và bàn giao

- [ ] Cập nhật README với môi trường, thứ tự notebook, cách dùng snapshot và cách tái tạo bảng. Kiểm tra trên bản clone sạch bằng `python -B src/evaluate.py --stage check` và `python -B -m unittest discover -s tests`.
- [ ] Đưa kết quả chia sẻ trong `outputs/` lên Git. Đối chiếu kết quả đã giải nén với bản trên Git trước khi xóa ZIP. Kiểm tra danh sách file trước khi commit.
- [ ] Đóng gói mã, cấu hình, dữ liệu, notebook, kết quả, báo cáo, slide và snapshot cần thiết. Kiểm tra quyền truy cập Drive, cập nhật liên kết vào bài, mở thử gói nộp và xác nhận phiên bản cuối.

**Hoàn thành khi** thành viên khác có thể lấy kết quả, truy vết các bảng về dữ liệu gốc và mở được toàn bộ tài liệu nộp.
