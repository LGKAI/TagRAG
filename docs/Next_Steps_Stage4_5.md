# Kế Hoạch Tiếp Theo — Giai Đoạn 4 (Chấm Điểm & Error Analysis) & Giai Đoạn 5 (Báo Cáo ACL, Slide & Đóng Gói)

**Cập nhật:** 2026-12-14  
**Nhánh làm việc:** `main` (`https://github.com/LGKAI/TagRAG`)  
**Dữ liệu & Ngữ liệu chung:** `data/processed/corpus_chunks.jsonl` (**543 chunks**, 99 docs) • `data/eval/questions.jsonl` (**84 câu hỏi**: 60 Group A + 24 Group B, 99 `key_facts`).

---

## 1. Hiện Trạng Đã Hoàn Tất Trên `main`

| Hạng mục | Trạng thái | Tệp kết quả trên `main` | Ghi chú |
| :--- | :--- | :--- | :--- |
| **GĐ 1 — Bộ câu hỏi Đánh giá** | Hoàn tất (84 câu) | `data/eval/questions.jsonl`, `data/eval/EVAL_DATASET_REPORT.md` | 0 lỗi, Jaccard tối đa `0.3800`, 100% đối chứng `corpus_docs.jsonl` |
| **GĐ 2 — Đồ thị TagRAG (`v1→v3`) & Phân tích DAG** | Hoàn tất | `outputs/graph_metrics.json`, `outputs/graph_analysis_report.md`, `outputs/dag_sample.svg` | `v3`: `\|Vo\|=2,724`, `\|Vd\|=3,637`, `\|Ed\|=3,935`, DAG hợp lệ (`valid_dag=True`), Semantic Inheritance `+0.1755`, reuse `88.88%` |
| **GĐ 3 — Stage 2 Inference & Ablation + 2 Baselines** | Hoàn tất (**7/8**) | `outputs/tagrag_full.jsonl`, `tagrag_wo_chain.jsonl`, `tagrag_wo_fusion.jsonl`, `tagrag_inc_v1_v2.jsonl`, `zeroshot.jsonl`, `naiverag.jsonl` + `outputs/*_stats.json` | 100% 84/84 câu, 0 lỗi, 0 `<think>` leak; bảng hiệu năng tại `outputs/efficiency_comparison.md` |
| **GĐ 3.5 — LightRAG Baseline (`lightrag-hku`)** | **Hoàn tất (8/8)** | `outputs/lightrag.jsonl`, `outputs/lightrag_stats.json`, `outputs/efficiency_comparison.{json,md}` | Index đủ **543/543 chunks** (v3+v4): **`8,531` entities**, **`6,191` relations**, index cộng dồn `33,125.1s` (~9.20h, `1,367` calls); query `84/84` (`wall 3,285.0s`, `avg 39.106s/q`, `0` lỗi) |
| **GĐ 4 (Mã nguồn) — Pipeline Đánh giá 3 Lớp** | Đã có code (`094b219`) | `src/evaluate.py`, `notebooks/04_kaggle_evaluation.ipynb`, `tests/test_evaluate_offline.py` | Đã kiểm thử offline (`4/4` tests PASS); sẵn sàng chạy Kaggle `GPU T4 x2` trên **đủ 8/8 phương pháp** |

> **Cập nhật quan trọng:** Toàn bộ **8/8 phương pháp** (gồm cả `outputs/lightrag.jsonl`) đã có đầy đủ trên `main` và Khánh đã commit sẵn pipeline `src/evaluate.py` + `notebooks/04_kaggle_evaluation.ipynb`. Nhóm có thể chạy một lượt trọn vẹn **tất cả 7/7 cặp so sánh** (bao gồm `tagrag_full` vs `lightrag`) trên Kaggle mà không cần chạy bổ sung lẻ tẻ.

---

## 2. GĐ 4 — Chấm Điểm Toàn Diện & Phân Tích Lỗi (`Khánh` chính • `Hiếu` & `Kin` phối hợp)

### 2.1. Lớp 1 — Độ đo Tự động trên Group B (`24 câu`, `99 key_facts`)
Xây dựng `src/evaluate.py` tính đủ 3 chỉ số so với `reference_answer` và `key_facts` trong `data/eval/questions.jsonl` cho toàn bộ phương pháp (`zeroshot`, `naiverag`, `tagrag_full`, `tagrag_wo_chain`, `tagrag_wo_fusion`, `tagrag_v1`, `tagrag_v2`, và bổ sung `lightrag`):
- **`ROUGE-L`** (hỗ trợ tiếng Việt, chuẩn hóa tách từ/ký tự rõ ràng và ghi rõ tokenizer sử dụng trong ACL Paper).
- **`BERTScore` (multilingual)** (dùng `xlm-roberta-large` hoặc `BAAI/bge-m3` cosine similarity).
- **`Key-Fact Recall`**: tỷ lệ ý nguyên tử khớp từ 99 `key_facts` (kết hợp đối khớp từ khóa/niên đại chuẩn hóa + NLI/LLM verification hoặc ngưỡng cosine nhất quán).

### 2.2. Lớp 2 — Pairwise LLM-as-a-Judge bằng 2 Model Open-Weights (`notebooks/04_kaggle_evaluation.ipynb`)
Chạy trên Kaggle `GPU T4 x2` qua vLLM (không tự chấm bằng `Qwen/Qwen3-4B` để tránh self-enhancement bias):
- **2 Judge độc lập (ungated):**
  1. **Judge 1:** `Qwen/Qwen2.5-14B-Instruct-AWQ` (14B INT4 AWQ, Apache 2.0).
  2. **Judge 2:** `Orion-zhen/aya-expanse-8b-AWQ` (Cohere Aya Expanse 8B INT4 AWQ — họ mô hình khác Qwen, tối ưu tiếng Việt; phương án dự phòng: `casperhansen/mistral-nemo-instruct-2407-awq`).
- **Giao thức bắt buộc:**
  - `temperature = 0.0`, chấm cặp đôi theo **4 tiêu chí TagRAG** (*Comprehensiveness, Diversity, Empowerment, Overall Winner*), bám sát `PROMPT_EVALUATION` trong `src/prompts_vi.py` / `src/evaluate.py`.
  - **Đảo vị trí A/B (forward `A|B` + backward `B|A`)** cho mọi cặp để triệt tiêu position bias (chỉ tính thắng khi nhất quán hoặc quy đổi điểm 1.0 / 0.5 / 0.0 trong `src/evaluate.py`).
  - Tính **độ đồng thuận liên giám khảo (Inter-Judge Agreement — Cohen's $\kappa$ và % đồng thuận thô)** giữa Judge 1 và Judge 2.
- **7 cặp so sánh cần chạy một lượt (trên toàn bộ 84 câu, tách báo cáo thêm theo `Group A`, `Group B` và `scope` `VPO_01..03 / CROSS`):**
  1. `tagrag_full` vs `zeroshot` *(sẵn sàng)*
  2. `tagrag_full` vs `naiverag` *(sẵn sàng)*
  3. `tagrag_full` vs `tagrag_wo_chain` *(Ablation — sẵn sàng)*
  4. `tagrag_full` vs `tagrag_wo_fusion` *(Ablation — sẵn sàng)*
  5. `tagrag_v2` vs `tagrag_v1` *(Incremental — lọc `VPO_01` / `VPO_01+VPO_02` + tổng thể — sẵn sàng)*
  6. `tagrag_full` vs `tagrag_v2` *(Incremental — sẵn sàng)*
  7. `tagrag_full` vs `lightrag` *(Baseline Graph-RAG — đã có `outputs/lightrag.jsonl`, chạy ngay cùng 6 cặp trên)*
- **Đầu ra cần lưu:** `src/evaluate.py`, `notebooks/04_kaggle_evaluation.ipynb`, `outputs/eval_summary.json`, `outputs/eval_report.md` (và chi tiết từng cặp trong `outputs/judge_*.jsonl` gọn nhẹ).

### 2.3. Lớp 3 — Phân tích Định tính & Error Analysis (`Khánh` + `Hiếu`)
Chọn **4–6 ví dụ đối chiếu cụ thể** (`tagrag_full` vs `naiverag` vs `lightrag` / `wo_chain`), phủ đủ:
1. **Ca thắng rõ ràng của TagRAG** ở câu hỏi `CROSS` liên sách (khi NaiveRAG chỉ gom được 1 tác phẩm hoặc vỡ mạch khái niệm).
2. **Ca mất chi tiết cục bộ (Local-detail loss)** sau bước Knowledge Fusion hoặc cắt context `3,200` tokens.
3. **Ca tác động của OCR-Aware Merging** trích từ bảng kiểm toán 158 quy tắc dấu trong `outputs/graph_analysis_report.md`:
   - *Sửa đúng nhiễu OCR:* `TRẦN THẢI TÔNG → TRẦN THÁI TÔNG`, `TRẦN NHÀN TÔNG → TRẦN NHÂN TÔNG`, `PHÙNG KHÁC KHOAN → PHÙNG KHẮC KHOAN`.
   - *Hồi quy gộp nhầm tên nhân vật/thuật ngữ gần dấu (hạn chế để đề xuất ở Sec. 8):* `NGUYỄN DỮ → NGUYỄN DU`, `TÔ ĐÔNG PHA → TÔ ĐÔNG PHẠ`, `TƯ TƯỞNG TÂN → TƯ TƯỞNG TẦN`, `KINH PHẬT → KINH PHẠT`.

---

## 3. GĐ 5 — Slide (≤20 slide), Báo Cáo ACL Short Paper (≤4 trang) & Đóng Gói Drive

| Thành viên | Phần việc Slide & ACL Short Paper (Tiếng Anh, ≤4 trang chính) | Tệp số liệu nguồn |
| :--- | :--- | :--- |
| **Khoa** | Merge LightRAG v4; viết **Sec. 4 (Method: 3-Prompt Extraction, OCR-merge, Cycle-check, Incremental DAG)** & **Sec. 8 (Proposed Improvements: khắc phục hồi quy dấu tên riêng)**; đóng gói Google Drive + `README.md` | `src/tagrag_builder.py`, `outputs/graph_analysis_report.md`, `outputs/tagrag_build_metrics.json` |
| **Hiếu** | Tổng hợp bảng **Ablation Study** (`full` vs `w/o chain` vs `w/o fusion`) & viết **Sec. 6 (Ablation & Semantic Inheritance Graph Analysis)**, chỉnh hình DAG từ `dag_sample.svg` | `outputs/graph_metrics.json`, `outputs/dag_sample.svg`, `outputs/eval_summary.json` |
| **Kin** | Hoàn thiện biểu đồ & phân tích **Performance–Efficiency Trade-off** (Build time, LLM calls, Tokens, Entity explosion giữa TagRAG 3,637 DAG nodes + 2,724 object tags trong `12,089.8s` vs LightRAG `8,531` entities + `6,191` relations trong `33,125.1s`); viết **Sec. 5 (Setup & Baselines)** + **Efficiency** | `outputs/efficiency_comparison.json`, `outputs/efficiency_comparison.md`, `outputs/*_stats.json` |
| **Khánh** | Chạy `src/evaluate.py` + `notebooks/04_kaggle_evaluation.ipynb`; viết **Evaluation Metrics, Main Win-Rate Results, Error Analysis (Sec. 6)** & kiểm tra trích dẫn ACL | `data/eval/questions.jsonl`, `outputs/eval_summary.json`, `outputs/graph_analysis_report.md` |

### Quy ước Git & Đóng gói cho cả nhóm
1. **Giữ ổn định mã nguồn cốt lõi của các giai đoạn trước** (chỉ mở rộng thêm tính năng đánh giá/báo cáo, không sửa phá schema dữ liệu `outputs/*.jsonl` đã chạy).
2. **Không commit file nặng/nhạy cảm:** `.gitignore` đã chặn `artifacts/`, `outputs/kaggle_*/`, `.env`, `*.zip`. Chỉ commit `src/`, `notebooks/`, `tests/`, `data/eval/`, `outputs/*.{jsonl,json,md,svg}`, `docs/`.
3. **Đóng gói Google Drive (Sec. 9 ACL Paper):** Chỉ nén `src/`, `notebooks/`, `data/processed/`, `data/eval/`, `outputs/` (bỏ `outputs/kaggle_*`), `artifacts/` (JSON/GraphML nhẹ, không nén ảnh PNG/OCR thô), kèm `README.md` hướng dẫn chạy lại toàn bộ pipeline.
