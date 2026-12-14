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
| **GĐ 4 — Đánh giá** | Đã chấm đủ 7 cặp | [Báo cáo](../outputs/eval_report.md) · [Chi tiết](../outputs/eval_summary.json) | 14 file × 84 phiếu, đã kiểm tra với dữ liệu nguồn |

## 2. GĐ 4 — Bàn giao kết quả

- **Lớp 1.** [Điểm tự động](../outputs/eval_auto_metrics.json) gồm ROUGE-L, BERTScore XLM-R Large, cosine BGE-M3 và độ phủ 99 ý theo từ khóa và ngữ nghĩa (ngưỡng cosine 0,72).
- **Lớp 2.** [Bảng điểm từng giám khảo](../README.md#4-kết-quả-đánh-giá-trên-kaggle) tổng hợp từ `outputs/judge_*.jsonl`. Báo cáo riêng độ đồng thuận thấp và xu hướng chọn vị trí thứ hai của Aya. Có 1.173/1.176 lượt Overall của Aya thiếu giải thích. Dùng câu trả lời gốc và bằng chứng trong tài liệu khi phân tích.
- **Lớp 3.** Khánh và Hiếu chọn 4–6 trường hợp từ `layer3_error_analysis_candidates`, tra theo `qid` trong các file đầu ra và kiểm tra với `source_doc_ids`. Ghi rõ ý đúng, ý thiếu và đoạn nguồn cho từng trường hợp. Các ví dụ dưới đây là hướng kiểm tra.

1. **Ca thắng rõ ràng của TagRAG** ở câu hỏi `CROSS` liên sách (khi NaiveRAG chỉ gom được 1 tác phẩm hoặc vỡ mạch khái niệm).
2. **Ca mất chi tiết cục bộ (Local-detail loss)** sau bước Knowledge Fusion hoặc cắt context `3,200` tokens.
3. **Ca tác động của OCR-Aware Merging** trích từ bảng kiểm toán 158 quy tắc dấu trong `outputs/graph_analysis_report.md`:
   - *Sửa đúng nhiễu OCR:* `TRẦN THẢI TÔNG → TRẦN THÁI TÔNG`, `TRẦN NHÀN TÔNG → TRẦN NHÂN TÔNG`, `PHÙNG KHÁC KHOAN → PHÙNG KHẮC KHOAN`.
   - *Hồi quy gộp nhầm tên nhân vật/thuật ngữ gần dấu (hạn chế để đề xuất ở Sec. 8):* `NGUYỄN DỮ → NGUYỄN DU`, `TÔ ĐÔNG PHA → TÔ ĐÔNG PHẠ`, `TƯ TƯỞNG TÂN → TƯ TƯỞNG TẦN`, `KINH PHẬT → KINH PHẠT`.

---

## 3. GĐ 5 — Slide (≤20 slide), Báo Cáo ACL Short Paper (≤4 trang) & Đóng Gói Drive

| Thành viên | Phần việc Slide & ACL Short Paper (Tiếng Anh, ≤4 trang chính) | Tệp số liệu nguồn |
| :--- | :--- | :--- |
| **Khoa** | Viết **Sec. 4 (Method: 3-Prompt Extraction, OCR-merge, Cycle-check, Incremental DAG)** & **Sec. 8 (Proposed Improvements: khắc phục hồi quy dấu tên riêng)**; đóng gói Google Drive + `README.md` | `src/tagrag_builder.py`, `outputs/graph_analysis_report.md`, `outputs/tagrag_build_metrics.json` |
| **Hiếu** | Tổng hợp bảng **Ablation Study** (`full` vs `w/o chain` vs `w/o fusion`) & viết **Sec. 6 (Ablation & Semantic Inheritance Graph Analysis)**, chỉnh hình DAG từ `dag_sample.svg` | `outputs/graph_metrics.json`, `outputs/dag_sample.svg`, `outputs/eval_summary.json` |
| **Kin** | Hoàn thiện biểu đồ & phân tích **Performance–Efficiency Trade-off** (Build time, LLM calls, Tokens, Entity explosion giữa TagRAG 3,637 DAG nodes + 2,724 object tags trong `12,089.8s` vs LightRAG `8,531` entities + `6,191` relations trong `33,125.1s`); viết **Sec. 5 (Setup & Baselines)** + **Efficiency** | `outputs/efficiency_comparison.json`, `outputs/efficiency_comparison.md`, `outputs/*_stats.json` |
| **Khánh** | Viết **Evaluation Metrics, Main Win-Rate Results, Error Analysis (Sec. 6)** & kiểm tra trích dẫn ACL | `data/eval/questions.jsonl`, `outputs/eval_summary.json`, `outputs/graph_analysis_report.md` |

### Quy ước Git & Đóng gói cho cả nhóm
1. **Giữ ổn định mã nguồn cốt lõi của các giai đoạn trước** (chỉ mở rộng thêm tính năng đánh giá/báo cáo, không sửa phá schema dữ liệu `outputs/*.jsonl` đã chạy).
2. **Không commit file nặng/nhạy cảm:** `.gitignore` đã chặn `artifacts/`, `outputs/kaggle_*/`, `.env`, `*.zip`. Chỉ commit `src/`, `notebooks/`, `tests/`, `data/eval/`, `outputs/*.{jsonl,json,md,svg}`, `docs/`.
3. **Đóng gói Google Drive (Sec. 9 ACL Paper):** Chỉ nén `src/`, `notebooks/`, `data/processed/`, `data/eval/`, `outputs/` (bỏ `outputs/kaggle_*`), `artifacts/` (JSON/GraphML nhẹ, không nén ảnh PNG/OCR thô), kèm `README.md` hướng dẫn chạy lại toàn bộ pipeline.
