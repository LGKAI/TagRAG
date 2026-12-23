# Quy Trình Thực Nghiệm & Lộ Trình Stage 0 → Stage 5

Tài liệu này tổng hợp **lộ trình đầy đủ từ Stage 0 đến Stage 5**, hướng dẫn **chia sẻ dữ liệu**, **setup chạy trên Kaggle GPU `T4 × 2`**, và **mức độ phụ thuộc giữa các Stage** để 4 thành viên chủ động bàn bạc, phân công theo quỹ thời gian và quota GPU thực tế của từng người.

---

## 1. Hướng dẫn Chia sẻ Dữ liệu

### A. Dữ liệu ĐÃ CÓ SẴN trên GitHub (`main`) — chỉ cần `git pull`
Mọi thành viên chạy trên Kaggle **KHÔNG cần tải thư mục gốc `van_tho_han_viet/` (~1.32 GB)**, vì toàn bộ phần chữ sạch đã được trích xuất và đóng gói sẵn trên `main` (~5.8 MB):
- `data/processed/corpus_chunks.jsonl` (746 chunks — 3.14 MB) & `corpus_docs.jsonl` (129 docs — 2.66 MB)
- `data/eval/questions.jsonl` (84 câu hỏi, 99 `key_facts`)
- `data/extra/` (`VPO_04` + `EXT_01` + 16 câu hỏi mở rộng)
- `outputs/inference/zeroshot.jsonl` & `zeroshot_stats.json` (Zero-shot không đọc corpus nên đã có sẵn 84/84 câu hợp lệ)

### B. Dữ liệu cần chia sẻ ngoài GitHub (Kaggle Dataset / Google Drive)
1. **Sau khi chạy xong Stage 1 (BẮT BUỘC cho Stage 2):**
   - Tải output `/kaggle/working/tagrag_artifacts_v1_v3.zip` từ Kaggle (gồm `artifacts/tagrag_v1`, `tagrag_v2`, `tagrag_v3` và `outputs/graph/*`).
   - Tạo **1 Kaggle Dataset** tên **`tagrag-artifacts-v1-v3`** (bật Public hoặc Share Collaborators cho cả nhóm) + lưu 1 bản dự phòng lên Google Drive nhóm.
   - Commit thư mục `outputs/graph/*` lên GitHub `main`.
2. **Thư mục gốc `data/van_tho_han_viet/` (~1.32 GB — TÙY CHỌN):**
   - Lưu trên Google Drive chung của nhóm để đối chiếu bản in PDF hoặc chạy lại Stage 0 khi cần (đã được `.gitignore` chặn commit nhầm lên GitHub).

---

## 2. Tổng quan Lộ trình Thực nghiệm (Stage 0 → Stage 5)

Toàn bộ các notebook Kaggle đều chọn **`Accelerator = GPU T4 x2`** và **`Internet = ON`**, tự động `git clone https://github.com/LGKAI/TagRAG.git` (không cần tạo dataset code thủ công).

| Giai đoạn | Nội dung chính | Notebook / Script | Điều kiện đầu vào | Thời lượng GPU ước tính | Trạng thái |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Stage 0** | Tiền xử lý ngữ liệu CV04 dóng hàng chuẩn (129 docs / 746 chunks) + bộ đánh giá 84 câu + tập mở rộng `data/extra/` | `src/stage0_preprocess_corpus.py`<br>`src/stage0_build_eval_dataset.py` | Local CPU | ~20s (CPU) | **Đã xong trên `main`** |
| **Stage 1** | Xây dựng đồ thị tri thức phân cấp TagRAG tăng dần (`v1 → v2 → v3`) & phân tích cấu trúc DAG | `notebooks/stage1_kaggle_tagrag_build.ipynb`<br>`src/stage1_tagrag_builder.py`<br>`src/stage1_analyze_graph.py` | Không cần Input Dataset *(có thể chạy song song với Stage 2-NaiveRAG & Stage 3)* | ~4.2 – 5.0 giờ | Sẵn sàng chạy |
| **Stage 2** | Suy luận TagRAG (`full`, `wo_chain`, `wo_fusion`, `inc_v1_v2`) + Baseline `NaiveRAG` *(tự bỏ qua Zero-shot đã có sẵn)* | `notebooks/stage2_kaggle_baselines_and_infer.ipynb`<br>`src/stage2_tagrag_infer.py`<br>`src/stage2_baseline_naiverag.py` | - `NaiveRAG`: không cần Input (`RUN_TAGRAG=False`)<br>- `TagRAG`: cần Kaggle Dataset **`tagrag-artifacts-v1-v3`** từ Stage 1 | - NaiveRAG: ~30 phút<br>- TagRAG variants: ~1.2 giờ | Sẵn sàng chạy |
| **Stage 3** | Baseline `LightRAG` (`lightrag-hku`, chế độ `hybrid`, hỗ trợ resume nhiều phiên) | `notebooks/stage3_kaggle_lightrag_baseline.ipynb`<br>`src/stage3_baseline_lightrag.py` | Không cần Input ở phiên 1 *(chạy song song được ngay từ đầu)*; phiên 2 gắn checkpoint `artifacts/lightrag/` nếu chạm 11h | ~9 – 11 giờ *(chia 1–2 phiên)* | Sẵn sàng chạy |
| **Stage 4** | Đánh giá 3 lớp: Lớp 1 tự động (ROUGE-L, BERTScore, BGE-M3, KFR) + Lớp 2 hai Open-Weights Judges đảo vị trí (`Qwen2.5-14B` & `Aya-8B`) + Bảng hiệu quả | `notebooks/stage4_kaggle_evaluation.ipynb`<br>`src/stage4_evaluate.py`<br>`src/stage4_build_efficiency_table.py` | Cần đủ file `outputs/inference/*` từ Stage 2 & Stage 3 trên `main` *(có thể tách chạy song song 2 Judges)* | - Layer 1 + Judge 1 (`qwen14b`): ~2.5 giờ<br>- Judge 2 (`aya8b`): ~2.0 giờ | Sẵn sàng chạy |
| **Stage 5** | Phân tích định lượng & vẽ biểu đồ (300 DPI), phân tích lỗi định tính đối chiếu bản in, kiểm toán OCR Merge, đề xuất `TagRAG-Hybrid` & hoàn thiện Báo cáo ACL (4 trang) + Slide (20 trang) | `notebooks/stage5_kaggle_tagrag_hybrid.ipynb`<br>`src/stage5_tagrag_hybrid.py`<br>`src/stage5_analyze_results.py`<br>`src/stage5_audit_ocr_merges.py` | Cần kết quả Stage 1–4 trên `main` | ~25 phút GPU (Hybrid) + CPU (Analysis & OCR Audit) | Sẵn sàng chạy |

---

## 3. Sơ đồ Phụ thuộc để Nhóm Tự Phân Công Song Song

```text
[Đã xong trên main: Stage 0 + Zero-shot]
       │
       ├──► Nhánh song song A: Stage 1 (TagRAG Build v1→v3, ~4.5h)
       │          └──► Xuất Kaggle Dataset `tagrag-artifacts-v1-v3`
       │                    └──► Stage 2 (TagRAG Infer & Ablations, ~1.2h)
       │
       ├──► Nhánh song song B: Stage 2 (NaiveRAG only: RUN_TAGRAG=False, ~30p)
       │
       └──► Nhánh song song C: Stage 3 (LightRAG Baseline, ~9–11h, hỗ trợ resume)
                                         │
                                         ▼ (Khi đủ outputs/inference/* trên main)
       ├──► Stage 4 — Judge 1 (Layer 1 + Qwen2.5-14B, ~2.5h)  ||  Stage 4 — Judge 2 (Aya-8B, ~2.0h)
       └──► Stage 5 (Aggregate, TagRAG-Hybrid, Analysis, OCR Audit) → Báo cáo (4 trang) & Slide (20 trang)
```

> **Gợi ý cho Stage 1 (chạy lâu nhất ~4.5h):** Do thời gian chạy nền dài (~4–5 tiếng trên Kaggle `GPU T4 x2`), nhóm nên thống nhất 1 người bấm **Save Version → Save & Run All (Commit)** trước; trong lúc đợi Stage 1 chạy, các thành viên khác hoàn toàn có thể chạy song song **Stage 2 (NaiveRAG)** và **Stage 3 (LightRAG)** ngay mà không cần chờ đợi.

---

## 4. Quy tắc Git để Cả Nhóm Không Xung Đột

1. **Luôn tạo nhánh riêng theo Stage trước khi push output:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b stage1-build   # hoặc stage2-infer, stage3-lightrag, stage4-eval...
   ```
2. **Không bao giờ dùng `git add -f`** cho các thư mục nặng đã bị ignore (`data/van_tho_han_viet/`, `artifacts/`, `*.zip`, `*.log`).
3. **Chạy toàn bộ unit test (Stage 0 → Stage 5) trước khi push:**
   ```bash
   python -B -m unittest discover -s tests -v
   ```
4. Mỗi thành viên chỉ commit đúng file output thuộc Stage mình chạy rồi merge gọn vào `main`.
