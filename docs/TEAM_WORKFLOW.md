# LM40 — Quy trình thực nghiệm Stage 0 → Stage 5

Nhóm dùng bộ dữ liệu giữa kỳ CV04 cho đề tài cuối kỳ LM40. Sau thực nghiệm trên Kaggle, nhóm [đối chiếu AI và người chấm](HUMAN_EVALUATION.md) trên máy cá nhân.

Tài liệu này tổng hợp **lộ trình đầy đủ từ Stage 0 đến Stage 5**, hướng dẫn **chia sẻ dữ liệu**, **setup chạy trên Kaggle GPU `T4 × 2`**, và **mức độ phụ thuộc giữa các Stage** để 4 thành viên chủ động bàn bạc, phân công theo quỹ thời gian và quota GPU thực tế của từng người.

---

## 1. Hướng dẫn Chia sẻ Dữ liệu

### A. Dữ liệu ĐÃ CÓ SẴN trên GitHub (`main`) — chỉ cần `git pull`
Mọi thành viên chạy trên Kaggle **KHÔNG cần tải thư mục gốc `CV04/` (~1.32 GB)**, vì toàn bộ phần chữ sạch đã được trích xuất và đóng gói sẵn trên `main` (~5.8 MB):
- `data/processed/corpus_chunks.jsonl` (746 chunks — 3.14 MB) & `corpus_docs.jsonl` (129 docs — 2.66 MB)
- `data/eval/eval_questions.jsonl` (84 câu hỏi, 99 `key_facts`)
- `data/extra/` (`VPO_04` + `EXT_01` + 16 câu hỏi mở rộng)
- `outputs/inference/zeroshot.jsonl` & `zeroshot_stats.json` (Zero-shot không đọc corpus nên đã có sẵn 84/84 câu hợp lệ)

### B. Dữ liệu cần chia sẻ ngoài GitHub (Kaggle Dataset / Google Drive)
1. **Sau khi chạy xong Stage 1 (BẮT BUỘC cho Stage 2):**
   - Tải output `/kaggle/working/tagrag_artifacts_v1_v3.zip` từ Kaggle (gồm `artifacts/tagrag_v1`, `tagrag_v2`, `tagrag_v3` và `outputs/graph/*`).
   - Tạo **1 Kaggle Dataset** tên **`tagrag-artifacts-v1-v3`** (bật Public hoặc Share Collaborators cho cả nhóm) + lưu 1 bản dự phòng lên Google Drive nhóm.
   - Commit thư mục `outputs/graph/*` lên GitHub `main`.
2. **Thư mục gốc `data/CV04/` (~1.32 GB — TÙY CHỌN):**
   - Lưu trên Google Drive chung của nhóm để đối chiếu ảnh hoặc [chạy lại Stage 0](../README.md#tái-tạo-stage-0-từ-cv04) khi cần (đã được `.gitignore` chặn commit nhầm lên GitHub).

---

## 2. Phân công 4 thành viên — Ai chạy NGAY & Ai cần đợi

> **Trả lời nhanh:** **KHÔNG cần đợi Stage 1 xong** mới bắt đầu! Duy nhất phần **TagRAG Inference (trong Stage 2)** mới phải đợi Kaggle Dataset `tagrag-artifacts-v1-v3` từ Stage 1. Các thành viên còn lại đều bắt đầu chạy song song ngay được.

### A. Nhóm việc KHÔNG CẦN ĐỢI (bắt đầu chạy song song ngay)

| Thành viên (MSSV) | Việc chạy NGAY | Notebook / Thao tác | Thời lượng | Ghi chú độc lập |
| :--- | :--- | :--- | :---: | :--- |
| **Phạm Chấn Khoa** (`24122038`) | **Stage 1 — TagRAG Build (`v1 → v2 → v3`)** — **ĐÃ XONG trên `main`** | Kernel `phmchnkhoa/tagrag-vietnamese-builder` (v5) | 4.32 giờ GPU *(15,543.2s)* | **Đã hoàn tất & đẩy `outputs/graph/*` lên `main`.** Đã publish Kaggle Dataset công khai: `https://www.kaggle.com/datasets/phmchnkhoa/tagrag-artifacts-v1-v3`. Có thể chạy ngay `src/stage5_audit_ocr_merges.py` (CPU). |
| **Trần Trung Hiếu** (`24122033`) | **Stage 2 — CẢ `NaiveRAG` lẫn `TagRAG`** *(ĐÃ MỞ KHÓA!)* | `notebooks/stage2_kaggle_baselines_and_infer.ipynb` *(gắn Kaggle Dataset **`phmchnkhoa/tagrag-artifacts-v1-v3`**, giữ `RUN_TAGRAG = True`, `RUN_NAIVERAG = True`)* | ~1.5 – 2.0 giờ GPU | **Không còn phải đợi Stage 1!** Chạy một lượt trọn vẹn cả `naiverag*` và `tagrag_{full,wo_chain,wo_fusion,inc_v1_v2}` → commit `outputs/inference/*`. |
| **Cái Hoàng Bảo Kin** (`24122040`) | **Stage 3 — Baseline `LightRAG`** | `notebooks/stage3_kaggle_lightrag_baseline.ipynb` | ~9 – 11 giờ GPU *(1–2 phiên resume)* | Độc lập 100% với Stage 1 (đọc thẳng `data/processed/corpus_chunks.jsonl` trên `main`). **Nhánh lâu nhất — cần bấm chạy ngay.** |
| **Lê Gia Khánh** (`24122005` — Nhóm trưởng) | **Chốt cấu hình Stage 4** | Rà soát `notebooks/stage4_kaggle_evaluation.ipynb` | CPU / chuẩn bị | Quyết định giữ `aya8b` hay đổi Judge 2 (ví dụ `Mistral-Nemo-Instruct-2407-AWQ`, do đợt 543 chunks trước `aya8b` lệch vị trí `1,070/1,176` lượt); đổi mặc định **`CPU_ONLY = False`**, **`LIMIT_QUESTIONS = 0`** trước khi chạy chính thức. |

### B. Nhóm việc CẦN ĐỢI (ghi rõ phải đợi mốc nào)

1. **Cái Hoàng Bảo Kin (`24122040`) — Bảng Hiệu năng (CPU):**
   - **Cần đợi:** Đủ **Stage 2–3** trên `main` (`outputs/inference/*`).
   - **Việc làm:** Chạy `src/stage4_build_efficiency_table.py` → commit `outputs/efficiency/*`.
2. **Lê Gia Khánh & Trần Trung Hiếu — Stage 4 Evaluation (song song 2 Judges):**
   - **Cần đợi:** Đủ **8/8 file `outputs/inference/*`** trên `main` (sau khi Hiếu xong Stage 2 `NaiveRAG + TagRAG` và Kin xong Stage 3 `LightRAG`).
   - **Việc làm:**
     - **Khánh:** Layer 1 + **Judge 1 (`qwen14b`)** (`~2.5h` GPU).
     - **Hiếu:** **Judge 2** (`~2.0h` GPU) → Khánh gom phiếu và commit `outputs/evaluation/*`.
3. **Cả nhóm — Stage 5 & Đồng bộ Báo cáo ACL 4 trang (`report/LM40_Report.tex`, không có slide):**
   - **Cần đợi:** Hoàn tất **Stage 1–4** trên `main` *(riêng Khoa đã chạy được `stage5_audit_ocr_merges.py` ngay từ bây giờ vì chỉ cần `artifacts/tagrag_v3/graph.json` hoặc `outputs/graph/graph_metrics.json`)*.
   - **Phân công:**
     - **Hiếu:** Chạy `notebooks/stage5_kaggle_tagrag_hybrid.ipynb` (`~25p` GPU) + cập nhật phần Ablation & Graph Analysis.
     - **Khoa:** Chạy `src/stage5_audit_ocr_merges.py` (CPU) + cập nhật Sec. 4 (Method, Incremental DAG, OCR Audit) + đóng gói Google Drive (Sec. 9).
     - **Kin:** Cập nhật Sec. 5 (Setup & Baselines) & bảng Performance–Efficiency.
     - **Khánh:** Chạy `src/stage5_analyze_results.py` + 4–6 case studies đối chiếu bản in CV04 + đồng bộ toàn bộ số liệu mới & biên dịch cuối `report/LM40_Report.tex` → `LM40_Report.pdf` đúng 4 trang.

### C. Bảng tóm tắt phân công theo thành viên

| Thành viên (MSSV) | Chạy NGAY (không cần đợi) | Chạy SAU (và điều kiện đợi) | Stage 5 & Báo cáo ACL 4 trang |
| :--- | :--- | :--- | :--- |
| **Phạm Chấn Khoa** (`24122038`) | **Stage 1 — ĐÃ XONG** (`v1→v3`, 4.32h GPU, dataset `phmchnkhoa/tagrag-artifacts-v1-v3` đã public) | Không còn phụ thuộc chặn — có thể chạy `stage5_audit_ocr_merges.py` (CPU) ngay | Sec. 4 (Method, Incremental DAG, OCR Audit) & đóng gói Google Drive (Sec. 9) |
| **Cái Hoàng Bảo Kin** (`24122040`) | **Stage 3 — LightRAG** (`~9–11h` GPU, 1–2 phiên resume) | `stage4_build_efficiency_table.py` (CPU) *(đợi đủ Stage 2–3 trên `main`)* | Sec. 5 (Setup & Baselines) & bảng Performance–Efficiency |
| **Trần Trung Hiếu** (`24122033`) | **Stage 2 — `NaiveRAG` + `TagRAG`** (`~1.5–2.0h` GPU, gắn **`phmchnkhoa/tagrag-artifacts-v1-v3`**) | **Stage 4 — Judge 2** (`~2.0h` GPU, *đợi đủ 8/8 `outputs/inference/*`*) | `stage5_kaggle_tagrag_hybrid.ipynb` (`~25p` GPU) & phần Ablation + Graph Analysis |
| **Lê Gia Khánh** (`24122005` — Nhóm trưởng) | Chốt cấu hình Judge 2 & kiểm tra cờ `CPU_ONLY=False`, `LIMIT_QUESTIONS=0` trong Stage 4 | **Stage 4 — Layer 1 + Judge 1 (`qwen14b`)** (`~2.5h` GPU, *đợi đủ 8/8 `outputs/inference/*`*) + gom phiếu `outputs/evaluation/*` | `stage5_analyze_results.py`, 4–6 case studies đối chiếu bản in CV04, đồng bộ & biên dịch `LM40_Report.pdf` (4 trang ACL) |

### Lưu ý kỹ thuật trước khi bấm chạy
- **Cấu hình Kaggle chung:** `Accelerator = GPU T4 × 2` và `Internet = ON` (tất cả notebook tự clone `LGKAI/TagRAG` nhánh `main`).
- **Stage 3 (Kin — Resume):** nếu phiên 1 gần chạm giới hạn 12h, tải checkpoint `artifacts/lightrag/` về làm Kaggle Dataset Input cho phiên 2 và điền lại `RESUME_PRIOR_ELAPSED_SEC` + `RESUME_PRIOR_LLM_CALLS` ở Cell 1.
- **Stage 4 (Khánh & Hiếu):** mặc định trong `notebooks/stage4_kaggle_evaluation.ipynb` đang là `CPU_ONLY = True` và `LIMIT_QUESTIONS = 2` — bắt buộc đổi thành **`CPU_ONLY = False`** và **`LIMIT_QUESTIONS = 0`** để chạy đủ 84 câu.

---

## 3. Tổng quan Lộ trình Thực nghiệm (Stage 0 → Stage 5)

Toàn bộ các notebook Kaggle đều chọn **`Accelerator = GPU T4 x2`** và **`Internet = ON`**, tự động `git clone https://github.com/LGKAI/TagRAG.git` (không cần tạo dataset code thủ công).

| Giai đoạn | Nội dung chính | Notebook / Script | Điều kiện đầu vào | Thời lượng GPU ước tính | Trạng thái |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Stage 0** | Tiền xử lý ngữ liệu CV04 dóng hàng chuẩn (129 docs / 746 chunks) + bộ đánh giá 84 câu + tập mở rộng `data/extra/` | `src/stage0_preprocess_corpus.py`<br>`src/stage0_build_eval_dataset.py` | Local CPU | ~20s (CPU) | **Đã xong trên `main`** |
| **Stage 1** | Xây dựng đồ thị tri thức phân cấp TagRAG tăng dần (`v1 → v2 → v3`) & phân tích cấu trúc DAG | `notebooks/stage1_kaggle_tagrag_build.ipynb`<br>`src/stage1_tagrag_builder.py`<br>`src/stage1_analyze_graph.py` | Không cần Input Dataset | 4.32 giờ *(15,543.2s)* | **Đã xong trên `main` (Khoa)** — Dataset `phmchnkhoa/tagrag-artifacts-v1-v3` |
| **Stage 2** | Suy luận TagRAG (`full`, `wo_chain`, `wo_fusion`, `inc_v1_v2`) + Baseline `NaiveRAG` *(tự bỏ qua Zero-shot đã có sẵn)* | `notebooks/stage2_kaggle_baselines_and_infer.ipynb`<br>`src/stage2_tagrag_infer.py`<br>`src/stage2_baseline_naiverag.py` | Gắn Kaggle Dataset **`phmchnkhoa/tagrag-artifacts-v1-v3`** | - NaiveRAG: ~30 phút<br>- TagRAG variants: ~1.2–1.5 giờ | **Sẵn sàng chạy ngay (Hiếu)** |
| **Stage 3** | Baseline `LightRAG` (`lightrag-hku`, chế độ `hybrid`, hỗ trợ resume nhiều phiên) | `notebooks/stage3_kaggle_lightrag_baseline.ipynb`<br>`src/stage3_baseline_lightrag.py` | Không cần Input ở phiên 1 *(chạy song song được ngay từ đầu)*; phiên 2 gắn checkpoint `artifacts/lightrag/` nếu chạm 11h | ~9 – 11 giờ *(chia 1–2 phiên)* | **Chạy ngay (Kin)** |
| **Stage 4** | Đánh giá 3 lớp: Lớp 1 tự động (ROUGE-L, BERTScore, BGE-M3, KFR) + Lớp 2 hai Open-Weights Judges đảo vị trí (`Qwen2.5-14B` & Judge 2) + Bảng hiệu quả | `notebooks/stage4_kaggle_evaluation.ipynb`<br>`src/stage4_evaluate.py`<br>`src/stage4_build_efficiency_table.py` | Cần đủ file `outputs/inference/*` từ Stage 2 & Stage 3 trên `main` *(tách chạy song song 2 Judges)* | - Layer 1 + Judge 1 (`qwen14b`): ~2.5 giờ<br>- Judge 2: ~2.0 giờ | **Đợi đủ Stage 2 & 3** (Khánh + Hiếu; bảng hiệu năng: Kin) |
| **Stage 5** | Phân tích định lượng & vẽ biểu đồ (300 DPI), phân tích lỗi định tính đối chiếu bản in, kiểm toán OCR Merge, đề xuất `TagRAG-Hybrid` & hoàn thiện Báo cáo ACL (4 trang) | `notebooks/stage5_kaggle_tagrag_hybrid.ipynb`<br>`src/stage5_tagrag_hybrid.py`<br>`src/stage5_analyze_results.py`<br>`src/stage5_audit_ocr_merges.py` | Cần kết quả Stage 1–4 trên `main` | ~25 phút GPU (Hybrid) + CPU (Analysis & OCR Audit) | **Đợi Stage 1–4** |

---

## 4. Sơ đồ Phụ thuộc để Nhóm Tự Phân Công Song Song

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
       └──► Stage 5 (Aggregate, TagRAG-Hybrid, Analysis, OCR Audit) → Báo cáo ACL (4 trang) & gói nộp (source code/data)
```

> **Gợi ý cho Stage 1 (chạy lâu nhất ~4.5h):** Do thời gian chạy nền dài (~4–5 tiếng trên Kaggle `GPU T4 x2`), nhóm nên thống nhất 1 người bấm **Save Version → Save & Run All (Commit)** trước; trong lúc đợi Stage 1 chạy, các thành viên khác hoàn toàn có thể chạy song song **Stage 2 (NaiveRAG)** và **Stage 3 (LightRAG)** ngay mà không cần chờ đợi.

---

## 5. Quy tắc Git để Cả Nhóm Không Xung Đột

1. **Luôn tạo nhánh riêng theo Stage trước khi push output:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b stage1-build   # hoặc stage2-infer, stage3-lightrag, stage4-eval...
   ```
2. **Không bao giờ dùng `git add -f`** cho các thư mục nặng đã bị ignore (`data/CV04/`, `artifacts/`, `*.zip`, `*.log`).
3. **Chạy toàn bộ unit test (Stage 0 → Stage 5) trước khi push:**
   ```bash
   python -B -m unittest discover -s tests -v
   ```
4. Mỗi thành viên chỉ commit đúng file output thuộc Stage mình chạy rồi merge gọn vào `main`.
