# Kế Hoạch Chia Việc & Quy Trình Thực Nghiệm (4 Thành Viên)

Tài liệu này hướng dẫn cách **chia sẻ dữ liệu**, **setup & chạy từng Stage trên Kaggle GPU `T4 × 2`**, và **phân công nhiệm vụ song song** cho 4 thành viên nhóm TagRAG:

- **Lê Gia Khánh** (`24122005`) — **Chạy Stage 1 đầu tiên** + Stage 5 (Hybrid v1, phân tích định lượng, OCR audit) & tổng hợp Báo cáo/Slide
- **Trần Trung Hiếu** (`24122033`) — **Chạy Stage 3 (LightRAG Baseline)** song song ngay từ Ngày 1
- **Phạm Chấn Khoa** (`24122038`) — **Chạy Stage 2 (TagRAG Inference & Ablations)** + **Stage 4 (Judge 1 `Qwen2.5-14B`)**
- **Cái Hoàng Bảo Kin** (`24122040`) — **Chạy Stage 2 (NaiveRAG)** song song ngay từ Ngày 1 + **Stage 6 (TagRAG-Hybrid v2)** + **Stage 4 (Judge 2 `Aya-8B`)**

---

## 1. Hướng dẫn Chia sẻ Dữ liệu

### A. Dữ liệu ĐÃ CÓ SẴN trên GitHub (`main`) — chỉ cần `git pull`
Mọi thành viên chạy Stage 1 → Stage 6 trên Kaggle **KHÔNG cần tải thư mục gốc `van_tho_han_viet/` (~1.5 GB)**, vì các tập ngữ liệu đã tiền xử lý và bộ câu hỏi đánh giá đã nhẹ (< 6 MB) và nằm sẵn trên `main`:
- `data/processed/corpus_chunks.jsonl` (746 chunks) & `corpus_docs.jsonl` (129 docs)
- `data/eval/questions.jsonl` (84 câu hỏi, 99 `key_facts`)
- `data/extra/` (`VPO_04` + `EXT_01` + 16 câu hỏi mở rộng)
- `outputs/inference/zeroshot.jsonl` & `zeroshot_stats.json` (Zero-shot không dùng corpus nên đã có sẵn 84/84 câu hợp lệ)

### B. Dữ liệu cần chia sẻ qua Kaggle Dataset / Google Drive
1. **Sau khi Khánh chạy xong Stage 1 (BẮT BUỘC cho Stage 2):**
   - Tải output `tagrag_artifacts_v1_v3.zip` từ Kaggle (gồm `artifacts/tagrag_v1`, `tagrag_v2`, `tagrag_v3` và `outputs/graph/*`).
   - Upload thành **1 Kaggle Dataset** tên **`tagrag-artifacts-v1-v3`** (bật Public hoặc Share Collaborators cho Hiếu, Khoa, Kin) + lưu 1 bản dự phòng lên Google Drive nhóm.
   - Commit thư mục `outputs/graph/*` (chỉ vài trăm KB) lên GitHub `main`.
2. **Thư mục gốc `data/van_tho_han_viet/` (~1.5 GB — TÙY CHỌN):**
   - Upload nén lên Google Drive chung của nhóm để đối chiếu bản in PDF hoặc chạy lại Stage 0 khi cần (đã được `.gitignore` chặn commit nhầm lên GitHub).

---

## 2. Hướng dẫn Setup & Chạy Stage 1 trên Kaggle (Lê Gia Khánh)

Notebook `notebooks/stage1_kaggle_tagrag_build.ipynb` đã được thiết kế **tự động `git clone https://github.com/LGKAI/TagRAG.git`**, nên Khánh **KHÔNG cần upload hay gắn bất kỳ Kaggle Input Dataset nào**.

### Bước 1: Import & Cấu hình Notebook trên Kaggle
1. Vào Kaggle → **Code → + New Notebook → File → Import Notebook** → chọn file `notebooks/stage1_kaggle_tagrag_build.ipynb`.
2. Mở bảng **Session Options** (cột bên phải):
   - **Accelerator:** chọn **`GPU T4 x2`** (bắt buộc để chạy 2 replica vLLM song song trên GPU 0 & GPU 1).
   - **Internet:** bật **ON**.
   - **Persistence:** có thể để *Files only* hoặc mặc định (cuối Cell 6 notebook đã tự đóng gói toàn bộ kết quả ra `/kaggle/working/tagrag_artifacts_v1_v3.zip`).
   - *(Khuyên dùng để tải model HuggingFace nhanh hơn)*: vào **Add-ons → Secrets**, thêm `HF_TOKEN` (nếu có); không có vẫn chạy bình thường.

### Bước 2: Chạy (Khuyến nghị chạy nền bằng Save & Run All)
1. Kiểm tra đầu **Cell 1**: `RUN_PILOT = False`, `RUN_FULL_INCREMENTAL = True`.
2. Nhấn **Save Version → Save & Run All (Commit)** rồi đóng tab để Kaggle tự chạy nền (ước tính **~4.2 – 5.0 giờ** cho toàn bộ 746 chunks qua 3 vòng tăng dần `v1 → v2 → v3` + phân tích DAG `stage1_analyze_graph.py`).
3. Theo dõi log:
   - Cell 1: clone repo `LGKAI/TagRAG`, xác nhận `746 chunks loaded`.
   - Cell 2–3: 2 server `Qwen/Qwen3-4B` khởi động trên `:8000` & `:8001`, sanity check pass không rò `<think>`.
   - Cell 5: chạy `stage1_tagrag_builder.py --mode incremental` lần lượt `v1_vpo01` (63 chunks) → `v2_add_vpo02` (+218 chunks) → `v3_add_vpo03` (+465 chunks).
   - Cell 6: tự chạy `stage1_analyze_graph.py` và nén file `/kaggle/working/tagrag_artifacts_v1_v3.zip`.

### Bước 3: Bàn giao Output Stage 1 cho nhóm
1. Khi phiên Kaggle báo **Succeeded**, vào tab **Output** của phiên đó:
   - Cách nhanh nhất trên Kaggle: bấm nút **New Dataset** trực tiếp từ Output (hoặc tải `tagrag_artifacts_v1_v3.zip` về rồi upload thành Dataset **`tagrag-artifacts-v1-v3`**) và share cho 3 bạn còn lại.
   - Tải `tagrag_artifacts_v1_v3.zip` về máy local, giải nén `outputs/graph/*` vào `Project1_TagRAG/outputs/graph/` (giữ `artifacts/tagrag_v1..v3` ở local để dự phòng, `.gitignore` tự bỏ qua `artifacts/`).
   - Push `outputs/graph/*` lên `main` và báo Khoa chạy Stage 2!

---

## 3. Lịch Chạy Song Song & Phân Công Cho 4 Thành Viên

Tận dụng tối đa quota **30 giờ GPU `T4 × 2`/tuần** trên 4 tài khoản Kaggle riêng biệt:

```text
NGÀY 1 (3 người chạy SONG SONG ngay lập tức — không ai phải đợi ai!)
  ├── Khánh : Stage 1 — Build TagRAG v1→v3 + DAG Analysis (~4.5h)  ──► Xuất Kaggle Dataset `tagrag-artifacts-v1-v3`
  ├── Hiếu  : Stage 3 — LightRAG Baseline (~9–11h, chia 2 phiên)   ──► Push `outputs/inference/lightrag.*`
  └── Kin   : Stage 2 (NaiveRAG only: RUN_TAGRAG=False, ~30p)      ──► Push `outputs/inference/naiverag.*`

NGÀY 2 (Ngay sau khi Khánh xong Stage 1 & gắn Kaggle Dataset `tagrag-artifacts-v1-v3`)
  ├── Khoa  : Stage 2 — TagRAG Full + Ablations (RUN_NAIVERAG=False, ~1.2h) ──► Push `outputs/inference/tagrag_*.jsonl`
  ├── Khánh : Stage 5 — TagRAG-Hybrid v1 (~25p) + OCR Merge Audit (CPU)     ──► Push `tagrag_hybrid.*` & `ocr_merge_audit.*`
  └── Kin   : Stage 6 — TagRAG-Hybrid v2 + ablation (~35p)                  ──► Push `tagrag_hybrid_v2*`

NGÀY 3 (Khi đủ toàn bộ file inference trên `main` — Chia đôi 2 Judges chạy SONG SONG!)
  ├── Khoa  : Stage 4 — Layer 1 Auto Metrics + Judge 1 (`Qwen2.5-14B`, ~2.5h)
  ├── Kin   : Stage 4 — Judge 2 (`Aya-8B`, ~2.0h)
  ├── Hiếu  : Kiểm chứng định tính case study đối chiếu bản in PDF gốc + kiểm tra bảng hiệu quả
  └── Khánh : Chạy `stage4_evaluate.py --stage aggregate` + `stage5_analyze_results.py` (CPU) → Cập nhật Report (4 tr) & Slide (20 tr)
```

### Bảng phân công chi tiết từng thành viên

| Thành viên | Nhiệm vụ & Notebook phụ trách | Thiết lập quan trọng trên Kaggle (`GPU T4 x2`, Internet `ON`) | Output cần đẩy lên GitHub |
| :--- | :--- | :--- | :--- |
| **Lê Gia Khánh**<br>(`24122005`) | 1. **Stage 1:** `stage1_kaggle_tagrag_build.ipynb` *(chạy đầu tiên)*<br>2. **Stage 5:** `stage5_kaggle_tagrag_hybrid_v1.ipynb`<br>3. Tổng hợp `stage4_evaluate.py --stage aggregate`, `stage5_analyze_results.py`, `stage5_audit_ocr_merges.py`, Report & Slide | Stage 1: **KHÔNG cần Input Dataset**. Chạy xong tạo Kaggle Dataset `tagrag-artifacts-v1-v3`. | `outputs/graph/*`<br>`outputs/inference/tagrag_hybrid.*`<br>`outputs/evaluation/eval_*`<br>`outputs/analysis/*`<br>`report/` |
| **Trần Trung Hiếu**<br>(`24122033`) | 1. **Stage 3:** `stage3_kaggle_lightrag_baseline.ipynb` *(chạy ngay Ngày 1)*<br>2. Đối chiếu case study bản in PDF cho phần phân tích định tính | **KHÔNG cần Input Dataset** ở phiên 1. Vì 746 chunks mất ~9–11h, nếu gần chạm 11h tải checkpoint `artifacts/lightrag/` làm Input cho phiên 2 để tự resume (điền `RESUME_PRIOR_ELAPSED_SEC` và `RESUME_PRIOR_LLM_CALLS` ở Cell 1). | `outputs/inference/lightrag.jsonl`<br>`outputs/inference/lightrag_stats.json` |
| **Phạm Chấn Khoa**<br>(`24122038`) | 1. **Stage 2 (TagRAG):** `stage2_kaggle_baselines_and_infer.ipynb` *(sau khi Khánh xong Stage 1)*<br>2. **Stage 4 (Judge 1):** `stage4_kaggle_evaluation.ipynb` (chỉ chạy `Qwen2.5-14B` + Layer 1) | Stage 2: Gắn Dataset **`tagrag-artifacts-v1-v3`**, đặt `RUN_TAGRAG = True`, `RUN_NAIVERAG = False` (Kin đã chạy NaiveRAG).<br>Stage 4: đặt `CPU_ONLY = False`, `LIMIT_QUESTIONS = 0`, chạy phần Layer 1 + Judge 1 (`qwen14b`). | `outputs/inference/tagrag_full.jsonl`<br>`tagrag_wo_chain.jsonl`, `tagrag_wo_fusion.jsonl`<br>`tagrag_inc_v1_v2.jsonl`, `tagrag_infer_stats.json`<br>`outputs/efficiency/*`<br>`outputs/evaluation/eval_auto_metrics.json`, `judge_qwen14b_*.jsonl` |
| **Cái Hoàng Bảo Kin**<br>(`24122040`) | 1. **Stage 2 (NaiveRAG):** `stage2_kaggle_baselines_and_infer.ipynb` *(chạy ngay Ngày 1)*<br>2. **Stage 6:** `stage6_kaggle_tagrag_hybrid_v2.ipynb` *(sau khi Khoa xong Stage 2)*<br>3. **Stage 4 (Judge 2):** `stage4_kaggle_evaluation.ipynb` (chỉ chạy `Aya-8B`) | NaiveRAG (Ngày 1): **KHÔNG cần Input Dataset**, đặt `RUN_TAGRAG = False`, `RUN_NAIVERAG = True` ở Cell 1 (~30p xong!).<br>Stage 6 & Judge 2: tự clone `main`, không cần Input Dataset. | `outputs/inference/naiverag.jsonl`<br>`naiverag_stats.json`<br>`outputs/inference/tagrag_hybrid_v2*`<br>`outputs/evaluation/judge_aya8b_*.jsonl` |

---

## 4. Quy tắc Git để Cả Nhóm Không Xung Đột

1. **Luôn tạo nhánh riêng theo Stage/Tên trước khi push output:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b stage1-khanh   # hoặc stage3-hieu, stage2-khoa, stage6-kin
   ```
2. **Không bao giờ dùng `git add -f`** cho các thư mục nặng đã bị ignore (`data/van_tho_han_viet/`, `artifacts/`, `*.zip`, `*.log`).
3. **Chạy kiểm tra nhanh trước khi push:**
   ```bash
   python -B -m unittest discover -s tests -v
   ```
4. Mỗi thành viên chỉ commit đúng file output thuộc phần việc của mình rồi mở PR / báo Khánh merge vào `main`.
