# Kế hoạch Chia việc & Quy trình Chạy lại Pipeline v2 (4 Thành viên)

Tài liệu này hướng dẫn chi tiết cách **chia sẻ dữ liệu**, **phân công chạy Kaggle GPU T4×2 song song**, và **quy tắc Git** cho 4 thành viên sau khi toàn bộ ngữ liệu 3 bộ sách Hán–Việt đã được nâng cấp lên **bản dóng hàng chuẩn 100% CV04 (`v2_aligned_cv04`: 129 docs, 746 chunks, 9.557 dòng song song, 544 tác phẩm)**.

---

## 1. Hướng dẫn Chia sẻ Dữ liệu (Cực gọn — Không cần gửi 1.5 GB ngay!)

### A. Dữ liệu ĐÃ CÓ SẴN trên GitHub (`main`) — chỉ cần `git pull`
Tất cả thành viên chạy Stage 1 → Stage 6 trên Kaggle **KHÔNG CẦN tải bộ `van_tho_han_viet` (1.5 GB)**, vì các tập đã tiền xử lý và kiểm chứng đã nhẹ (< 6 MB) và được commit thẳng lên `main`:
- `data/processed/corpus_chunks.jsonl` (746 chunks) & `corpus_docs.jsonl` (129 docs)
- `data/eval/questions.jsonl` (84 câu hỏi, đã khớp `source_doc_ids` mới)
- `data/extra/` (`VPO_04` + `EXT_01` + 16 câu hỏi mở rộng)
- `outputs/inference/zeroshot.jsonl` & `zeroshot_stats.json` (giữ nguyên vì Zero-shot không đọc corpus)

### B. Những gì CẦN chia sẻ ngoài GitHub (Google Drive / Kaggle Dataset)
1. **Kho gốc `data/van_tho_han_viet/` (~1.5 GB — TÙY CHỌN cho việc đối chiếu bản in / chạy lại Stage 0):**
   - **Cách share nhanh nhất:** Nén `data/van_tho_han_viet/` thành 1 file `van_tho_han_viet_cv04.zip` (hoặc upload thẳng lên **Google Drive dùng chung của nhóm**, cấu trúc giữ nguyên `CV04_VPO_01`, `CV04_VPO_02`, `CV04_VPO_03`, `raw_data`, `docs`, `CV04_Report.pdf`).
   - Thành viên nào cần tra cứu lại bản in PDF hoặc chạy lại `python src/stage0_preprocess_corpus.py` chỉ cần giải nén vào `Project1_TagRAG/data/van_tho_han_viet/` (đã được `.gitignore` chặn commit nhầm).
2. **Artifacts đồ thị TagRAG sau khi chạy xong Stage 1 (`tagrag_artifacts_v1_v3_v2corpus.zip`, ~150–250 MB — BẮT BUỘC cho Stage 2):**
   - Người chạy **Stage 1** sau khi xong `stage1_kaggle_tagrag_build.ipynb` sẽ tạo thành **Kaggle Dataset** (đặt quyền *Public* hoặc *Collaborators* cho 3 bạn còn lại, tên gợi ý: `tagrag-artifacts-v2-aligned`) **VÀ** backup 1 bản lên Google Drive nhóm.
   - Người chạy **Stage 2** chỉ cần bấm **Add Input → Datasets → `tagrag-artifacts-v2-aligned`** ngay trên Kaggle (không mất thời gian upload/download!).

---

## 2. Phân công Nhiệm vụ cho 4 Thành viên (Tối ưu Quota Kaggle T4×2)

Mỗi tài khoản Kaggle có **30 giờ GPU T4×2 / tuần**. Ta tận dụng chạy **song song ngay lập tức từ Ngày 1**:

### Sơ đồ phụ thuộc (Parallel Tracks)

```text
[Đã xong trên main: Stage 0 v2 + Zero-shot]
       │
       ├──► (NGÀY 1 - Song song 1) Thành viên 1: Stage 1 Build TagRAG v1→v3 (~4.5h GPU)
       │          └──► Xuất Kaggle Dataset `tagrag-artifacts-v2-aligned` + push outputs/graph/
       │                    │
       │                    ├──► (NGÀY 2) Thành viên 2: Stage 2 TagRAG Infer + Ablation (~1.2h GPU)
       │                    │              + Stage 5 Hybrid v1 (~15m GPU)
       │                    │
       │                    └──► (NGÀY 2) Thành viên 3: Stage 2 NaiveRAG (có thể chạy từ NGÀY 1!)
       │                                   + Stage 6 Hybrid v2 (~20m GPU, sau khi có Stage 2)
       │
       └──► (NGÀY 1 - Song song 2) Thành viên 4: Stage 3 LightRAG Baseline (~9–11h GPU, chia 2 phiên resume)
                                         │
                                         ▼
       (NGÀY 3 - Khi đủ 10–11 file inference trên main)
       ├──► Thành viên 1 + Thành viên 2: Chia đôi Stage 4 Judges (1 người chạy Qwen2.5-14B, 1 người chạy Aya-8B!)
       └──► Thành viên 3 + Thành viên 4: Chạy Stage 5 Analysis + OCR Audit (CPU) & cập nhật Report (4 trang) + Slide (20 trang)
```

### Bảng phân công cụ thể

| Thành viên | Vai trò chính | Notebook / Script phụ trách | Thời lượng GPU ước tính | Output cần push lên GitHub |
| :--- | :--- | :--- | :---: | :--- |
| **Phạm Chấn Khoa** (`24122038`) | **Stage 1: Build TagRAG v1→v3** + Phân tích DAG & Judge 1 | `notebooks/stage1_kaggle_tagrag_build.ipynb`<br>`src/stage1_analyze_graph.py`<br>`notebooks/stage4_kaggle_evaluation.ipynb` *(Judge `qwen14b`)* | ~4.5h (Stage 1)<br>~2.5h (Judge 1) | `outputs/graph/*`<br>Kaggle Dataset `tagrag-artifacts-v2-aligned`<br>`outputs/evaluation/judge_qwen14b_*.jsonl` |
| **Trần Trung Hiếu** (`24122033`) | **Stage 3: LightRAG Baseline** *(chạy song song ngay Ngày 1)* | `notebooks/stage3_kaggle_lightrag_baseline.ipynb`<br>`src/stage3_baseline_lightrag.py` | ~9–11h *(chia 2 phiên Kaggle, tự resume)* | `outputs/inference/lightrag.jsonl`<br>`outputs/inference/lightrag_stats.json` |
| **Cái Hoàng Bảo Kin** (`24122040`) | **Stage 2: NaiveRAG** *(chạy ngay Ngày 1)* + **Stage 6: TagRAG-Hybrid v2** + **Judge 2 (`aya8b`)** | `notebooks/stage2_kaggle_baselines_and_infer.ipynb` *(chế độ NaiveRAG)*<br>`notebooks/stage6_kaggle_tagrag_hybrid_v2.ipynb`<br>`notebooks/stage4_kaggle_evaluation.ipynb` *(Judge `aya8b`)* | ~0.5h (NaiveRAG)<br>~0.5h (Hybrid v2)<br>~2.0h (Judge 2) | `outputs/inference/naiverag.*`<br>`outputs/inference/tagrag_hybrid_v2*`<br>`outputs/evaluation/judge_aya8b_*.jsonl` |
| **Lê Gia Khánh** (`24122005`) | **Stage 2: TagRAG Infer & Ablations** + **Stage 5: Hybrid v1, Quantitative Analysis & OCR Audit** + **Tổng hợp Report & Slide** | `notebooks/stage2_kaggle_baselines_and_infer.ipynb` *(TagRAG variants)*<br>`notebooks/stage5_kaggle_tagrag_hybrid_v1.ipynb`<br>`src/stage4_build_efficiency_table.py`<br>`src/stage5_analyze_results.py`<br>`src/stage5_audit_ocr_merges.py` | ~1.2h (Stage 2)<br>~0.4h (Hybrid v1)<br>CPU (Stage 5 + Report/Slide) | `outputs/inference/tagrag_*.jsonl`<br>`outputs/efficiency/*`<br>`outputs/analysis/*`<br>`outputs/evaluation/eval_summary.json`, `eval_report.md`<br>`report/report.pdf` (4 tr) & `report/slide.pdf` (20 tr) |

> **Mẹo tăng tốc gấp đôi ở Stage 4:** Notebook `stage4_kaggle_evaluation.ipynb` hỗ trợ chạy riêng từng giám khảo (`--stage judge1` cho `Qwen2.5-14B` và `--stage judge2` cho `Aya-8B`), sau đó 1 người kéo cả 2 bộ file `judge_*.jsonl` về chạy `--stage aggregate` trên CPU trong 5 giây!

---

## 3. Lưu ý Quan trọng khi Chạy Kaggle cho Ngữ liệu v2 (746 chunks)

1. **Quy mô tăng từ 543 → 746 chunks (+37%):**
   - Stage 1 Build (`v1→v3`) sẽ mất khoảng **4.2 – 5.0 giờ** trên Kaggle `GPU T4 × 2` (vẫn dư sức trong giới hạn 12 giờ/phiên của Kaggle).
   - Stage 3 LightRAG có thể mất **~9–11 giờ** — **bắt buộc bật checkpoint/resume** (đã có sẵn trong `stage3_kaggle_lightrag_baseline.ipynb`); nếu gần chạm 11h, lưu output zip rồi chạy tiếp phiên 2.
2. **Không cần chạy lại Zero-shot:**
   - `outputs/inference/zeroshot.jsonl` đã có sẵn trên `main` và hợp lệ 100% vì Zero-shot không sử dụng ngữ liệu. Trong `stage2_kaggle_baselines_and_infer.ipynb`, có thể bỏ qua cell Zero-shot hoặc để script tự skip nếu file đã đủ 84 câu.
3. **Chạy unit test trước khi push:**
   ```bash
   python -B -m unittest discover -s tests -v
   ```

---

## 4. Quy tắc Git để Nhóm Không Xung Đột (Zero-Conflict Workflow)

1. **Luôn tạo nhánh theo Stage/Tên trước khi push output mới:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b v2/stage1-khoa   # hoặc v2/stage3-hieu, v2/stage6-kin, v2/stage2-khanh
   ```
2. **Không bao giờ `git add -f` các thư mục đã bị ignore** (`data/van_tho_han_viet/`, `artifacts/`, `*.zip`, `*.log`).
3. **Mỗi thành viên chỉ sửa/thêm đúng file output của Stage mình phụ trách** (`outputs/graph/`, `outputs/inference/lightrag.*`, `outputs/inference/naiverag.*`, `outputs/evaluation/judge_qwen14b_*`...) để merge vào `main` sạch 100% không conflict.
4. Nếu cần xem lại số liệu v1 cũ để đối chiếu trước/sau khi sửa lỗi dóng hàng:
   ```bash
   git show archive/v1-pre-alignment:outputs/evaluation/eval_report.md
   ```
