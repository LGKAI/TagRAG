# LM40 — Tổng quan đồ án TagRAG

LM40 là mã đề tài cuối kỳ. CV04 là bộ dữ liệu Hán–Việt nhóm xây dựng từ giữa kỳ. [Đánh giá bổ sung](HUMAN_EVALUATION.md) gồm 24 câu do AI chấm và 6 câu do một thành viên chấm đối chiếu.

Tài liệu tổng hợp toàn diện về **mục tiêu nghiên cứu**, **dữ liệu chuẩn CV04**, **8 phương pháp tái hiện + 1 phương pháp cải tiến**, **lộ trình Stage 0 → Stage 5**, **ước tính thời lượng GPU** và **mức độ phụ thuộc song song** để cả nhóm thống nhất trước khi phân công chạy thực nghiệm.

---

## 1. Thông tin chung & Câu hỏi nghiên cứu

- **Bài báo gốc:** *TagRAG: Tag-guided Hierarchical Knowledge Graph Retrieval-Augmented Generation* — Wenbiao Tao, Xinyuan Li, Yunshi Lan, Weining Qian (ECNU), **Findings of ACL 2026**, pp. 6434–6456 (CORE A* / Scopus Q1).
- **Thành viên nhóm:** Lê Gia Khánh (`24122005`), Trần Trung Hiếu (`24122033`), Phạm Chấn Khoa (`24122038`), Cái Hoàng Bảo Kin (`24122040`).
- **Backbone cố định cho toàn bộ thực nghiệm:** Generator `Qwen/Qwen3-4B` (`enable_thinking=false`) + Embedding `BAAI/bge-m3` trên **Kaggle GPU `T4 × 2`**.
- **Sản phẩm nộp cuối kỳ (đề tài mã LM):** Báo cáo ACL 4 trang (`report/`) + mã nguồn & dữ liệu (`src/`, `notebooks/`, `data/`, `outputs/`). **Không có seminar / slide.**

| Câu hỏi nghiên cứu | Bằng chứng thực nghiệm cần thu thập |
| :--- | :--- |
| **RQ1.** Khi nào TagRAG hỗ trợ tổng hợp tốt hơn và khi nào bỏ sót dữ kiện cục bộ? | So sánh `TagRAG Full` với `Zero-shot`, `NaiveRAG`, `LightRAG` theo nhóm câu hỏi A/B và phạm vi sách (`VPO_01..03`, `CROSS`); đối chiếu câu trả lời với văn bản nguồn. |
| **RQ2.** Chuỗi nhãn phân cấp (Chain) và Hợp nhất tri thức (Knowledge Fusion) đóng góp ra sao? | So sánh `TagRAG Full` với 2 cấu hình ablation `w/o Chain` và `w/o Fusion` trên cùng ngân sách ngữ cảnh `3,200` tokens. |
| **RQ3.** Mở rộng kho tài liệu tăng dần ảnh hưởng thế nào đến chất lượng và chi phí? | So sánh 3 vòng tích lũy `v1` (63 chunks) → `v2` (281 chunks) → `v3` (746 chunks) về chất lượng trả lời, thời gian lập chỉ mục và độ trễ truy vấn. |
| **RQ4.** Gộp nhãn gần dấu xử lý nhiễu OCR và gây nhầm tên riêng ra sao? | Kiểm toán các quy tắc gộp nhãn (`stage5_audit_ocr_merges.py`), truy vết đoạn nguồn và đề xuất phương pháp kết hợp `TagRAG-Hybrid`. |

---

## 2. Dữ liệu & Cấu trúc `data/` (Chuẩn Dóng Hàng CV04 100%)

### Vì sao `data/CV04/` nặng ~1.32 GB nhưng trên GitHub (`data/processed/`) chỉ ~5.8 MB?
- Trong `data/CV04/` (`1,321.8 MB`, đã chặn commit bởi `.gitignore`), hơn 99% dung lượng là **ảnh chụp scan trang sách (`.png`: 977.6 MB)**, **3 file PDF gốc (`166.8 MB`)**, và **JSON tọa độ khung chữ OCR (`172.0 MB`)**.
- Toàn bộ bảng dóng hàng chuẩn 4 cột (`04_dong_hang/VPO_0X_parallel.tsv` — **544 tác phẩm / 9.557 dòng / 12.199 hiệu đính bản in**) chỉ nặng **1.5 MB**.
- **Stage 0 (`src/stage0_preprocess_corpus.py`)** đã chạy hoàn tất, trích xuất **100.00% (`22.398/22.398` ô chữ tiếng Việt)** từ 3 bộ TSV dóng hàng cộng toàn bộ phần tiểu dẫn, tiểu sử, lý luận và chú thích học thuật không trùng lặp (**448.992 từ sạch**) thành 2 file văn bản thuần UTF-8 nhẹ (~5.8 MB) đẩy sẵn lên `main`. Do LLM/TagRAG chỉ đọc văn bản thuần, các thành viên chạy Kaggle **không cần tải 1.32 GB ảnh/PDF** mà chỉ cần `git clone` nhánh `main`.

### Chi tiết 3 thư mục dữ liệu đã chuẩn hóa & đẩy đủ trên `main`

| Thư mục | Danh sách file chuẩn hóa | Quy mô & Trạng thái kiểm chứng | Vai trò trong Stage 1–5 |
| :--- | :--- | :--- | :--- |
| **`data/processed/`** | `corpus_docs.jsonl` (2.66 MB)<br>`corpus_chunks.jsonl` (3.14 MB)<br>`corpus_stats.json`, `corpus_report.md` | **129 docs / 746 chunks** (`VPO_01`: 63, `VPO_02`: 218, `VPO_03`: 465; TB `660.1` từ/chunk, min `132`, max `932`). Khớp **100.00%** `22.398/22.398` ô dóng hàng CV04. | Đầu vào **chính** cho Stage 1, 2, 3, 5. |
| **`data/eval/`** | `eval_questions.jsonl`<br>`eval_report.md` | **84 câu hỏi** (60 Group A tổng hợp + 24 Group B có đáp án tham chiếu & **99 `key_facts`**). Chạy `stage0_build_eval_dataset.py --verify` đạt **PASS (0 lỗi, 0 cảnh báo)**. | Bộ đánh giá **chính** cho Stage 2, 3, 4, 5. |
| **`data/extra/`** | `extra_vpo04_{docs,chunks}.jsonl`<br>`extra_ext01_{docs,chunks}.jsonl`<br>`extra_questions.jsonl`, `extra_stats.json`<br>`extra_eval_verify.json`, `extra_report.md` | `VPO_04` (*Truyền kỳ mạn lục*, 20 docs / 91 chunks) + `EXT_01` (*AI/NLP*, 12 docs / 59 chunks) + 16 QA mở rộng (**PASS 100%**). | **Nguồn mở rộng dự phòng** (chưa dùng trong Stage 1–5). |

---

## 3. Danh sách Phương pháp Thực nghiệm (8 cấu hình Stage 1–4 + 1 đề xuất Stage 5)

Trong bài báo gốc TagRAG (ACL 2026), tác giả so sánh với nhiều hệ Graph-RAG (gồm cả Microsoft GraphRAG, HippoRAG, KAG...). Để phù hợp định hướng môn học (không yêu cầu chạy full toàn bộ baseline nặng của bài báo, tập trung phân tích sâu trên dữ liệu & mô hình mới) và giới hạn GPU miễn phí trên Kaggle `T4 × 2`, nhóm chọn **3 baseline đại diện cho 3 thế hệ RAG** kết hợp **5 cấu hình của TagRAG** (tổng **8 cấu hình × 84 câu = 672 câu trả lời** ở Stage 1–4) và **1 phương pháp cải tiến** ở Stage 5:

1. **`Zero-shot LLM`** *(Baseline 1 — không dùng RAG)*: đưa thẳng 84 câu hỏi cho `Qwen/Qwen3-4B` tự trả lời bằng tri thức sẵn có (làm mốc sàn). **Đã có sẵn trên `main`** (`outputs/inference/zeroshot.jsonl`) và không cần chạy lại vì Zero-shot không đọc 3 quyển sách trong khi 84 câu hỏi và model giữ nguyên 100%.
2. **`NaiveRAG`** *(Baseline 2 — RAG vector truyền thống)*: truy xuất dense top-$k$ đoạn văn gốc bằng `BAAI/bge-m3` trong trần `3,200` tokens (Stage 2a).
3. **`LightRAG`** *(Baseline 3 — đối thủ Graph-RAG hiện đại)*: `lightrag-hku` chế độ `hybrid` trên toàn bộ 746 chunks để đối sánh chất lượng và tốc độ xây đồ thị (Stage 3).
4. **`TagRAG Full (v3)`** *(Phương pháp chính của bài báo)*: đồ thị phân cấp hoàn chỉnh trên cả 3 bộ sách (`VPO_01..03`), bật đầy đủ Chain Integration và Knowledge Fusion (Stage 2b).
5. **`TagRAG w/o Chain`** *(Ablation 1)*: tắt tích hợp chuỗi phân cấp DAG, chỉ giữ các nút miền mục tiêu (Stage 2b).
6. **`TagRAG w/o Fusion`** *(Ablation 2)*: tắt Knowledge Fusion, dùng mô tả thô chưa hợp nhất của nút miền (Stage 2b).
7. **`TagRAG v1`** *(Incremental vòng 1)*: đồ thị chỉ nạp `VPO_01` (63 chunks) (Stage 2b).
8. **`TagRAG v2`** *(Incremental vòng 2)*: đồ thị cập nhật tăng dần `VPO_01 + VPO_02` (281 chunks) (Stage 2b).
9. **`TagRAG-Hybrid`** *(Đề xuất cải tiến của nhóm — Stage 5)*: ghép ngữ cảnh tóm tắt phân cấp từ `TagRAG Full` với các đoạn nguồn truy xuất từ `NaiveRAG` trong đúng trần `3,200` tokens nhằm vừa giữ khả năng tổng hợp toàn cục vừa khắc phục sót dữ kiện cục bộ.

---

## 4. Tổng hợp Lộ trình Stage 0 → Stage 5 (Vai trò, Thời gian & Phụ thuộc)

| Stage | Vai trò so với bài báo & Mục đích chính | Ước tính thời gian (`Kaggle T4 × 2`) | Phụ thuộc / Khả năng chạy độc lập |
| :--- | :--- | :---: | :--- |
| **Stage 0**<br>*(Tiền xử lý & Bộ đánh giá)* | Tiền xử lý 3 bộ sách CV04 (`129 docs / 746 chunks`), kiểm chứng 84 câu hỏi (`99 key_facts`) & 21 unit test. | **~20 giây** *(CPU)* | **ĐÃ XONG trên `main`.** Đầu vào chung cho toàn bộ Stage 1–5. |
| **Stage 1**<br>*(Tái hiện Pha 1 TagRAG — Construction)* | Trích xuất Object Tags (`Vo, Eo`), gộp biến thể OCR, dựng DAG chống chu trình (`Vd, Ed`), Knowledge Fusion & cập nhật tăng dần `v1 → v2 → v3` + phân tích DAG (`stage1_analyze_graph.py`). | **~4.5 – 5.0 giờ**<br>*(1 phiên duy nhất — không cần chia nhỏ)* | **Chạy ĐỘC LẬP ngay từ đầu** (chỉ cần Stage 0 trên `main`).<br>→ Xuất Kaggle Dataset **`tagrag-artifacts-v1-v3`** cho Stage 2b. |
| **Stage 2**<br>*(Tái hiện Pha 2 TagRAG + Ablations + Baselines)* | - **2a (`NaiveRAG`):** Baseline Dense Retrieval.<br>- **2b (`TagRAG`):** Suy luận `Full`, `w/o Chain`, `w/o Fusion`, `v1/v2`.<br>*(Tự bỏ qua `Zero-shot` đã có đủ 84 câu).* | - **2a (`NaiveRAG`):** **~30 phút**<br>- **2b (`TagRAG`):** **~1.2 giờ** | - **2a (`NaiveRAG`):** **Chạy ĐỘC LẬP ngay từ đầu** (`RUN_TAGRAG=False`).<br>- **2b (`TagRAG`):** **PHỤ THUỘC Stage 1** (cần gắn `tagrag-artifacts-v1-v3`). |
| **Stage 3**<br>*(Tái hiện Baseline Graph-RAG — LightRAG)* | Index toàn bộ 746 chunks và sinh 84 câu trả lời bằng `LightRAG` (`hybrid`), đo chi phí xây dựng & độ trễ truy vấn. | **~10 – 12 giờ**<br>*(Lâu nhất — nên chia 2 phiên resume để tránh chạm trần 12h Kaggle)* | **Chạy ĐỘC LẬP 100% ngay từ đầu** (không phụ thuộc Stage 1 hay Stage 2). |
| **Stage 4**<br>*(Tái hiện Giao thức Đánh giá + Độ đo tự động)* | - **Lớp 1:** `ROUGE-L`, `BERTScore`, `BGE-M3 Cosine`, `Key-Fact Recall` (24 câu Group B / 99 facts).<br>- **Lớp 2:** 2 Open-Weights Judges độc lập (`Qwen2.5-14B` & `Aya-8B`) chấm 7 cặp × 84 câu đảo vị trí A/B.<br>- Tổng hợp bảng **Performance–Efficiency**. | - **Layer 1 + Judge 1 (`Qwen2.5-14B`):** **~2.5 giờ**<br>- **Judge 2 (`Aya-8B`):** **~2.0 giờ**<br>- **Aggregate:** ~5 giây *(CPU)* | **PHỤ THUỘC đủ kết quả Stage 1 + 2 + 3** trên `main`.<br>- **2 Judges độc lập nhau** → chia đôi 2 người chạy song song được. |
| **Stage 5**<br>*(Phân tích sâu, Cải tiến & Báo cáo 4 trang)* | - **5a (`TagRAG-Hybrid`):** suy luận & chấm điểm phương pháp lai.<br>- **5b (Analysis & Report):** thống kê định lượng + biểu đồ 300 DPI, kiểm toán OCR Merge, đối chiếu case study bản in & hoàn thiện **Báo cáo ACL 4 trang**. | - **5a (`Hybrid`):** **~25 phút GPU**<br>- **5b (Analysis + OCR Audit):** vài giây *(CPU)* | - **5a (`Hybrid`):** **PHỤ THUỘC Stage 2** (`tagrag_full` + `naiverag`).<br>- **5b (Analysis & Report):** **PHỤ THUỘC Stage 4**. |

### Sơ đồ phụ thuộc song song (để 4 thành viên tự bàn bạc phân công)

```text
[Stage 0 + Zero-shot]  ← ĐÃ XONG trên main
   │
   ├──► [Stage 1: TagRAG Build ~4.5–5h (1 phiên)]  ──► [Stage 2b: TagRAG Infer/Ablation ~1.2h] ──┐
   │                                                                                             ├──► [Stage 5a: TagRAG-Hybrid ~25p]
   ├──► [Stage 2a: NaiveRAG ~30p] ───────────────────────────────────────────────────────────────┤
   │                                                                                             ▼
   └──► [Stage 3: LightRAG ~10–12h (chia 2 phiên resume)] ──────────────────────► [Stage 4: Judge 1 (~2.5h) || Judge 2 (~2h)]
                                                                                                 │
                                                                                                 ▼
                                                                                      [Stage 5b: Analysis + OCR Audit + Report 4 trang]
```

**Lưu ý tối ưu tiến độ nhóm:**
1. **3 tác vụ bấm chạy song song được NGAY LẬP TỨC:** **Stage 1** (`~4.5–5h`), **Stage 2a NaiveRAG** (`~30p`) và **Stage 3 LightRAG** (`~10–12h`).
2. **Stage 1 không nên chia nhỏ** (3 vòng `v1 → v2 → v3` kế thừa liên tiếp nhau và chạy gọn trong 1 phiên Kaggle dưới 5 tiếng).
3. **Nút thắt thời gian dài nhất là Stage 3 (LightRAG)** — cần khởi chạy sớm song song cùng Stage 1 và sử dụng cơ chế checkpoint/resume có sẵn trong `notebooks/stage3_kaggle_lightrag_baseline.ipynb`.
4. **Stage 4 nên chia đôi** (1 người chạy `Layer 1 + Qwen2.5-14B`, 1 người chạy `Aya-8B`) rồi gộp bằng `--stage aggregate` trên CPU.

---

## 5. Kiểm thử tự động & Quy tắc phối hợp

- **Bộ unit test đầy đủ Stage 0 → Stage 5 (`tests/test_stage0_*.py` → `tests/test_stage5_*.py`):** 6 file test, **21/21 PASS** (~0.7s trên CPU) bằng lệnh:
  ```bash
  python -B -m unittest discover -s tests -v
  ```
- **Hướng dẫn thao tác chi tiết trên Kaggle và quy tắc tạo nhánh Git không xung đột:** xem thêm tại [docs/TEAM_WORKFLOW.md](TEAM_WORKFLOW.md).
