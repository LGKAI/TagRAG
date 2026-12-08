# Kế Hoạch Thực Nghiệm TagRAG — Phân Chia 4 Thành Viên

**Thành viên:** Khoa • Hiếu • Kin • Khánh  
**Dữ liệu đầu vào chung:** `data/processed/corpus_chunks.jsonl` (**543 chunks**, 99 docs, ~588K tokens ước tính từ 3 tác phẩm Hán–Việt: `VPO_01`, `VPO_02`, `VPO_03`).  
**Mục tiêu:** Đánh giá TagRAG trên ngữ liệu tiếng Việt (Global QA + Incremental Update + Ablation + Baselines), đáp ứng đầy đủ yêu cầu thực nghiệm và báo cáo ACL Short Paper (4 trang tiếng Anh).

---

## 1. Quy ước chung (Cả nhóm chốt trước khi code)

- **Backbone LLM:** 1 model nhỏ dùng chung cho tất cả phương pháp (vd: `Qwen3-4B` *without thinking* theo paper, hoặc model tương đương tùy GPU/API của nhóm).
- **Embedding Model:** Dùng model đa ngôn ngữ `BAAI/bge-m3` (hoặc `intfloat/multilingual-e5-large`) thay cho `bge-large-en-v1.5`.
- **Vector DB:** `nano-vectordb`.
- **Root Domain Tag:** `"Văn học và Tư tưởng Hán–Việt Trung đại"`.
- **Chuẩn schema dữ liệu giao tiếp:**
  - Bộ câu hỏi (`data/eval/questions.jsonl`):
    ```json
    {"qid": "q_001", "group": "A|B", "scope": "VPO_01|VPO_02|VPO_03|CROSS", "question": "...", "reference_answer": "...", "key_facts": ["..."]}
    ```
  - Kết quả sinh câu trả lời (`outputs/<method>.jsonl`):
    ```json
    {"qid": "q_001", "method": "tagrag_full", "answer": "...", "retrieved_context": "...", "latency_sec": 1.23, "llm_calls": 1}
    ```

---

## 2. Phân công chi tiết theo từng thành viên

### 1. Khoa — *TagRAG Indexing, Cải tiến DAG & Incremental Update*
- [ ] Việt hóa & tinh chỉnh 3 prompt dựng đồ thị (Appendix C của `TagRAG_paper.pdf`): *Object Tag Extraction*, *Domain Tag Chain Organization*, *Knowledge Fusion*.
- [ ] Code `src/tagrag_builder.py`:
  - Trích xuất Object Tags $(\mathcal{V}_o, \mathcal{E}_o)$ từ `corpus_chunks.jsonl`.
  - Sinh chuỗi phân cấp từ Root Domain Tag và gộp thành DAG (Algorithm 1), kèm 2 cải tiến kỹ thuật: **chuẩn hóa tên tag/biến thể dấu OCR nhẹ** và **kiểm tra chống chu trình (`cycle-check`)**.
  - Chạy *Knowledge Fusion* (duyệt DAG từ trên xuống) và lưu embedding vào `nano-vectordb`.
- [ ] Chạy **Thí nghiệm Incremental Update** qua 3 vòng nạp sách:
  - Vòng 1: `VPO_01` $\rightarrow$ lưu snapshot `artifacts/tagrag_v1/`
  - Vòng 2: `+ VPO_02` $\rightarrow$ lưu snapshot `artifacts/tagrag_v2/`
  - Vòng 3: `+ VPO_03` $\rightarrow$ lưu snapshot `artifacts/tagrag_v3/` (đồ thị đầy đủ)
- **Đầu ra bàn giao:** `src/tagrag_builder.py`, `artifacts/tagrag_v1..v3/`, `outputs/tagrag_build_metrics.json`.

### 2. Hiếu — *TagRAG Inference, Ablation Study & Phân tích Đồ thị*
- [ ] Code `src/tagrag_infer.py` (Giai đoạn 2 TagRAG): truy xuất `top-k = 3` domain tags $\rightarrow$ lấy chuỗi phân cấp trong DAG $\rightarrow$ ưu tiên chèn summary $S'_t$ rồi bổ sung $S'_c$ đến giới hạn context $\rightarrow$ sinh câu trả lời.
- [ ] Chạy đủ các cấu hình thực nghiệm trên `data/eval/questions.jsonl`:
  - `tagrag_full` (trên `tagrag_v3`, và thêm bản `v1`, `v2` để đánh giá Incremental).
  - `tagrag_wo_chain` (bỏ chuỗi phân cấp, chỉ dùng $S'_t$).
  - `tagrag_wo_fusion` (bỏ tóm tắt gộp từ object tags, chỉ dùng mô tả domain tag thô).
- [ ] Code `src/analyze_graph.py`:
  - Thống kê quy mô đồ thị ($|\mathcal{V}_o|, |\mathcal{V}_d|, |\mathcal{E}_o|, |\mathcal{E}_d|, |\mathcal{E}_{od}|$, độ sâu DAG).
  - Tính **Semantic Inheritance Cosine Similarity** qua từng tầng của DAG (Appendix B.3).
  - Vẽ biểu đồ trực quan hóa DAG mẫu phục vụ Slide & Paper.
- **Đầu ra bàn giao:** `src/tagrag_infer.py`, `src/analyze_graph.py`, `outputs/tagrag_full.jsonl`, `outputs/tagrag_wo_chain.jsonl`, `outputs/tagrag_wo_fusion.jsonl`, `outputs/tagrag_inc_v1_v2.jsonl`, `outputs/graph_metrics.json`.

### 3. Kin — *Baselines & Đánh giá Hiệu năng (Efficiency)*
- [ ] Code & chạy **Baseline 1 — Zero-shot LLM** (`src/baseline_zeroshot.py`): gọi trực tiếp backbone LLM trả lời không dùng RAG.
- [ ] Code & chạy **Baseline 2 — NaiveRAG** (`src/baseline_naiverag.py`): dùng chung `corpus_chunks.jsonl`, `bge-m3`, `nano-vectordb`, truy xuất `top-k` chunks (cân bằng ngân sách context tương đương TagRAG).
- [ ] Code & chạy **Baseline 3 — LightRAG** (`src/baseline_lightrag.py`, dùng thư viện `lightrag-hku` + cùng LLM & `bge-m3`) để đối chiếu với 1 Graph-RAG nhẹ *(ưu tiên hoàn thành Zero-shot + NaiveRAG trước, LightRAG chạy tiếp ngay sau đó)*.
- [ ] Tổng hợp bảng & biểu đồ **Performance–Efficiency** (so sánh thời gian build đồ thị, thời gian suy luận, tổng LLM calls, số thực thể/cạnh giữa TagRAG và các baseline).
- **Đầu ra bàn giao:** `src/baseline_zeroshot.py`, `src/baseline_naiverag.py`, `src/baseline_lightrag.py`, `outputs/zeroshot.jsonl`, `outputs/naiverag.jsonl`, `outputs/lightrag.jsonl`, `outputs/efficiency_comparison.json`.

### 4. Khánh — *Bộ câu hỏi Đánh giá, Chấm điểm & Error Analysis*
- [ ] Tạo & kiểm duyệt bộ câu hỏi `data/eval/questions.jsonl`:
  - **Nhóm A (~60 câu Global QA):** Sinh theo cấu trúc 5 đối tượng người dùng × 4 tác vụ × 3 câu (Appendix C), phủ cả đơn sách và liên sách (`CROSS`), lọc trùng và câu quá chung chung.
  - **Nhóm B (~20–25 câu Grounded Multi-fact QA):** Câu tổng hợp có sẵn `reference_answer` và `key_facts` kiểm chứng từ sách để tính độ đo tự động.
- [ ] Code `src/evaluate.py` gồm 2 lớp đánh giá:
  - **Độ đo tự động (Nhóm B):** `ROUGE-L`, `BERTScore` (multilingual), `Key-Fact Recall`.
  - **LLM-as-a-Judge (Nhóm A & B):** Chấm cặp đôi Win Rate (%) theo 4 tiêu chí (*Comprehensiveness, Diversity, Empowerment, Overall*), **bắt buộc đảo vị trí A/B (swap)** để chống position bias, dùng ≥2 judge models và tính độ đồng thuận (*inter-judge agreement*).
- [ ] Thực hiện **Phân tích định tính & Error Analysis**: chọn 4–6 ví dụ đối chiếu `TagRAG` vs `NaiveRAG` vs `LightRAG` (ca thắng rõ ràng, ca lỗi tách thực thể do nhiễu OCR như `Thái Tông / Thái Tòng`, ca hỏi chi tiết cục bộ bị mờ sau bước fusion).
- **Đầu ra bàn giao:** `data/eval/questions.jsonl`, `src/evaluate.py`, `outputs/eval_summary.json`, bảng kết quả & báo cáo Error Analysis.

---

## 3. Trình tự thực hiện (Không ai phải chờ nhau)

```text
GĐ 0 (Chung) ──▶ GĐ 1 (Pilot & Chuẩn bị) ──▶ GĐ 2 (Chạy chính thức) ──▶ GĐ 3 (Đánh giá & Phân tích) ──▶ GĐ 4 (Báo cáo & Nộp)
```

| Giai đoạn | Khoa | Hiếu | Kin | Khánh | Mốc bàn giao / Phụ thuộc |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GĐ 0: Chốt môi trường** *(Nửa ngày)* | Chốt LLM, embedding `bge-m3`, format thư mục | Đồng bộ môi trường & schema JSONL | Cài sẵn `nano-vectordb`, `lightrag-hku` | Thống nhất schema `questions.jsonl` | Cả nhóm dùng chung 1 config |
| **GĐ 1: Pilot 20 chunks** *(1–2 ngày)* | Chạy thử `tagrag_builder.py` trên **20 chunks mẫu (`VPO_01`)** để đo tốc độ | Viết sẵn `tagrag_infer.py` + `analyze_graph.py`, test trên đồ thị 20 chunks của Khoa | Viết & chạy thử `Zero-shot` + `NaiveRAG` trên 5 câu mẫu; dựng khung `LightRAG` | **Hoàn tất sớm `questions.jsonl`** (Nhóm A + B) + viết sẵn `evaluate.py` | **Khánh** mở khóa input cho Hiếu & Kin; **Khoa** mở khóa đồ thị mẫu cho Hiếu |
| **GĐ 2: Chạy chính thức** *(2–3 ngày)* | Build full 543 chunks qua 3 vòng (`v1 → v2 → v3`) + log build metrics | Nhận `v1, v2, v3` $\rightarrow$ chạy `tagrag_full`, `w/o chain`, `w/o fusion`, `inc_v1_v2` | Chạy full `Zero-shot`, `NaiveRAG`, `LightRAG` trên `questions.jsonl` + log efficiency | Test `evaluate.py` ngay với `zeroshot.jsonl` & `naiverag.jsonl` của Kin | Đủ toàn bộ `outputs/*.jsonl` |
| **GĐ 3: Chấm điểm & Phân tích** *(1–2 ngày)* | Rà soát số liệu Incremental & chi tiết cải tiến DAG | Hoàn thiện bảng Ablation + số liệu & hình vẽ DAG | Hoàn thiện bảng & biểu đồ Performance–Efficiency | Chạy full `evaluate.py` (Auto + Judge) + viết **Error Analysis** | Chốt toàn bộ bảng biểu & ví dụ |
| **GĐ 4: Viết ACL Paper & Nộp** *(2 ngày)* | Viết **Sec. 4 (Method)** & **Sec. 8 (Proposed)**; nén Drive | Viết phần **Ablation & Graph Analysis** (Sec. 6) | Viết **Sec. 5 (Setup & Baselines)** + **Efficiency** (Sec. 6) | Viết **Metrics, Main Results, Error Analysis** (Sec. 6) + kiểm tra cite | Kiểm soát ≤4 trang chính tiếng Anh + link Drive |

---

## 4. Checklist đóng gói cuối kỳ (Nộp Google Drive)
Trước khi nén `.zip` upload lên Google Drive để gắn link vào **Section 9** của báo cáo ACL:
- [ ] Giữ gọn các thư mục: `src/`, `notebooks/`, `data/processed/`, `data/eval/`, `outputs/`, `artifacts/` (chỉ giữ đồ thị JSON nhẹ, **không nén kèm ảnh PNG và OCR thô** trong `01_nguon/`, `02_ocr_tho/` để tránh file quá nặng).
- [ ] Có `README.md` ở thư mục gốc ghi rõ lệnh chạy lại từng bước (`preprocess` $\rightarrow$ `build` $\rightarrow$ `infer` $\rightarrow$ `baselines` $\rightarrow$ `evaluate`).
- [ ] Toàn bộ bảng số liệu và hình trong báo cáo ACL phải khớp 100% với `outputs/*.json`.
