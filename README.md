# TagRAG

Đồ án Xử lý ngôn ngữ tự nhiên

[Kế hoạch nghiên cứu và tiến độ Step 1–5](docs/TagRAG_Research_Plan.md)

Nghiên cứu, thực nghiệm và cài đặt lại (reproduce) mô hình **TagRAG** dựa trên bài báo khoa học:

> **TagRAG: Tag-guided Hierarchical Knowledge Graph Retrieval-Augmented Generation**  
> *Wenbiao Tao, Xinyuan Li, Yunshi Lan, Weining Qian (East China Normal University).*  
> Công bố tại: **Findings of the Association for Computational Linguistics (ACL 2026)**, pages 6434–6456.  
> Xếp hạng (Rank): **A\* (CORE Ranking) / Q1 (Scopus)**.

---

## 1. Tổng quan về Bài nghiên cứu TagRAG

### 1.1 Bối cảnh & Vấn đề giải quyết
* **Hạn chế của NaiveRAG (RAG truyền thống)**: Chỉ chia nhỏ văn bản thành các đoạn rời rạc (chunks) rồi tìm kiếm tương đồng vector. Cách này chỉ phù hợp với các câu hỏi tra cứu dữ kiện cục bộ (local facts), nhưng thất bại hoàn toàn trước các câu hỏi tổng hợp toàn cục (Query-Focused Summarization - QFS) trên toàn bộ kho tri thức.
* **Hạn chế của GraphRAG (Microsoft)**: Trích xuất thực thể và dùng thuật toán gom cụm cộng đồng (Leiden). Mặc dù có tầm nhìn toàn cục nhưng GraphRAG cực kỳ **tốn kém tài nguyên**, **thời gian xây dựng lâu** (phụ thuộc vào các LLM khổng lồ như GPT-4o), và **không hỗ trợ cập nhật tăng dần** (thêm tài liệu mới là phải chạy phân cụm lại toàn bộ đồ thị từ đầu).

### 1.2 TagRAG hoạt động như thế nào?
TagRAG giải quyết triệt để hai bài toán trên bằng cách kết hợp hướng tiếp cận từ dưới lên (Bottom-up) và từ trên xuống (Top-down) qua 2 giai đoạn:

1. **Giai đoạn 1: Xây dựng Đồ thị Tri thức Phân cấp (Construction)**
   - **Trích xuất Nhãn Thực thể (Object Tags - $\mathcal{V}_o, \mathcal{E}_o$)**: Rút trích các từ khóa chuyên ngành cấp thấp và quan hệ giữa chúng từ các đoạn văn bản.
   - **Tổ chức Chuỗi Nhãn Miền (Domain Tag Chains - $\mathcal{V}_d, \mathcal{E}_d$)**: Dựa vào một **Nhãn Miền Gốc** định trước ($\hat{v}$ - ví dụ: *Computer Science*), LLM trừu xuất các nhãn thực thể thành các chuỗi phân cấp nhiều tầng và hợp nhất thành một **Đồ thị có hướng không chu trình (DAG)**.
   - **Hợp nhất Tri thức Tâm Miền (Knowledge Fusion)**: Đóng gói sẵn thông tin của chuỗi miền và các thực thể lân cận thành bản tóm tắt: $s = \text{LLM}(\text{Chain}(v_d), \text{Nei}(v_d))$ rồi lưu vào cơ sở dữ liệu vector.
   - **Cập nhật Tri thức Tăng dần (Incremental Insertion)**: Khi bổ sung tài liệu mới, hệ thống chỉ cần gắn nhánh mới vào khung DAG sẵn có và tóm tắt lại các nút cục bộ bị ảnh hưởng, không cần dựng lại toàn bộ đồ thị.

2. **Giai đoạn 2: Truy xuất & Sinh câu trả lời (Inference)**
   - **Định vị Tâm Miền (Domain-centric Retrieval)**: Tìm kiếm vector để xác định top-$k$ nhãn miền sát nhất với câu hỏi.
   - **Tích hợp Chuỗi Phân cấp (Chain Integration)**: Lần theo đồ thị DAG để lấy các nhãn cha/con trên chuỗi, giúp mô hình nắm bắt bức tranh toàn cảnh từ vĩ mô đến vi mô.
   - **Sinh phản hồi Tổng hợp (Generation)**: Đưa các bản tóm tắt miền đã được tinh lọc vào LLM để sinh câu trả lời toàn diện, sâu sắc và đa dạng góc nhìn.

---

## 2. Cấu trúc Thư mục Dự án (Project Structure)

Toàn bộ mã nguồn, dữ liệu, kết quả thực nghiệm và tài liệu của đồ án được tổ chức như sau:

```text
Project1_TagRAG/
├── config.json                        # Cấu hình chung LLM (Qwen3-4B), Embedding (bge-m3) & Root Domain
├── requirements.txt                   # Danh sách thư viện Python cho toàn pipeline
├── data/
│   ├── processed/                     # Ngữ liệu Vi-HanNom-RAG sau làm sạch (543 chunks, 99 docs)
│   │   ├── corpus_chunks.jsonl
│   │   ├── corpus_docs.jsonl
│   │   ├── corpus_stats.json
│   │   └── DATA_REPORT.md
│   ├── extra/                         # Stage 6: 2 tập ngữ liệu mở rộng đã kiểm chứng (VPO_04 & EXT_01, 150 chunks, 16 QA)
│   │   ├── vpo04_docs.jsonl           # Truyền kỳ mạn lục (Nguyễn Dữ, Public Domain, 20 docs / 91 chunks)
│   │   ├── ext01_docs.jsonl           # Vi-AI-NLP Wikipedia (CC BY-SA 4.0, 12 docs / 59 chunks)
│   │   ├── questions_extra.jsonl      # 16 câu hỏi mở rộng (100% key facts đã xác minh)
│   │   └── EXTRA_DATA_REPORT.md
│   └── eval/                          # Bộ 84 câu hỏi đánh giá (60 Group A + 24 Group B, 99 key_facts)
│       ├── questions.jsonl
│       └── EVAL_DATASET_REPORT.md
├── src/
│   ├── openai_llm_client.py           # Client OpenAI-compatible (hỗ trợ đa replica vLLM & MockLLMClient)
│   ├── prompts_vi.py                  # Bộ prompt tiếng Việt tinh chỉnh từ Appendix C bài báo TagRAG
│   ├── preprocess_corpus.py           # Tiền xử lý & tách chunks cho 3 tác phẩm Hán–Việt (VPO_01..03)
│   ├── tagrag_builder.py              # Pha 1: Trích xuất Object Tags, OCR-merge, DAG chống chu trình & Fusion
│   ├── tagrag_infer.py                # Pha 2: Truy xuất miền, tích hợp chuỗi DAG & Ablation (w/o Chain, Fusion)
│   ├── tagrag_hybrid.py               # Stage 5 (Proposal #1): TagRAG-Hybrid v1 (Summary + NaiveRAG Source Spans)
│   ├── tagrag_hybrid_v2.py            # Stage 6 (Proposed): TagRAG-Hybrid v2 (BM25+Dense RRF, Adaptive Routing, Synthesis-First)
│   ├── audit_ocr_merges.py            # Stage 5 (Proposal #2): Kiểm toán Context-Gated + Frequency-Guided OCR Merge
│   ├── fetch_verify_extra_data.py     # Stage 6: Tải & kiểm chứng chất lượng VPO_04 và EXT_01
│   ├── build_extra_eval.py            # Stage 6: Sinh & kiểm chứng 16 câu hỏi mở rộng
│   ├── analyze_graph.py               # Phân tích cấu trúc DAG, Semantic Inheritance & kiểm toán OCR-merge
│   ├── analyze_results.py             # Step 5.1: Tổng hợp định lượng, kiểm tra checksum & vẽ biểu đồ kết quả (300 DPI)
│   ├── baseline_zeroshot.py           # Baseline 1: Zero-shot LLM
│   ├── baseline_naiverag.py           # Baseline 2: NaiveRAG (Dense Retrieval)
│   ├── baseline_lightrag.py           # Baseline 3: LightRAG (Graph-RAG nhẹ)
│   ├── build_eval_dataset.py          # Sinh & kiểm chứng bộ câu hỏi đánh giá (84 câu)
│   ├── build_efficiency_table.py      # Tổng hợp bảng so sánh Performance–Efficiency
│   └── evaluate.py                    # GĐ 4–6: Đánh giá 3 lớp (ROUGE-L/BERTScore/KFR, LLM-as-a-Judge, Error Analysis)
├── notebooks/
│   ├── 01_kaggle_tagrag_build.ipynb         # Kaggle T4 x2: Build đồ thị TagRAG tăng dần v1 -> v3
│   ├── 02_kaggle_stage2_experiments.ipynb   # Kaggle T4 x2: Inference, Ablation, Zero-shot & NaiveRAG
│   ├── 03_kaggle_lightrag_baseline.ipynb    # Kaggle T4 x2: Chạy LightRAG baseline (hỗ trợ resume)
│   ├── 04_kaggle_evaluation.ipynb           # Kaggle T4 x2: Đánh giá Lớp 1 + 2 Open-Weights Judges + Tổng hợp
│   ├── 05_kaggle_tagrag_hybrid.ipynb        # Kaggle T4 x2: Suy luận & chấm điểm TagRAG-Hybrid v1 (Stage 5)
│   └── 06_kaggle_stage6_extensions.ipynb    # Kaggle T4 x2: Suy luận & chấm điểm TagRAG-Hybrid v2 + ablation (Stage 6)
├── outputs/
│   ├── graph/                         # Đồ thị, thống kê xây dựng và sơ đồ DAG
│   ├── inference/                     # Câu trả lời và thống kê của 11 phương pháp (gồm Hybrid v1 & v2)
│   ├── efficiency/                    # Bảng thời gian và chi phí
│   ├── analysis/                      # Bảng, biểu đồ (300 DPI), 6 case studies & kiểm toán OCR Merge
│   └── evaluation/                    # Báo cáo, điểm tự động và 20 file phiếu chấm (14 Stage 4 + 3 Stage 5 + 3 Stage 6)
├── report/                            # Báo cáo ACL Short Paper 4 trang (report.tex/pdf), references.bib & slide.pdf (20 trang)
├── docs/                              # Bài báo gốc, hướng dẫn đề tài LM, kế hoạch nghiên cứu & báo cáo rà soát
├── tests/
│   ├── test_evaluate_offline.py       # Unit test offline cho pipeline đánh giá GĐ 4
│   ├── test_improvements_offline.py   # Unit test offline cho Stage 5 (TagRAG-Hybrid v1 & OCR Merge Audit)
│   └── test_stage6_offline.py         # Unit test offline cho Stage 6 (Extra Data, TagRAG-Hybrid v2 & BM25+RRF)
└── README.md
```

---

## 3. Pipeline Thực Nghiệm Đã Hoàn Thiện (Giai đoạn 1 — Khoa)

- **Dữ liệu đã làm sạch (`data/processed/`)**: `src/preprocess_corpus.py` chuẩn hóa và tách **543 chunks** (99 docs, ~588K tokens) từ 3 bộ tư liệu Hán–Việt (`VPO_01`, `VPO_02`, `VPO_03`).
- **Builder TagRAG tiếng Việt (`Qwen/Qwen3-4B` + `BAAI/bge-m3`)**:
  - `config.json`: Cấu hình chung LLM / Embedding / DAG Root Domain (`"VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI"`).
  - `src/openai_llm_client.py`: Client OpenAI-compatible (hỗ trợ round-robin nhiều vLLM replica & `MockLLMClient`).
  - `src/prompts_vi.py`: Bộ prompt tiếng Việt tinh chỉnh từ Appendix C.
  - `src/tagrag_builder.py`: Trích xuất Object Tags, gộp biến thể OCR nhẹ, dựng DAG chống chu trình (Algorithm 1), Knowledge Fusion song song theo tầng và index `nano-vectordb`.
  - `notebooks/01_kaggle_tagrag_build.ipynb`: Notebook chạy trên Kaggle `GPU T4 x2`.
- **Kết quả Build 3 vòng tăng dần (`outputs/graph/tagrag_build_metrics.json`)**:
  - `v1_vpo01` (47 chunks): `Vo = 295`, `Vd = 477`, `Ed = 500`, `1,178.5s`
  - `v2_add_vpo02` (+173, tổng 220): `Vo = 1,219`, `Vd = 1,682`, `Ed = 1,796`, `3,911.5s`
  - `v3_add_vpo03` (+323, tổng 543): `Vo = 2,724`, `Vd = 3,637`, `Ed = 3,935`, `6,999.8s`
  - Tổng cộng **12,089.77s (~3.36h)**, **7,426 LLM calls** (`0` failed calls, `0/543` parse errors, `287` OCR merges, `75` cycles prevented, `is_valid_dag = true`).
  - *(Ghi chú: bộ snapshot nặng `artifacts/tagrag_v1..v3/` được ignore khỏi Git và chia sẻ qua file nén `tagrag_artifacts_v1_v3.zip` trên Drive).*

## 4. Kết quả đánh giá trên Kaggle (Stage 4–6)

Nhóm đã chạy đủ **11 cấu hình × 84 câu hỏi (924 câu trả lời)** — gồm 8 cấu hình Stage 4, `tagrag_hybrid` (v1) ở Stage 5, cùng đề xuất chính **`tagrag_hybrid_v2` (auto)** và ablation `tagrag_hybrid_v2_global_heavy` ở Stage 6. Xem [báo cáo tổng hợp](outputs/evaluation/eval_report.md), [điểm theo nhóm câu hỏi và phạm vi sách](outputs/evaluation/eval_summary.json) và [kết quả tự động](outputs/evaluation/eval_auto_metrics.json).

Bảng ghi điểm Overall của A. Mỗi giám khảo chấm từng câu theo hai thứ tự. A được 1 điểm nếu thắng cả hai lượt, 0,5 nếu thắng một lượt và 0 nếu thua cả hai. Mỗi cặp có 168 phiếu sau khi gộp hai lượt.

| Phương pháp A | Phương pháp B | Qwen 14B | Aya 8B | Trung bình |
|---|---|---:|---:|---:|
| `tagrag_full` | `zeroshot` | 64.88% | 58.93% | 61.90% |
| `tagrag_full` | `naiverag` | 60.12% | 53.57% | 56.85% |
| `tagrag_full` | `tagrag_wo_chain` | 49.40% | 54.17% | 51.79% |
| `tagrag_full` | `tagrag_wo_fusion` | 64.29% | 55.36% | 59.82% |
| `tagrag_v2` | `tagrag_v1` | 63.69% | 49.40% | 56.55% |
| `tagrag_full` | `tagrag_v2` | 54.76% | 48.21% | 51.49% |
| `tagrag_full` | `lightrag` | 82.74% | 57.74% | 70.24% |

Trên 24 câu nhóm B, NaiveRAG đạt ROUGE-L F1 cao nhất (0,1318) và khớp 52/99 ý theo từ khóa. TagRAG Full đạt 0,1189 và khớp 35/99 ý. Các chỉ số này đo mức trùng khớp với đáp án tham chiếu.

**Hạn chế khi diễn giải điểm Overall.** Aya chọn câu trả lời đứng thứ hai ở 1.070/1.176 lượt (90,99%). Sau đảo vị trí, Aya có 488/588 phiếu hòa và Qwen có 177/588. Hai giám khảo đồng thuận 37,93% (κ = 0,0881). Khi phân tích, cần trình bày riêng điểm từng giám khảo và đối chiếu ví dụ với nguồn.

### Phân tích định lượng (Step 5.1)

Chạy `python -B src/analyze_results.py` từ thư mục dự án với Python và Matplotlib. Script kiểm tra phiếu, tính lại điểm theo nhóm, đối chiếu từ khóa với ngữ cảnh và tạo [bảng, biểu đồ cùng danh sách ca cho Step 5.2](outputs/analysis/quantitative.md). Các chỉ số embedding dùng kết quả Kaggle đã lưu.

### Phân tích định tính (Step 5.2)

[Xem sáu trường hợp đã đối chiếu](outputs/analysis/results_analysis.md) và [dữ liệu kiểm chứng](outputs/analysis/case_studies.json). Hai ví dụ chính là q_080 về sai tên trong ngữ cảnh và q_082 về một sự kiện có căn cứ nằm ngoài các ý tham chiếu.

### Cải tiến đề xuất (Stage 5 & Stage 6)

- **Stage 5 — `TagRAG-Hybrid v1` (`src/tagrag_hybrid.py`, `notebooks/05_kaggle_tagrag_hybrid.ipynb`):** Ghép tĩnh tóm tắt miền với các đoạn nguồn NaiveRAG trong trần `3,200` tokens (`33 → 68/99` ngữ cảnh, `52/99` từ khóa, `14/99` ngữ nghĩa, `0.1349` ROUGE-L), nhưng tụt xuống `33.3%` so với `Full` dưới `Qwen2.5-14B` do ghép đoạn OCR thô làm giảm độ mạch lạc.
- **Stage 6 — `TagRAG-Hybrid v2` (`src/tagrag_hybrid_v2.py`, `notebooks/06_kaggle_stage6_extensions.ipynb`):** Kết hợp **Full-corpus Vietnamese BM25 + Entity/Year Anchor Boost + Dense RRF** (`context 68 → 76/99`), **Rule-based Query-Adaptive Routing** (`factual_heavy`/`balanced`/`global_heavy` trong trần `≤3,200` tok) và **Synthesis-First Grounding** (không xây lại đồ thị, `1,151s` wall-time). Dẫn đầu mọi độ đo Lớp 1 (**ROUGE-L `0.1571`**, **BERTScore `0.8521`**, **Lexical `59/99`**, **Semantic `22/99`**) và đảo ngược hoàn toàn điểm Judge dưới `Qwen2.5-14B` (đảo vị trí A/B): thắng **`80.95%` vs `Full`**, **`86.31%` vs `NaiveRAG`**, và **`89.29%` vs `Hybrid v1`** (consistency `76–88%`).
- **Stage 5 — Offline Context-Gated OCR Merge Audit (`src/audit_ocr_merges.py`, [ocr_merge_audit.md](outputs/analysis/ocr_merge_audit.md)):** Kiểm toán offline 158 quy tắc dấu thanh (243 sự kiện), gắn cờ `5/158` quy tắc (chặn `NGUYỄN DỮ → NGUYỄN DU`, `ĐÔNG HÁN → ĐỒNG HÀN`; `2/23` curated collisions, 2 false blocks trên `Hà Văn Tấn`) và đảo đúng chiều `49/153` quy tắc (`20/30` curated inversions).
- **Stage 6 — Ngữ liệu mở rộng đã kiểm chứng (`data/extra/`, [EXTRA_DATA_REPORT.md](data/extra/EXTRA_DATA_REPORT.md)):** `VPO_04` (*Truyền kỳ mạn lục* — Nguyễn Dữ, 20 docs / 91 chunks, Public Domain) và `EXT_01` (*Vi-AI-NLP*, 12 docs / 59 chunks, CC BY-SA 4.0) cùng 16 câu hỏi mở rộng (100% key facts đã xác minh).

## 5. Chạy lại đánh giá trên Kaggle

Dữ liệu trên main đã đủ **11 cấu hình × 84 câu**. Kiểm tra cục bộ bằng `python src/evaluate.py --stage check`, `python -B src/analyze_results.py` và `python -m unittest discover -s tests` (**14/14 PASS**).

1. Tạo Kaggle Notebook và chọn **File → Import Notebook** để nhập [notebook 04](notebooks/04_kaggle_evaluation.ipynb). Bật **Internet**. Mặc định `CPU_ONLY = True` kiểm tra dữ liệu, ROUGE-L và KFR từ khóa, xuất `stage4_cpu_check.json`. Cell 1 tải repo công khai từ main và in commit được sử dụng.
2. Để thử với model, chọn **GPU T4 × 2**, đặt `CPU_ONLY = False` và `LIMIT_QUESTIONS = 2` trong Cell 1 và chạy cả 5 cell. Lớp tự động vẫn chấm đủ Group B. Hai judge tạo 28 phiếu thử trong `stage4_pilot.zip`.
3. Giữ `CPU_ONLY = False`, đặt `LIMIT_QUESTIONS = 0` và chọn **Save Version → Save & Run All**. Mỗi judge chấm 7 cặp × 84 câu theo hai thứ tự. Một phiếu gộp hai chiều, mỗi bên nhận 0,5 khi hai chiều chọn khác nhau. Kappa toàn bộ dùng ba nhãn A, B và hòa theo vai trò trong từng cặp.
4. Tải `stage4_eval_outputs.zip` trong Output. Kiểm tra 14 file phiếu, mỗi file 84 dòng, cùng `eval_auto_metrics.json`, `eval_summary.json`, `eval_report.md` và `revision.txt`. Đối chiếu các ví dụ được đề xuất với văn bản gốc trước khi kết luận về lỗi OCR hoặc mất chi tiết.

Khi bị gián đoạn, chạy lại trong cùng phiên. Để chuyển phiên, lưu các file `judge_*.jsonl` từ `/kaggle/working/stage4/full/` rồi gắn một bộ checkpoint đã giải nén làm Input. Mỗi bản ghi được kiểm tra với dữ liệu và model hiện tại. Các phiếu cũ thiếu mã kiểm tra sẽ được chấm lại. Khi server khởi động lỗi, xem log `/kaggle/working/vllm_*.log`.
