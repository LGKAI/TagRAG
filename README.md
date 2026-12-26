# LM40 — TagRAG

Đồ án cuối kỳ môn Xử lý ngôn ngữ tự nhiên. Nhóm sử dụng lại bộ dữ liệu Hán–Việt **CV04** từ đồ án giữa kỳ.

- [Báo cáo khoa học ACL 4 trang (PDF)](report/LM40_Report.pdf) ([LaTeX](report/LM40_Report.tex))
- [Đánh giá 24 câu bằng AI và đối chiếu 6 câu với người chấm](docs/HUMAN_EVALUATION.md)
- [Tổng quan đồ án, dữ liệu CV04 & hệ thống 9 phương pháp](docs/OVERVIEW.md)
- [Lộ trình thực nghiệm Stage 0–5 & Hướng dẫn chạy Kaggle](docs/TEAM_WORKFLOW.md)
- [Phân tích định lượng](outputs/analysis/quantitative.md) · [6 Case Studies đối chiếu nguồn](outputs/analysis/results_analysis.md) · [Mở rộng VPO_04 & EXT_01](outputs/extra/extra_eval_report.md)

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
   - **Tổ chức Chuỗi Nhãn Miền (Domain Tag Chains - $\mathcal{V}_d, \mathcal{E}_d$)**: Dựa vào một **Nhãn Miền Gốc** định trước ($\hat{v}$ - ví dụ: *Văn học và Tư tưởng Hán–Việt Trung đại*), LLM trừu xuất các nhãn thực thể thành các chuỗi phân cấp nhiều tầng và hợp nhất thành một **Đồ thị có hướng không chu trình (DAG)**.
   - **Hợp nhất Tri thức Tâm Miền (Knowledge Fusion)**: Đóng gói sẵn thông tin của chuỗi miền và các thực thể lân cận thành bản tóm tắt: $s = \text{LLM}(\text{Chain}(v_d), \text{Nei}(v_d))$ rồi lưu vào cơ sở dữ liệu vector.
   - **Cập nhật Tri thức Tăng dần (Incremental Insertion)**: Khi bổ sung tài liệu mới, hệ thống chỉ cần gắn nhánh mới vào khung DAG sẵn có và tóm tắt lại các nút cục bộ bị ảnh hưởng, không cần dựng lại toàn bộ đồ thị.

2. **Giai đoạn 2: Truy xuất & Sinh câu trả lời (Inference)**
   - **Định vị Tâm Miền (Domain-centric Retrieval)**: Tìm kiếm vector để xác định top-$k$ nhãn miền sát nhất với câu hỏi.
   - **Tích hợp Chuỗi Phân cấp (Chain Integration)**: Lần theo đồ thị DAG để lấy các nhãn cha/con trên chuỗi, giúp mô hình nắm bắt bức tranh toàn cảnh từ vĩ mô đến vi mô.
   - **Sinh phản hồi Tổng hợp (Generation)**: Đưa các bản tóm tắt miền đã được tinh lọc vào LLM để sinh câu trả lời toàn diện, sâu sắc và đa dạng góc nhìn.

---

## 2. Cấu trúc Thư mục Dự án (Project Structure)

Toàn bộ mã nguồn, dữ liệu, kết quả thực nghiệm và tài liệu của đồ án được tổ chức thống nhất theo từng giai đoạn (`stage0` → `stage5`):

```text
Project1_TagRAG/
├── config.json                                    # Cấu hình chung LLM (Qwen3-4B), Embedding (bge-m3) & Root Domain
├── requirements.txt                               # Danh sách thư viện Python cho toàn pipeline
├── data/
│   ├── processed/                                 # Ngữ liệu Vi-HanNom-RAG chuẩn dóng hàng CV04 (129 docs, 746 chunks)
│   │   ├── corpus_chunks.jsonl
│   │   ├── corpus_docs.jsonl
│   │   ├── corpus_stats.json
│   │   └── corpus_report.md
│   ├── extra/                                     # 2 tập ngữ liệu mở rộng đã kiểm chứng (VPO_04 & EXT_01, 150 chunks, 16 QA)
│   │   ├── extra_vpo04_docs.jsonl                       # Truyền kỳ mạn lục (Nguyễn Dữ, Public Domain, 20 docs / 91 chunks)
│   │   ├── extra_ext01_docs.jsonl                       # Vi-AI-NLP Wikipedia (CC BY-SA 4.0, 12 docs / 59 chunks)
│   │   ├── extra_questions.jsonl                  # 16 câu hỏi mở rộng (100% key facts đã xác minh)
│   │   └── extra_report.md
│   └── eval/                                      # Bộ 84 câu hỏi đánh giá (60 Group A + 24 Group B, 99 key_facts)
│       ├── eval_questions.jsonl
│       └── eval_report.md
├── src/
│   ├── llm_client.py                              # Client OpenAI-compatible (đa replica vLLM & MockLLMClient)
│   ├── prompts_vi.py                              # Bộ prompt tiếng Việt tinh chỉnh từ Appendix C bài báo TagRAG
│   ├── stage0_preprocess_corpus.py                # Stage 0: Tiền xử lý & tách chunks từ bộ dóng hàng 4 cột CV04 (VPO_01..03)
│   ├── stage0_build_eval_dataset.py               # Stage 0: Sinh & kiểm chứng bộ 84 câu hỏi đánh giá
│   ├── stage0_fetch_extra_data.py                 # Stage 0: Tải & kiểm chứng chất lượng VPO_04 và EXT_01
│   ├── stage0_build_extra_eval.py                 # Stage 0: Sinh & kiểm chứng 16 câu hỏi mở rộng
│   ├── stage1_tagrag_builder.py                   # Stage 1: Trích xuất Object Tags, OCR-merge, DAG chống chu trình & Fusion
│   ├── stage1_analyze_graph.py                    # Stage 1: Phân tích cấu trúc DAG, Semantic Inheritance & vẽ sơ đồ DAG
│   ├── stage2_tagrag_infer.py                     # Stage 2: Truy xuất miền, tích hợp chuỗi DAG & Ablation (w/o Chain, Fusion)
│   ├── stage2_baseline_zeroshot.py                # Stage 2: Baseline 1 — Zero-shot LLM
│   ├── stage2_baseline_naiverag.py                # Stage 2: Baseline 2 — NaiveRAG (Dense Retrieval)
│   ├── stage3_baseline_lightrag.py                # Stage 3: Baseline 3 — LightRAG (Graph-RAG nhẹ, hỗ trợ resume)
│   ├── stage4_evaluate.py                         # Stage 4: Đánh giá 3 lớp (ROUGE-L/BERTScore/KFR, LLM-as-a-Judge đảo vị trí)
│   ├── stage4_build_efficiency_table.py           # Stage 4: Tổng hợp bảng so sánh Performance–Efficiency
│   ├── stage5_analyze_results.py                  # Stage 5: Tổng hợp định lượng, kiểm tra checksum & vẽ biểu đồ (300 DPI)
│   ├── stage5_kfr_strict.py                       # Stage 5: Đối chiếu tên riêng và mốc thời gian trên CPU
│   ├── stage5_evidence_retention.py               # Bước 5.6: Ghép dữ kiện giữa ngữ cảnh và câu trả lời
│   ├── stage5_significance.py                     # Bước 5.7: Bootstrap và kiểm định hoán vị theo câu hỏi
│   ├── stage5_error_analysis.py                   # Bước 5.8: Truy vết lỗi và đối chiếu với AI, người chấm
│   ├── stage5_evidence_guided.py                  # Bước 5.9: Chọn đoạn bằng chứng, sinh và chấm 24 câu CV04
│   ├── stage5_bundle_evidence.py                  # Đồng bộ dữ liệu và mã vào notebook 5.9
│   ├── stage5_audit_ocr_merges.py                 # Stage 5: Kiểm toán Context-Gated + Frequency-Guided OCR Merge
│   ├── stage5_tagrag_hybrid.py                    # Stage 5: TagRAG-Hybrid (Summary + NaiveRAG Source Spans)
│   ├── human_eval.py, human_eval.html             # Tạo phiếu Check6 trên máy cá nhân
│   ├── compare_ai_human.py                        # Đối chiếu nhãn và lựa chọn của AI với người chấm
│   └── stage5_extra_experiments.py                # Stage 5: Mở rộng VPO_04 (tăng dần v3->v4) & EXT_01 (đa miền AI/NLP)
├── local/                                         # AI chấm 24 câu, người chấm 6 câu
│   ├── ai_check/                                  # Nhãn và nhận xét của AI
│   ├── human_eval/check6/                         # Phiếu và ánh xạ A/B/C giữ trên máy người chấm
│   └── agreement.json                             # Kết quả đối chiếu trên 6 câu chung
├── notebooks/
│   ├── stage1_kaggle_tagrag_build.ipynb           # Kaggle T4 x2: Build đồ thị TagRAG tăng dần v1 -> v3 & phân tích DAG
│   ├── stage2_kaggle_baselines_and_infer.ipynb    # Kaggle T4 x2: TagRAG Inference, Ablation & NaiveRAG Baseline
│   ├── stage3_kaggle_lightrag_baseline.ipynb      # Kaggle T4 x2: Chạy LightRAG baseline (hỗ trợ resume)
│   ├── stage4_kaggle_evaluation.ipynb             # Kaggle T4 x2: Đánh giá Lớp 1 + 2 Open-Weights Judges + Tổng hợp
│   ├── stage5_kaggle_tagrag_hybrid.ipynb          # Kaggle T4 x2: Suy luận & chấm điểm TagRAG-Hybrid trên CV04
│   ├── stage5_kaggle_extra_experiments.ipynb      # Kaggle T4 x2: Kiểm chứng VPO_04 (v3->v4) & EXT_01 (đa miền)
│   └── stage5_kaggle_evidence_guided.ipynb        # Bước 5.9: Qwen3-4B trên 24 ngữ cảnh Hybrid đã lưu
├── outputs/
│   ├── graph/                                     # Đồ thị v1–v3, thống kê xây dựng và sơ đồ DAG
│   ├── inference/                                 # Câu trả lời và thống kê 9 phương pháp trên CV04 (84 QA)
│   ├── efficiency/                                # Bảng so sánh thời gian và chi phí (TagRAG vs LightRAG)
│   ├── analysis/                                  # Bảng, biểu đồ (300 DPI), 6 case studies & kiểm toán OCR Merge
│   ├── evaluation/                                # Báo cáo, điểm tự động Lớp 1 và 17 phiếu chấm LLM-as-a-Judge
│   ├── stage59/                                   # Thí nghiệm chọn bằng chứng, 24 câu và 99 cụm dữ kiện CV04
│   └── extra/                                     # Kết quả mở rộng VPO_04 (v3->v4, 96.53% reuse) & EXT_01 (AI/NLP)
├── report/                                        # Báo cáo ACL Short Paper 4 trang (LM40_Report.tex, LM40_Report.pdf và thư mục assets/)
├── docs/                                          # Bài báo gốc, hướng dẫn đề tài LM, OVERVIEW.md & TEAM_WORKFLOW.md
├── tests/
│   ├── test_stage0_corpus_and_eval.py             # Stage 0: Kiểm chứng ngữ liệu CV04 (129 docs, 746 chunks) & 99 key_facts
│   ├── test_stage1_tagrag_build.py                # Stage 1: Kiểm chứng OCR skeleton, DAG chống chu trình & TagRAG builder
│   ├── test_stage2_inference_and_baselines.py     # Stage 2: Kiểm chứng truy xuất chuỗi DAG, Ablation & NaiveRAG budget
│   ├── test_stage3_lightrag.py                    # Stage 3: Kiểm chứng LightRAG GraphML, resume checkpoint & mock pipeline
│   ├── test_stage4_evaluate.py                    # Stage 4: Unit test offline cho pipeline đánh giá 3 lớp & 2 Judges
│   ├── test_compare_ai_human.py                   # Đối chiếu thứ tự đáp án và hệ số đồng thuận
│   └── test_stage5_improvements.py                # Stage 5: Unit test offline cho TagRAG-Hybrid & OCR Merge Audit
└── README.md
```

---

## 3. Ngữ liệu & Pipeline Thực nghiệm (Stage 0 → Stage 5)

- **Stage 0 — Ngữ liệu chuẩn dóng hàng CV04 (`data/processed/`, [corpus_report.md](data/processed/corpus_report.md)):**
  - `src/stage0_preprocess_corpus.py` tích hợp **544 tác phẩm / 9.557 dòng song song 4 cột** đã hiệu đính bản in (`04_dong_hang/VPO_0X_parallel.tsv`) cùng hệ thống tiểu dẫn, tiểu sử, lý luận và khảo chứng học thuật thành **129 docs / 746 chunks** (`448.992` từ sạch, `~714.074` tokens; TB `660.1` từ/chunk).
  - Bộ đánh giá `data/eval/eval_questions.jsonl` gồm **84 câu hỏi** (60 Group A + 24 Group B, 99 `key_facts`), với **99/99 (100%) key facts** có chứng cứ trực tiếp trong ngữ liệu và toàn bộ `source_doc_ids` đã ánh xạ chính xác.
  - Tập mở rộng `data/extra/` (`VPO_04` *Truyền kỳ mạn lục* + `EXT_01` *Vi-AI-NLP* + 16 câu hỏi) và kết quả `outputs/inference/zeroshot.jsonl` đã sẵn sàng.
- **Stage 1 → Stage 5 — Kết quả Thực nghiệm Hoàn thiện (Kaggle GPU `T4 × 2`, `Qwen/Qwen3-4B` + `BAAI/bge-m3`):**
  - **Đồ thị tăng dần CV04 (`v1 → v3`):** `4.32h` (`9,710` calls, `0` lỗi), `Vo=3,575`, `Vd=4,675`, `Ed=5,066` (DAG chuẩn bậc 3, tái sử dụng miền **86.20%** ở `v3`, semantic inheritance cosine `0.8101` vs `0.6368` ngẫu nhiên) — nhanh gấp **2.63×** `LightRAG` (`11.35h`).
  - **Đánh giá CV04** gồm 84 câu hỏi và 9 phương pháp. Khi đảo thứ tự rồi tính nửa điểm cho mỗi phiếu bất đồng, Full đạt 61,90% trước NaiveRAG và 61,61% trước LightRAG. Riêng với NaiveRAG, Full thắng cả hai chiều ở 59/168 phiếu (35,12%). Aya chọn vị trí thứ hai trong 90,4% lượt chấm.
  - **Trên 24 câu đa dữ kiện**, Hybrid khớp từ khóa với 73/99 dữ kiện trong ngữ cảnh và 58/99 trong câu trả lời. Hybrid có ROUGE-L 0,1447, BERTScore 0,8431 và cùng đạt 13/99 khớp ngữ nghĩa với bản bỏ fusion. Ngân sách mục tiêu là 3.200 token, tối đa quan sát được là 3.236 token ước tính.
  - **Kiểm tra độ nhạy** trên chính các câu trả lời đã lưu. Khi bỏ mã sách khỏi câu trả lời và dữ kiện tham chiếu, Hybrid còn 52 lượt khớp, NaiveRAG 51 và Full 38. Khoảng tin cậy bootstrap 95% cho chênh lệch Hybrid trừ NaiveRAG ở thước đo gốc là [−8,1, 14,3] điểm phần trăm, chưa đủ để kết luận Hybrid vượt NaiveRAG.
  - **Kiểm toán OCR ngoại tuyến** đánh dấu 7/178 quy tắc và đề xuất đảo chiều 55/171 quy tắc còn lại. Bộ lọc phát hiện 1/3 ca gộp nhầm thực thể và xử lý đúng 5/5 ca kiểm tra chiều chuẩn hóa. Các thay đổi này chưa được áp dụng vào lượt sinh câu trả lời.
  - **Mở rộng Stage 5** thêm 91 đoạn *Truyền kỳ mạn lục* trong 0,70 giờ, tái sử dụng 96,53% miền. Qwen2.5-14B chấm Hybrid so với Full đạt 25% trên CV04, 62,5% trên VPO_04 và 43,75% trên EXT_01. Mỗi tập mới chỉ có 8 câu. Full và Hybrid cùng khớp 15/16 và 12/12 dữ kiện tương ứng.
  - Xem lộ trình đầy đủ Stage 0 → Stage 5 tại [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) và báo cáo đầy đủ tại [report/LM40_Report.pdf](report/LM40_Report.pdf).

### Kiểm tra tên riêng và mốc thời gian trên CPU

Chạy `python -B src/stage5_kfr_strict.py` để chấm lại câu trả lời đã lưu trên CV04, VPO_04 và EXT_01. Thêm `--check6` để đối chiếu với phiếu chấm tay có sẵn trên máy. KFR nghiêm ngặt yêu cầu đủ các tên và mốc thời gian đã đánh dấu trong từng cụm dữ kiện. Điểm gốc của Stage 4 được giữ riêng.

[Cách tính và giới hạn](outputs/analysis/kfr_strict/README.md) · [Dữ kiện đã đánh dấu](data/eval/kfr_requirements.json) · [Kết quả từng phương pháp](outputs/analysis/kfr_strict/summary.json)

### 5.6 · Dữ kiện từ ngữ cảnh đến câu trả lời

Chạy `python -B src/stage5_evidence_retention.py` trên CPU. Trên CV04, Hybrid khớp 23 cụm trong ngữ cảnh và 19 trong câu trả lời, với 16 cụm khớp ở cả hai nơi. [Phân tích theo từng phương pháp và từng phần ngữ cảnh](outputs/analysis/evidence_retention/README.md) · [Dữ liệu từng lượt](outputs/analysis/evidence_retention/facts.jsonl)

### 5.7 · Kiểm định theo câu hỏi

Chạy `python -B src/stage5_significance.py` với NumPy và dữ liệu bước 5.6. Trên 24 câu nhóm B của CV04, Hybrid hơn Full 14,1 điểm phần trăm về Strict KFR trong ngữ cảnh. Sau hiệu chỉnh Holm cho tám phép so sánh, chưa có kết quả nào đạt ngưỡng 0,05. [Bảng kiểm định và phân tích độ nhạy](outputs/analysis/significance/README.md) · [Số liệu theo câu hỏi](outputs/analysis/significance/per_question.json)

### 5.8 · Phân tích lỗi

Chạy `python -B src/stage5_error_analysis.py` với kết quả bước 5.6. Trong 30 lượt mà ngữ cảnh và câu trả lời của ba hệ thống chính đều đạt Strict KFR, AI đánh giá 9 lượt đủ, 14 lượt thiếu và 7 lượt sai. [Ví dụ đối chiếu văn bản CV04 và đánh giá của người chấm](outputs/analysis/error_analysis/README.md) · [Chi tiết từng lượt](outputs/analysis/error_analysis/facts.jsonl)

### 5.9 · Sinh câu trả lời dựa trên bằng chứng

Đã chạy đủ 24 câu nhóm B trên cùng ngữ cảnh Hybrid. Khi đánh dấu bằng chứng trước khi viết, ROUGE-L tăng từ 0,1447 lên 0,1566, nhưng Strict KFR giảm từ 19 xuống 14/99 và số cụm giữ được từ ngữ cảnh giảm từ 16 xuống 11/23. Chênh lệch Strict KFR chưa có ý nghĩa thống kê (p = 0,1875). Lời nhắc mới cũng yêu cầu trả lời ngắn hơn. Nhóm giữ Hybrid làm phương pháp chính và trình bày thí nghiệm này ở mục 6.4 của báo cáo. Xem [phân tích và dữ liệu 5.9](outputs/stage59/README.md).

Nhập [notebook 5.9](notebooks/stage5_kaggle_evidence_guided.ipynb) vào Kaggle, chọn GPU T4 ×2, bật Internet và chạy tất cả các ô. Notebook có sẵn mã và dữ liệu. Qwen3-4B chọn các đoạn hỗ trợ trước khi trả lời, dùng chung giới hạn 768 token sinh cho cả hai lượt. [Hướng dẫn chạy thử, chạy tiếp và tải kết quả](docs/STAGE_5_9_KAGGLE.md).

### Đối chiếu AI và người chấm

AI đánh giá 72 câu trả lời của NaiveRAG, TagRAG Full và TagRAG-Hybrid trên 24 câu nhóm B của CV04. Một thành viên nhóm chấm 6 câu với tên phương pháp được ẩn. Trên cùng 25 cụm dữ kiện và ba phương pháp, hai bên trùng **65/75 nhãn** (86,7%, Cohen’s κ = 0,755) và **5/6 lựa chọn tổng thể**. Trong 9/10 lần lệch nhãn, người chấm chọn *Sai* còn AI chọn *Thiếu*.

[Xem cách chọn mẫu](docs/HUMAN_EVALUATION.md) · [Nhận xét từng câu](local/ai_check/README.md) · [Kết quả đối chiếu](local/agreement.json)

### Tái tạo báo cáo

Từ thư mục gốc, dùng Python có NumPy và Matplotlib, Tectonic và phông Times New Roman. Các lệnh dưới đây chạy lại phân tích 5.6–5.8 từ dữ liệu đã lưu, tạo ba hình PDF vector và biên dịch báo cáo. Không cần GPU hay gọi lại mô hình. Nếu dùng kết quả đã lưu trong `outputs/analysis/`, chỉ cần hai lệnh cuối.

```bash
python -B src/stage5_evidence_retention.py
python -B src/stage5_significance.py
python -B src/stage5_error_analysis.py
python -B report/assets/figures.py
tectonic report/LM40_Report.tex
```

## 4. Kiểm tra cục bộ (Local CPU)

```bash
git clone https://github.com/LGKAI/TagRAG.git
cd TagRAG
pip install -r requirements.txt

# Kiểm tra Stage 0–5 và công cụ tổng hợp phiếu đánh giá thủ công
python -B -m unittest discover -s tests -v
```

### Tái tạo Stage 0 từ CV04

Kaggle dùng trực tiếp `data/processed` và `data/eval`. Để dựng lại ở máy cá nhân, đặt ba thư mục `CV04_VPO_01` đến `CV04_VPO_03` trong `data/CV04/`. Không cần PDF, ảnh, `raw_data` hoặc thư mục Project0.

- Cả ba sách dùng cặp TSV `parallel` và `provenance` trong `04_dong_hang/`.
- VPO_01 và VPO_03 dùng thêm `02_ocr_tho/ocr_results.jsonl`. VPO_03 cần bản dịch trang 25 trong `01_nguon/bai_03_thien_tong_chi_nam_tu_dich_nghia.txt`.
- VPO_02 của Project0 bắt đầu ở trang 134. [Văn xuôi bổ sung](data/supplements/vpo02_prose.json) tách từ corpus đã xử lý ở commit `5526e81`, gồm 13 mục mở đầu và chú giải theo `work_id`. Các tác phẩm được dựng từ TSV. Bộ đếm xử lý trang OCR của VPO_02 bằng 0 vì bước này đọc văn bản sạch.
- TSV có bốn cột. Corpus lưu phiên âm, dịch nghĩa và dịch thơ theo tác phẩm. Nguyên văn chữ Hán và liên kết từng dòng nằm ở CV04.

Chạy từ thư mục gốc với Python 3.10 trở lên.

```bash
python -B src/stage0_preprocess_corpus.py
python -B src/stage0_build_eval_dataset.py --build --verify
python -B -m unittest discover -s tests -p "test_stage0*.py"
```

Kết quả chuẩn là 129 tài liệu, 746 đoạn, 84 câu hỏi và 99 dữ kiện. Kiểm tra tự động chỉ xác nhận cấu trúc và các điều kiện đối chiếu trong mã. Cần đọc nguồn để xác nhận ý nghĩa từng dữ kiện.
