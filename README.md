# TagRAG — Vi-HanNom-RAG Benchmark (v2 Aligned Corpus)

Đồ án môn **Xử lý Ngôn ngữ Tự nhiên (NLP)** — Nhóm 4 thành viên: **Lê Gia Khánh (24122005)**, **Trần Trung Hiếu (24122033)**, **Phạm Chấn Khoa (24122038)**, **Cái Hoàng Bảo Kin (24122040)**.

> **Bài báo gốc:** *TagRAG: Tag-guided Hierarchical Knowledge Graph Retrieval-Augmented Generation*  
> Wenbiao Tao, Xinyuan Li, Yunshi Lan, Weining Qian (ECNU) — **Findings of ACL 2026**, pp. 6434–6456 (CORE A* / Scopus Q1).

- **Hướng dẫn chia việc & chạy lại v2 cho 4 thành viên:** [docs/TEAM_WORKFLOW_V2.md](docs/TEAM_WORKFLOW_V2.md)
- **Báo cáo tiền xử lý ngữ liệu v2 (100% dóng hàng CV04):** [data/processed/DATA_REPORT.md](data/processed/DATA_REPORT.md)
- **Kế hoạch nghiên cứu gốc:** [docs/TagRAG_Research_Plan.md](docs/TagRAG_Research_Plan.md)
- **Lưu trữ kết quả v1 (trước khi sửa lỗi dóng hàng):** Git tag `archive/v1-pre-alignment`

---

## 1. Trạng thái Dự án Hiện tại (Reset v2 — Ngữ liệu Dóng hàng 100%)

Sau khi hoàn thiện quy trình kiểm định dóng hàng bản in **CV04** cho cả 3 bộ tư liệu văn thơ Hán–Việt (khắc phục hoàn toàn lỗi lệch dòng OCR trước đây: **9.557 dòng song song 4 cột / 544 tác phẩm / 12.199 bản hiệu đính ảnh scan / 0 lệch Hán–Âm / 0 dồn đoạn**), toàn bộ kho mã nguồn đã được **chuẩn hóa tên theo Stage 0 → Stage 6** và dọn sạch các kết quả cũ sinh từ ngữ liệu chưa dóng hàng để tái chạy chuẩn chỉ:

| Thành phần | Trạng thái | Ghi chú |
| :--- | :--- | :--- |
| **Stage 0 — Ngữ liệu v2 (`data/processed/`)** | **Đã hoàn tất & kiểm chứng** | **129 docs / 746 chunks** (`448.992` từ sạch, `~714.074` tokens; TB `660.1` từ/chunk, min `132`, max `932`). |
| **Bộ đánh giá (`data/eval/questions.jsonl`)** | **Đã đồng bộ & kiểm chứng** | **84 câu hỏi** (60 Group A + 24 Group B, 99 `key_facts`), ánh xạ 100% `source_doc_ids` sang 129 docs mới; **99/99 (100%) key facts** có chứng cứ đơn tài liệu. |
| **Ngữ liệu mở rộng (`data/extra/`)** | **Giữ nguyên (100% PASS)** | `VPO_04` (*Truyền kỳ mạn lục*, 91 chunks) + `EXT_01` (*Vi-AI-NLP*, 59 chunks) + 16 câu hỏi mở rộng. |
| **Baseline Zero-shot (`outputs/inference/zeroshot.*`)** | **Giữ nguyên (100% hợp lệ)** | Không dùng corpus; 84 câu hỏi giữ nguyên văn nên không cần chạy lại. |
| **Stage 1 → Stage 6 (Graph, RAG Inference, Eval, Hybrid v1/v2)** | **Sẵn sàng chạy lại trên Kaggle T4×2** | Đã xóa toàn bộ output cũ sinh từ corpus lỗi dóng hàng; xem phân công 4 người trong [docs/TEAM_WORKFLOW_V2.md](docs/TEAM_WORKFLOW_V2.md). |

---

## 2. Cấu trúc Thư mục Dự án (Chuẩn hóa Stage 0 → Stage 6)

```text
Project1_TagRAG/
├── config.json                                    # Cấu hình LLM (Qwen/Qwen3-4B), Embedding (BAAI/bge-m3) & Root Domain
├── requirements.txt                               # Thư viện Python cho toàn pipeline
├── data/
│   ├── van_tho_han_viet/                          # [IGNORED ~1.5GB] Dữ liệu gốc CV04 (PDF, PNG, OCR, TSV) — chỉ dùng khi chạy lại Stage 0
│   ├── processed/                                 # [COMMITTED] Ngữ liệu v2 đã dóng hàng 100% (129 docs, 746 chunks)
│   │   ├── corpus_docs.jsonl
│   │   ├── corpus_chunks.jsonl
│   │   ├── corpus_stats.json
│   │   └── DATA_REPORT.md
│   ├── eval/                                      # [COMMITTED] Bộ 84 câu hỏi đánh giá (60 Group A + 24 Group B, 99 key_facts)
│   │   ├── questions.jsonl
│   │   └── EVAL_DATASET_REPORT.md
│   └── extra/                                     # [COMMITTED] 2 tập ngữ liệu mở rộng đã kiểm chứng (VPO_04 & EXT_01, 150 chunks, 16 QA)
│       ├── vpo04_docs.jsonl / vpo04_chunks.jsonl
│       ├── ext01_docs.jsonl / ext01_chunks.jsonl
│       ├── questions_extra.jsonl
│       └── EXTRA_DATA_REPORT.md
├── src/
│   ├── llm_client.py                              # Client OpenAI-compatible (đa replica vLLM + MockLLMClient)
│   ├── prompts_vi.py                              # Bộ prompt tiếng Việt tinh chỉnh từ Appendix C bài báo TagRAG
│   ├── stage0_preprocess_corpus.py                # Stage 0: Tiền xử lý đa nền tảng từ CV04 parallel TSV + khảo chứng học thuật
│   ├── stage0_build_eval_dataset.py               # Stage 0: Sinh & kiểm chứng bộ 84 câu hỏi đánh giá
│   ├── stage0_fetch_extra_data.py                 # Stage 0/6: Tải & kiểm chứng VPO_04 và EXT_01
│   ├── stage0_build_extra_eval.py                 # Stage 0/6: Sinh & kiểm chứng 16 câu hỏi mở rộng
│   ├── stage1_tagrag_builder.py                   # Stage 1: Trích xuất Object Tags, OCR-merge, DAG chống chu trình & Fusion
│   ├── stage1_analyze_graph.py                    # Stage 1: Phân tích cấu trúc DAG, Semantic Inheritance & vẽ sơ đồ DAG
│   ├── stage2_tagrag_infer.py                     # Stage 2: Suy luận TagRAG (Full, w/o Chain, w/o Fusion, Incremental v1/v2)
│   ├── stage2_baseline_zeroshot.py                # Stage 2: Baseline 1 — Zero-shot LLM (đã có kết quả hợp lệ)
│   ├── stage2_baseline_naiverag.py                # Stage 2: Baseline 2 — NaiveRAG (BGE-M3 Dense Retrieval)
│   ├── stage3_baseline_lightrag.py                # Stage 3: Baseline 3 — LightRAG (Graph-RAG nhẹ, hỗ trợ resume)
│   ├── stage4_evaluate.py                         # Stage 4: Đánh giá 3 lớp (ROUGE-L/BERTScore/KFR + 2 Judges đảo vị trí)
│   ├── stage4_build_efficiency_table.py           # Stage 4: Tổng hợp bảng Performance–Efficiency
│   ├── stage5_analyze_results.py                  # Stage 5: Phân tích định lượng, kiểm tra checksum & vẽ biểu đồ (300 DPI)
│   ├── stage5_audit_ocr_merges.py                 # Stage 5: Kiểm toán Context-Gated + Frequency-Guided OCR Merge
│   ├── stage5_tagrag_hybrid_v1.py                 # Stage 5: Đề xuất v1 — TagRAG-Hybrid v1 (Summary + NaiveRAG Source Spans)
│   └── stage6_tagrag_hybrid_v2.py                 # Stage 6: Đề xuất chính — TagRAG-Hybrid v2 (BM25+Dense RRF, Adaptive Routing)
├── notebooks/
│   ├── stage1_kaggle_tagrag_build.ipynb           # Kaggle T4×2: Build đồ thị TagRAG tăng dần v1 → v3 (~4h)
│   ├── stage2_kaggle_baselines_and_infer.ipynb    # Kaggle T4×2: NaiveRAG + TagRAG Full / Ablation / Incremental (~1.5h)
│   ├── stage3_kaggle_lightrag_baseline.ipynb      # Kaggle T4×2: LightRAG Indexing & Inference (~8–10h, hỗ trợ resume)
│   ├── stage4_kaggle_evaluation.ipynb             # Kaggle T4×2: Chấm Lớp 1 + 2 Open-Weights Judges (Qwen2.5-14B & Aya-8B)
│   ├── stage5_kaggle_tagrag_hybrid_v1.ipynb       # Kaggle T4×2: Chạy & chấm TagRAG-Hybrid v1
│   └── stage6_kaggle_tagrag_hybrid_v2.ipynb       # Kaggle T4×2: Chạy & chấm TagRAG-Hybrid v2 + ablation
├── outputs/
│   ├── graph/                                     # Đồ thị, thống kê xây dựng & sơ đồ DAG (chờ chạy Stage 1 v2)
│   ├── inference/                                 # Đã giữ zeroshot.jsonl & zeroshot_stats.json; chờ Stage 2–6 v2
│   ├── efficiency/                                # Bảng thời gian & chi phí (chờ Stage 4 v2)
│   ├── evaluation/                                # Điểm tự động, phiếu chấm & báo cáo đánh giá (chờ Stage 4–6 v2)
│   └── analysis/                                  # Biểu đồ (300 DPI), case studies & OCR audit (chờ Stage 5–6 v2)
├── report/                                        # Báo cáo ACL 4 trang (report.tex/pdf), references.bib & slide.pdf (cập nhật sau v2)
├── docs/                                          # Bài báo gốc, hướng dẫn đề tài LM, TEAM_WORKFLOW_V2.md
└── tests/
    ├── test_stage0_corpus_and_eval.py             # Kiểm chứng ngữ liệu v2 (129 docs, 746 chunks) & độ phủ 99 key_facts
    ├── test_stage4_evaluate.py                    # Unit test offline cho pipeline đánh giá Stage 4
    ├── test_stage5_improvements.py                # Unit test offline cho Stage 5 (Hybrid v1 & OCR Merge Audit)
    └── test_stage6_hybrid_v2.py                   # Unit test offline cho Stage 6 (Extra Data, Hybrid v2 & BM25+RRF)
```

---

## 3. Kiểm tra nhanh trên máy Local (CPU)

```bash
git clone https://github.com/LGKAI/TagRAG.git
cd TagRAG
pip install -r requirements.txt

# Chạy toàn bộ 16 unit test kiểm chứng ngữ liệu v2 + toàn bộ pipeline (mất ~5 giây)
python -B -m unittest discover -s tests -v
```

Nếu muốn chạy lại Stage 0 từ bộ dữ liệu gốc CV04 (~1.5 GB), đặt thư mục `van_tho_han_viet/` vào `data/van_tho_han_viet/` rồi chạy:

```bash
python src/stage0_preprocess_corpus.py
```
