# Báo Cáo Đánh Giá Toàn Diện TagRAG (Stage 4 — Vi-HanNom-RAG)

- **Thời điểm tổng hợp:** `2026-12-25 03:21:39`
- **Phương pháp có sẵn:** `lightrag`, `naiverag`, `tagrag_full`, `tagrag_hybrid`, `tagrag_v1`, `tagrag_v2`, `tagrag_wo_chain`, `tagrag_wo_fusion`, `zeroshot`
- **Judge models:** `{'aya8b': 'Orion-zhen/aya-expanse-8b-AWQ', 'qwen14b': 'Qwen/Qwen2.5-14B-Instruct-AWQ'}`

## 1. Lớp 1 — Độ đo Tự động trên Group B (24 câu Grounded Multi-fact QA, 99 Key Facts)

> Tokenizer ROUGE-L: `vietnamese_unicode_word_nfc (clean_markdown + lower + [0-9a-zà-ỹ]+)`

| Method | ROUGE-L F1 | ROUGE-L Recall | BERTScore F1 | BGE-M3 Cosine | Key-Fact Lexical Recall | Key-Fact Semantic Recall |
|---|---:|---:|---:|---:|---:|---:|
| `zeroshot` | 0.1136 | 0.1954 | 0.8323 | 0.6972 | 39.39% (39/99) | 4.04% (4/99) |
| `naiverag` | 0.1321 | 0.2291 | 0.8404 | 0.7180 | 54.55% (54/99) | 8.08% (8/99) |
| `tagrag_full` | 0.1220 | 0.2172 | 0.8389 | 0.7060 | 42.42% (42/99) | 11.11% (11/99) |
| `tagrag_wo_chain` | 0.1221 | 0.2179 | 0.8380 | 0.7165 | 49.49% (49/99) | 9.09% (9/99) |
| `tagrag_wo_fusion` | 0.1214 | 0.2179 | 0.8365 | 0.7029 | 45.45% (45/99) | 13.13% (13/99) |
| `tagrag_v1` | 0.1127 | 0.2003 | 0.8338 | 0.6897 | 38.38% (38/99) | 6.06% (6/99) |
| `tagrag_v2` | 0.1196 | 0.2113 | 0.8381 | 0.7066 | 44.44% (44/99) | 8.08% (8/99) |
| `lightrag` | 0.1219 | 0.2052 | 0.8360 | 0.7093 | 39.39% (39/99) | 7.07% (7/99) |
| `tagrag_hybrid` | 0.1447 | 0.2485 | 0.8431 | 0.7206 | 58.59% (58/99) | 13.13% (13/99) |

## 2. Lớp 2 — Pairwise LLM-as-a-Judge Win Rate (%) (Đảo vị trí A/B, Tổng hợp mọi Judge)

| Cặp so sánh (`A` vs `B`) | N (votes) | Comprehensiveness (A%) | Diversity (A%) | Empowerment (A%) | **Overall (A%)** | Pos. Consistency |
|---|---:|---:|---:|---:|---:|---:|
| `tagrag_full` vs `zeroshot` | 168 | 55.65% | 63.99% | 60.12% | **60.12%** | 46.4% |
| `tagrag_full` vs `naiverag` | 168 | 63.69% | 53.87% | 61.90% | **61.90%** | 46.4% |
| `tagrag_full` vs `tagrag_wo_chain` | 168 | 50.60% | 50.89% | 52.08% | **52.08%** | 37.5% |
| `tagrag_full` vs `tagrag_wo_fusion` | 168 | 63.10% | 57.14% | 61.90% | **61.90%** | 40.5% |
| `tagrag_v2` vs `tagrag_v1` | 168 | 52.38% | 57.44% | 54.46% | **54.46%** | 33.9% |
| `tagrag_full` vs `tagrag_v2` | 168 | 46.73% | 48.51% | 47.32% | **47.32%** | 38.7% |
| `tagrag_full` vs `lightrag` | 168 | 58.33% | 61.31% | 61.61% | **61.61%** | 48.2% |
| `tagrag_hybrid` vs `lightrag` | 84 | 52.98% | 55.95% | 48.21% | **48.21%** | 72.6% |
| `tagrag_hybrid` vs `naiverag` | 84 | 29.17% | 45.24% | 33.33% | **33.33%** | 71.4% |
| `tagrag_hybrid` vs `tagrag_full` | 84 | 20.83% | 31.55% | 25.00% | **25.00%** | 71.4% |

### Phân rã Overall Win Rate (A%) theo Nhóm câu hỏi & Phạm vi Sách

| Cặp so sánh | Group A | Group B | VPO_01 | VPO_02 | VPO_03 | VPO_01+02 | CROSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tagrag_full` vs `zeroshot` | 60.4% | 59.4% | 55.6% | 69.0% | 64.3% | 62.8% | 52.1% |
| `tagrag_full` vs `naiverag` | 62.5% | 60.4% | 65.3% | 61.9% | 65.5% | 63.5% | 56.2% |
| `tagrag_full` vs `tagrag_wo_chain` | 51.7% | 53.1% | 56.9% | 57.1% | 47.6% | 57.0% | 47.9% |
| `tagrag_full` vs `tagrag_wo_fusion` | 55.8% | 77.1% | 66.7% | 63.1% | 58.3% | 64.7% | 60.4% |
| `tagrag_v2` vs `tagrag_v1` | 51.7% | 61.5% | 50.0% | 50.0% | 63.1% | 50.0% | 54.2% |
| `tagrag_full` vs `tagrag_v2` | 47.5% | 46.9% | 45.8% | 52.4% | 48.8% | 49.4% | 42.7% |
| `tagrag_full` vs `lightrag` | 59.6% | 66.7% | 59.7% | 66.7% | 65.5% | 63.5% | 55.2% |
| `tagrag_hybrid` vs `lightrag` | 41.7% | 64.6% | 50.0% | 69.0% | 35.7% | 60.3% | 39.6% |
| `tagrag_hybrid` vs `naiverag` | 28.3% | 45.8% | 30.6% | 38.1% | 33.3% | 34.6% | 31.2% |
| `tagrag_hybrid` vs `tagrag_full` | 24.2% | 27.1% | 30.6% | 28.6% | 9.5% | 29.5% | 31.2% |

### Độ đồng thuận Liên giám khảo (Inter-Judge Agreement)

| Tiêu chí | Số cặp đánh giá | Raw Agreement (%) | Cohen's $\kappa$ |
|---|---:|---:|---:|
| Comprehensiveness | 588 | 37.76% | 0.0282 |
| Diversity | 588 | 42.18% | 0.0727 |
| Empowerment | 588 | 42.18% | 0.1126 |
| Overall Winner | 588 | 42.18% | 0.1126 |

## 3. Lớp 3 — Ứng viên Phân tích Định tính & Error Analysis

- **TagRAG thắng tuyệt đối NaiveRAG trên câu `CROSS`:** `1` ứng viên.
- **NaiveRAG thắng tuyệt đối TagRAG (nghi ngờ Local-detail loss):** `1` ứng viên.
- **TagRAG Full thắng tuyệt đối w/o Chain:** `4` ứng viên.
- **Câu hỏi liên quan thực thể kiểm toán OCR-merge:** `15` câu.

### Ví dụ TagRAG thắng NaiveRAG (CROSS)
- **`q_036`** (`CROSS`): Xây dựng chuyên khảo về Tam giáo đồng nguyên ở Việt Nam có thể trích xuất và đối chiếu những lớp tư liệu gốc nào từ ba công trình trên?

### Ví dụ NaiveRAG thắng TagRAG (Local-detail loss)
- **`q_074`** (`VPO_03`): Thân thế, vai trò quân sự – ngoại giao và cấu trúc bộ Thượng sĩ ngữ lục của Trần Tung (Tuệ Trung Thượng Sĩ) được khảo cứu ra sao?

### Câu hỏi liên quan kiểm toán OCR-merge
- **`q_007`** (`VPO_01` | OCR: `['Nguyễn Du']`): Biến cố chính trị và cảnh ngộ giáng trích hoặc thời loạn đã định hình tâm thế sáng tác của các văn nhân từ thời Đường–Tống đến Nguyễn Du, Đinh Nhật Thận, Kỳ Đồng như thế nào?
- **`q_033`** (`VPO_03` | OCR: `['Trần Thái Tông']`): Chuyển biến cán cân quyền lực tư tưởng từ Phật giáo Trúc Lâm sang Nho học quan phương từ triều Trần Thái Tông đến triều Trần Minh Tông diễn ra như thế nào?
- **`q_048`** (`VPO_03` | OCR: `['Thiền uyển tập anh']`): Quy trình khảo đính các dị bản từ nhiều bộ sử và thi tuyển như ĐVSKTT, Thiền uyển tập anh, Thượng sĩ ngữ lục giúp khắc phục những hạn chế văn bản nào?
- **`q_066`** (`VPO_01` | OCR: `['Nguyễn Du']`): Ba tác phẩm của các tác gia Việt Nam ở phần cuối Hán Văn Tinh Túy (Chuyện cô Cầm của Nguyễn Du, Thu dạ lữ hoài ngâm của Đinh Nhật Thận, Thu dạ hoài ngâm của Kỳ Đồng) ghi nhận những thông tin tiểu sử và đặc điểm nghệ thuật nào?
- **`q_069`** (`VPO_02` | OCR: `['Thiền uyển tập anh']`): Tác phẩm từ sớm nhất hiện còn của Việt Nam là bài nào, do ai sáng tác trong hoàn cảnh nào, và sách đã khảo biện việc hiệu đính tên điệu của bài này qua các thư tịch ra sao?
