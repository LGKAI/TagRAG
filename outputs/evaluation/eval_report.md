# Báo Cáo Đánh Giá Toàn Diện TagRAG (Stage 4 — Vi-HanNom-RAG)

- **Thời điểm tổng hợp:** `2026-12-21 17:30:57`
- **Phương pháp có sẵn:** `lightrag`, `naiverag`, `tagrag_full`, `tagrag_hybrid`, `tagrag_hybrid_v2`, `tagrag_hybrid_v2_global_heavy`, `tagrag_v1`, `tagrag_v2`, `tagrag_wo_chain`, `tagrag_wo_fusion`, `zeroshot`
- **Judge models:** `{'aya8b': 'Orion-zhen/aya-expanse-8b-AWQ', 'qwen14b': 'Qwen/Qwen2.5-14B-Instruct-AWQ'}`

## 1. Lớp 1 — Độ đo Tự động trên Group B (24 câu Grounded Multi-fact QA, 99 Key Facts)

> Tokenizer ROUGE-L: `vietnamese_unicode_word_nfc (clean_markdown + lower + [0-9a-zà-ỹ]+)`

| Method | ROUGE-L F1 | ROUGE-L Recall | BERTScore F1 | BGE-M3 Cosine | Key-Fact Lexical Recall | Key-Fact Semantic Recall |
|---|---:|---:|---:|---:|---:|---:|
| `zeroshot` | 0.1136 | 0.1954 | 0.8323 | 0.6972 | 39.39% (39/99) | 4.04% (4/99) |
| `naiverag` | 0.1318 | 0.2302 | 0.8435 | 0.7243 | 52.53% (52/99) | 10.10% (10/99) |
| `tagrag_full` | 0.1189 | 0.2074 | 0.8354 | 0.7043 | 35.35% (35/99) | 7.07% (7/99) |
| `tagrag_wo_chain` | 0.1221 | 0.2190 | 0.8372 | 0.7076 | 40.40% (40/99) | 12.12% (12/99) |
| `tagrag_wo_fusion` | 0.1224 | 0.2187 | 0.8356 | 0.7054 | 37.37% (37/99) | 6.06% (6/99) |
| `tagrag_v1` | 0.1184 | 0.2101 | 0.8341 | 0.6954 | 34.34% (34/99) | 7.07% (7/99) |
| `tagrag_v2` | 0.1230 | 0.2153 | 0.8371 | 0.7075 | 40.40% (40/99) | 10.10% (10/99) |
| `lightrag` | 0.1230 | 0.2064 | 0.8357 | 0.7187 | 36.36% (36/99) | 8.08% (8/99) |
| `tagrag_hybrid` | 0.1349 | 0.2341 | 0.8421 | 0.7201 | 52.53% (52/99) | 14.14% (14/99) |
| `tagrag_hybrid_v2` | 0.1571 | 0.2641 | 0.8521 | 0.7505 | 59.60% (59/99) | 22.22% (22/99) |
| `tagrag_hybrid_v2_global_heavy` | 0.1516 | 0.2577 | 0.8495 | 0.7551 | 54.55% (54/99) | 16.16% (16/99) |

## 2. Lớp 2 — Pairwise LLM-as-a-Judge Win Rate (%) (Đảo vị trí A/B, Tổng hợp mọi Judge)

| Cặp so sánh (`A` vs `B`) | N (votes) | Comprehensiveness (A%) | Diversity (A%) | Empowerment (A%) | **Overall (A%)** | Pos. Consistency |
|---|---:|---:|---:|---:|---:|---:|
| `tagrag_full` vs `zeroshot` | 168 | 53.57% | 64.58% | 61.90% | **61.90%** | 48.8% |
| `tagrag_full` vs `naiverag` | 168 | 61.01% | 55.65% | 56.85% | **56.85%** | 44.6% |
| `tagrag_full` vs `tagrag_wo_chain` | 168 | 52.98% | 54.76% | 51.79% | **51.79%** | 42.9% |
| `tagrag_full` vs `tagrag_wo_fusion` | 168 | 61.01% | 60.71% | 59.82% | **59.82%** | 42.3% |
| `tagrag_v2` vs `tagrag_v1` | 168 | 60.71% | 53.57% | 56.55% | **56.55%** | 33.3% |
| `tagrag_full` vs `tagrag_v2` | 168 | 48.21% | 53.27% | 51.49% | **51.49%** | 42.3% |
| `tagrag_full` vs `lightrag` | 168 | 61.31% | 69.35% | 70.24% | **70.24%** | 50.0% |
| `tagrag_hybrid_v2` vs `naiverag` | 84 | 73.21% | 87.50% | 86.31% | **86.31%** | 77.4% |
| `tagrag_hybrid_v2` vs `tagrag_full` | 84 | 67.26% | 77.38% | 80.95% | **80.95%** | 76.2% |
| `tagrag_hybrid_v2` vs `tagrag_hybrid` | 84 | 80.95% | 81.55% | 89.29% | **89.29%** | 88.1% |
| `tagrag_hybrid` vs `lightrag` | 84 | 64.29% | 63.10% | 61.90% | **61.90%** | 73.8% |
| `tagrag_hybrid` vs `naiverag` | 84 | 36.90% | 58.93% | 47.62% | **47.62%** | 71.4% |
| `tagrag_hybrid` vs `tagrag_full` | 84 | 33.33% | 41.67% | 33.33% | **33.33%** | 66.7% |

### Phân rã Overall Win Rate (A%) theo Nhóm câu hỏi & Phạm vi Sách

| Cặp so sánh | Group A | Group B | VPO_01 | VPO_02 | VPO_03 | VPO_01+02 | CROSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tagrag_full` vs `zeroshot` | 62.5% | 60.4% | 58.3% | 65.5% | 58.3% | 62.2% | 64.6% |
| `tagrag_full` vs `naiverag` | 56.7% | 57.3% | 54.2% | 61.9% | 57.1% | 58.3% | 54.2% |
| `tagrag_full` vs `tagrag_wo_chain` | 50.4% | 55.2% | 51.4% | 52.4% | 50.0% | 51.9% | 53.1% |
| `tagrag_full` vs `tagrag_wo_fusion` | 57.9% | 64.6% | 47.2% | 69.0% | 65.5% | 59.0% | 56.2% |
| `tagrag_v2` vs `tagrag_v1` | 56.7% | 56.2% | 59.7% | 54.8% | 53.6% | 57.0% | 58.3% |
| `tagrag_full` vs `tagrag_v2` | 47.9% | 60.4% | 50.0% | 51.2% | 50.0% | 50.6% | 54.2% |
| `tagrag_full` vs `lightrag` | 67.9% | 76.0% | 65.3% | 70.2% | 67.9% | 68.0% | 76.0% |
| `tagrag_hybrid_v2` vs `naiverag` | 90.0% | 77.1% | 88.9% | 85.7% | 85.7% | 87.2% | 85.4% |
| `tagrag_hybrid_v2` vs `tagrag_full` | 84.2% | 72.9% | 88.9% | 57.1% | 92.9% | 71.8% | 85.4% |
| `tagrag_hybrid_v2` vs `tagrag_hybrid` | 89.2% | 89.6% | 97.2% | 71.4% | 97.6% | 83.3% | 91.7% |
| `tagrag_hybrid` vs `lightrag` | 54.2% | 81.2% | 47.2% | 83.3% | 52.4% | 66.7% | 62.5% |
| `tagrag_hybrid` vs `naiverag` | 45.8% | 52.1% | 33.3% | 71.4% | 50.0% | 53.9% | 35.4% |
| `tagrag_hybrid` vs `tagrag_full` | 34.2% | 31.2% | 25.0% | 47.6% | 35.7% | 37.2% | 25.0% |

### Độ đồng thuận Liên giám khảo (Inter-Judge Agreement)

| Tiêu chí | Số cặp đánh giá | Raw Agreement (%) | Cohen's $\kappa$ |
|---|---:|---:|---:|
| Comprehensiveness | 588 | 40.99% | 0.0759 |
| Diversity | 588 | 36.90% | 0.0547 |
| Empowerment | 588 | 37.93% | 0.0881 |
| Overall Winner | 588 | 37.93% | 0.0881 |

## 3. Lớp 3 — Ứng viên Phân tích Định tính & Error Analysis

- **TagRAG thắng tuyệt đối NaiveRAG trên câu `CROSS`:** `0` ứng viên.
- **NaiveRAG thắng tuyệt đối TagRAG (nghi ngờ Local-detail loss):** `1` ứng viên.
- **TagRAG Full thắng tuyệt đối w/o Chain:** `5` ứng viên.
- **Câu hỏi liên quan thực thể kiểm toán OCR-merge:** `15` câu.

### Ví dụ NaiveRAG thắng TagRAG (Local-detail loss)
- **`q_075`** (`VPO_03`): Vai trò lãnh đạo và đường lối kháng chiến chống Nguyên–Mông của Trần Quốc Tuấn và vua Trần Nhân Tông thể hiện qua những sự kiện và văn bản nào trong VPO_03?

### Câu hỏi liên quan kiểm toán OCR-merge
- **`q_007`** (`VPO_01` | OCR: `['Nguyễn Du']`): Biến cố chính trị và cảnh ngộ giáng trích hoặc thời loạn đã định hình tâm thế sáng tác của các văn nhân từ thời Đường–Tống đến Nguyễn Du, Đinh Nhật Thận, Kỳ Đồng như thế nào?
- **`q_033`** (`VPO_03` | OCR: `['Trần Thái Tông']`): Chuyển biến cán cân quyền lực tư tưởng từ Phật giáo Trúc Lâm sang Nho học quan phương từ triều Trần Thái Tông đến triều Trần Minh Tông diễn ra như thế nào?
- **`q_048`** (`VPO_03` | OCR: `['Thiền uyển tập anh']`): Quy trình khảo đính các dị bản từ nhiều bộ sử và thi tuyển như ĐVSKTT, Thiền uyển tập anh, Thượng sĩ ngữ lục giúp khắc phục những hạn chế văn bản nào?
- **`q_066`** (`VPO_01` | OCR: `['Nguyễn Du']`): Ba tác phẩm của các tác gia Việt Nam ở phần cuối Hán Văn Tinh Túy (Chuyện cô Cầm của Nguyễn Du, Thu dạ lữ hoài ngâm của Đinh Nhật Thận, Thu dạ hoài ngâm của Kỳ Đồng) ghi nhận những thông tin tiểu sử và đặc điểm nghệ thuật nào?
- **`q_069`** (`VPO_02` | OCR: `['Thiền uyển tập anh']`): Tác phẩm từ sớm nhất hiện còn của Việt Nam là bài nào, do ai sáng tác trong hoàn cảnh nào, và sách đã khảo biện việc hiệu đính tên điệu của bài này qua các thư tịch ra sao?
