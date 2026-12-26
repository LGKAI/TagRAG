# Step 5.1 — Kết quả định lượng trên ngữ liệu Hán–Việt

## Độ phủ dữ kiện và chi phí

24 câu B có 99 ý tham chiếu. Chi phí truy vấn tính trên cả 84 câu. Full là TagRAG v3.

![Độ phủ và chi phí](coverage_cost.png)

| Phương pháp | ROUGE-L F1 | BERTScore F1 | Cosine | KFR từ khóa /99 | KFR ngữ nghĩa /99 |
|---|---:|---:|---:|---:|---:|
| Full | 0.1220 | 0.8389 | 0.7060 | 42 | 11 |
| NaiveRAG | 0.1321 | 0.8404 | 0.7180 | 54 | 8 |
| LightRAG | 0.1219 | 0.8360 | 0.7093 | 39 | 7 |
| Zero-shot | 0.1136 | 0.8323 | 0.6972 | 39 | 4 |
| w/o Chain | 0.1221 | 0.8380 | 0.7165 | 49 | 9 |
| w/o Fusion | 0.1214 | 0.8365 | 0.7029 | 45 | 13 |
| v1 | 0.1127 | 0.8338 | 0.6897 | 38 | 6 |
| v2 | 0.1196 | 0.8381 | 0.7066 | 44 | 8 |

NaiveRAG và Full cùng khớp 36 ý. NaiveRAG khớp riêng 18 ý, Full khớp riêng 6 ý. Cả hai cùng bỏ qua 39 ý theo phép đo từ khóa.

Áp dụng cùng quy tắc từ khóa cho ngữ cảnh và câu trả lời của từng phương pháp.

| Phương pháp | Khớp cả hai | Chỉ ngữ cảnh | Chỉ câu trả lời | Không khớp |
|---|---:|---:|---:|---:|
| NaiveRAG | 49 | 22 | 5 | 23 |
| Full | 25 | 9 | 17 | 48 |

Trong 18 ý chỉ NaiveRAG khớp ở câu trả lời, 17 ý cũng khớp trong ngữ cảnh của nó. Chênh lệch đã xuất hiện ở dữ liệu đưa vào mô hình. Cần so sánh đoạn gốc với bản tóm tắt để xác định nguyên nhân.

Ngưỡng khớp là 45% từ khóa và tối thiểu một nửa số liệu nếu có. Ngữ cảnh dài có thể khớp nhờ các từ nằm rải rác. Cần đọc nguồn để xác nhận nội dung, nhất là tên riêng và phủ định.

## Điểm Overall sau đảo vị trí

![Điểm theo giám khảo](judge_scores.png)

Mỗi ô giám khảo ghi số thắng/hòa/thua của phương pháp đầu và điểm %. Thắng đòi hỏi được chọn ở cả hai thứ tự. Hòa được 0,5 điểm. Mỗi cặp có 84 câu và 168 phiếu.

| Cặp | Qwen | Aya | Gộp | Thắng cả hai lượt | A (60) | B (24) | CROSS (24) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full vs Zero-shot | 40/27/17 · 63.69% | 16/63/5 · 56.55% | 56/90/22 · 60.12% | 33.33% | 60.42% | 59.38% | 52.08% |
| Full vs NaiveRAG | 47/22/15 · 69.05% | 12/68/4 · 54.76% | 59/90/19 · 61.90% | 35.12% | 62.50% | 60.42% | 56.25% |
| Full vs w/o Chain | 31/30/23 · 54.76% | 4/75/5 · 49.40% | 35/105/28 · 52.08% | 20.83% | 51.67% | 53.12% | 47.92% |
| Full vs w/o Fusion | 39/33/12 · 66.07% | 15/67/2 · 57.74% | 54/100/14 · 61.90% | 32.14% | 55.83% | 77.08% | 60.42% |
| v2 vs v1 | 30/39/15 · 58.93% | 6/72/6 · 50.00% | 36/111/21 · 54.46% | 21.43% | 51.67% | 61.46% | 54.17% |
| Full vs v2 | 21/34/29 · 45.24% | 7/69/8 · 49.40% | 28/103/37 · 47.32% | 16.67% | 47.50% | 46.88% | 42.71% |
| Full vs LightRAG | 51/18/15 · 71.43% | 9/69/6 · 51.79% | 60/87/21 · 61.61% | 35.71% | 59.58% | 66.67% | 55.21% |

CROSS gồm câu liên sách thuộc cả A và B. Các cột nhóm đều là điểm gộp.

Trước w/o Fusion, cả Qwen (66.07%) và Aya (57.74%) đều cho Full trên 50%. Trước w/o Chain, Qwen (54.76%) và Aya (49.4%) nằm hai phía mốc 50%. Tác dụng của Chain còn chưa rõ. Độ dài ngữ cảnh cũng thay đổi giữa các cấu hình nên khó quy chênh lệch cho riêng cấu trúc đồ thị.

## Độ nhạy với giám khảo

| Judge | Chọn vị trí 2 /1176 | Thiếu giải thích /1176 | Hòa /588 |
|---|---:|---:|---:|
| qwen14b | 465 (39.54%) | 1 | 203 |
| aya8b | 1063 (90.39%) | 1172 | 483 |

Đồng thuận Overall đạt 42.18% trên 588 cặp câu hỏi và phương pháp (Cohen’s κ = 0.1126). Aya thường chọn vị trí thứ hai nên khi đảo thứ tự, nhiều phiếu cho mỗi bên nửa điểm. Vì hai lượt có thể chọn hai hệ thống khác nhau, hòa chưa chứng minh hai câu trả lời có chất lượng tương đương.

Trong 340 bất đồng, 8 trường hợp hai judge chọn hai phương pháp đối lập, 332 trường hợp chỉ một judge hòa.

## Cập nhật tăng dần

Phân nhóm theo phiên bản đầu tiên chứa đủ tài liệu được gắn trong source_doc_ids. Mỗi ô so sánh là điểm Overall của phiên bản mới hơn.

| Đủ nguồn từ | Câu | v2 vs v1 | v3 vs v2 |
|---|---:|---:|---:|
| v1 | 18 | 50.00% | 45.83% |
| v2 | 21 | 50.00% | 52.38% |
| v3 | 45 | 58.33% | 45.56% |

VPO_01 là tập chung có thể so cả ba phiên bản. Với câu cần v3, cả v1 và v2 đều thiếu nguồn. Tập tài liệu gắn nhãn chỉ mô tả nguồn tham chiếu, chưa chứng minh hệ thống đã lấy được chúng.

## Hiệu năng

| Phương pháp | Index (s) | Gọi LLM khi index | Token ngữ cảnh ước tính | TB (s/câu) | P95 (s) | Cả lô (s) |
|---|---:|---:|---:|---:|---:|---:|
| Full | 15543.2 | 9710 | 2939 | 64.52 | 79.76 | 934.7 |
| NaiveRAG | 147.6 | 0 | 2573 | 67.56 | 88.18 | 973.2 |
| LightRAG | 40853.2 | 1840 | 2234 | 40.45 | 47.96 | 3398.1 |
| Zero-shot | 0.0 | 0 | 0 | 38.58 | 38.97 | 540.9 |
| w/o Chain | 15543.2 | 9710 | 999 | 44.59 | 46.81 | 642.2 |
| w/o Fusion | 15543.2 | 9710 | 1706 | 52.88 | 62.14 | 756.3 |
| v1 | 1417.1 | 968 | 3036 | 65.64 | 75.27 | 947.7 |
| v2 | 6018.2 | 3855 | 2960 | 64.14 | 75.76 | 922.2 |

LightRAG cần 2.63 lần thời gian xây chỉ mục của Full. Ở bước truy vấn, độ trễ trung bình của Full cao hơn LightRAG 24.07 giây/câu.

Thời gian index của v3 cộng dồn ba vòng. Hai biến thể dùng lại index của Full. Thời gian cả lô phụ thuộc số truy vấn chạy song song. TB và P95 đo độ trễ từng câu.

## Đối chiếu một số câu hỏi

- q_061 và q_082 · NaiveRAG khớp nhiều hơn Full hai ý ở câu 61 và ít hơn ba ý ở câu 82.
- q_075 · cả hai giám khảo ưu tiên NaiveRAG nhưng Full khớp nhiều hơn một ý theo từ khóa.
- q_078 · kiểm tra bằng chứng Full bổ sung được khi mở rộng chuỗi nhãn.
- q_007 · đối chiếu tên Nguyễn Du với văn bản gốc và nhật ký gộp nhãn.

Các phiếu dưới đây ghi nhận hai giám khảo chọn hai phương pháp khác nhau ở cả hai thứ tự trình bày.

- q_058 · tagrag_full_vs_zeroshot · Qwen chọn tagrag_full, Aya chọn zeroshot.
- q_077 · tagrag_full_vs_naiverag · Qwen chọn naiverag, Aya chọn tagrag_full.
- q_058 · tagrag_full_vs_wo_chain · Qwen chọn tagrag_full, Aya chọn tagrag_wo_chain.
- q_070 · tagrag_full_vs_wo_chain · Qwen chọn tagrag_full, Aya chọn tagrag_wo_chain.
- q_023 · tagrag_v2_vs_v1 · Qwen chọn tagrag_v2, Aya chọn tagrag_v1.
- q_044 · tagrag_full_vs_v2 · Qwen chọn tagrag_full, Aya chọn tagrag_v2.
- q_011 · tagrag_full_vs_lightrag · Qwen chọn tagrag_full, Aya chọn lightrag.
- q_076 · tagrag_full_vs_lightrag · Qwen chọn tagrag_full, Aya chọn lightrag.
