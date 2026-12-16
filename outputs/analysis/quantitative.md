# Step 5.1 — Kết quả định lượng trên ngữ liệu Hán–Việt

## Độ phủ dữ kiện và chi phí

24 câu B có 99 ý tham chiếu. Chi phí truy vấn tính trên cả 84 câu. Full là TagRAG v3.

![Độ phủ và chi phí](coverage_cost.png)

| Phương pháp | ROUGE-L F1 | BERTScore F1 | Cosine | KFR từ khóa /99 | KFR ngữ nghĩa /99 |
|---|---:|---:|---:|---:|---:|
| Full | 0.1189 | 0.8354 | 0.7043 | 35 | 7 |
| NaiveRAG | 0.1318 | 0.8435 | 0.7243 | 52 | 10 |
| LightRAG | 0.1230 | 0.8357 | 0.7187 | 36 | 8 |
| Zero-shot | 0.1136 | 0.8323 | 0.6972 | 39 | 4 |
| w/o Chain | 0.1221 | 0.8372 | 0.7076 | 40 | 12 |
| w/o Fusion | 0.1224 | 0.8356 | 0.7054 | 37 | 6 |
| v1 | 0.1184 | 0.8341 | 0.6954 | 34 | 7 |
| v2 | 0.1230 | 0.8371 | 0.7075 | 40 | 10 |

NaiveRAG và Full cùng khớp 31 ý. NaiveRAG khớp riêng 21 ý, Full khớp riêng 4 ý. Cả hai cùng bỏ qua 43 ý theo phép đo từ khóa.

Áp dụng cùng quy tắc từ khóa cho ngữ cảnh và câu trả lời của từng phương pháp.

| Phương pháp | Khớp cả hai | Chỉ ngữ cảnh | Chỉ câu trả lời | Không khớp |
|---|---:|---:|---:|---:|
| NaiveRAG | 43 | 21 | 9 | 26 |
| Full | 21 | 12 | 14 | 52 |

Trong 21 ý chỉ NaiveRAG khớp ở câu trả lời, 18 ý cũng khớp trong ngữ cảnh của nó. Chênh lệch đã xuất hiện ở dữ liệu đưa vào mô hình. Cần so sánh đoạn gốc với bản tóm tắt để xác định nguyên nhân.

Ngưỡng khớp là 45% từ khóa và tối thiểu một nửa số liệu nếu có. Ngữ cảnh dài có thể khớp nhờ các từ nằm rải rác. Cần đọc nguồn để xác nhận nội dung, nhất là tên riêng và phủ định.

## Điểm Overall sau đảo vị trí

![Điểm theo giám khảo](judge_scores.png)

Mỗi ô giám khảo ghi số thắng/hòa/thua của phương pháp đầu và điểm %. Thắng đòi hỏi được chọn ở cả hai thứ tự. Hòa được 0,5 điểm. Mỗi cặp có 84 câu và 168 phiếu.

| Cặp | Qwen | Aya | Gộp | Thắng cả hai lượt | A (60) | B (24) | CROSS (24) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full vs Zero-shot | 42/25/17 · 64.88% | 19/61/4 · 58.93% | 61/86/21 · 61.90% | 36.31% | 62.50% | 60.42% | 64.58% |
| Full vs NaiveRAG | 40/21/23 · 60.12% | 9/72/3 · 53.57% | 49/93/26 · 56.85% | 29.17% | 56.67% | 57.29% | 54.17% |
| Full vs w/o Chain | 29/25/30 · 49.40% | 10/71/3 · 54.17% | 39/96/33 · 51.79% | 23.21% | 50.42% | 55.21% | 53.12% |
| Full vs w/o Fusion | 40/28/16 · 64.29% | 12/69/3 · 55.36% | 52/97/19 · 59.82% | 30.95% | 57.92% | 64.58% | 56.25% |
| v2 vs v1 | 36/35/13 · 63.69% | 3/77/4 · 49.40% | 39/112/17 · 56.55% | 23.21% | 56.67% | 56.25% | 58.33% |
| Full vs v2 | 32/28/24 · 54.76% | 6/69/9 · 48.21% | 38/97/33 · 51.49% | 22.62% | 47.92% | 60.42% | 54.17% |
| Full vs LightRAG | 62/15/7 · 82.74% | 14/69/1 · 57.74% | 76/84/8 · 70.24% | 45.24% | 67.92% | 76.04% | 76.04% |

CROSS gồm câu liên sách thuộc cả A và B. Các cột nhóm đều là điểm gộp.

Trước w/o Fusion, cả Qwen (64.29%) và Aya (55.36%) đều cho Full trên 50%. Trước w/o Chain, Qwen (49.4%) và Aya (54.17%) nằm hai phía mốc 50%. Tác dụng của Chain còn chưa rõ. Độ dài ngữ cảnh cũng thay đổi giữa các cấu hình nên khó quy chênh lệch cho riêng cấu trúc đồ thị.

## Độ nhạy với giám khảo

| Judge | Chọn vị trí 2 /1176 | Thiếu giải thích /1176 | Hòa /588 |
|---|---:|---:|---:|
| qwen14b | 473 (40.22%) | 0 | 177 |
| aya8b | 1070 (90.99%) | 1173 | 488 |

Đồng thuận Overall đạt 37.93% trên 588 cặp câu hỏi và phương pháp (Cohen’s κ = 0.0881). Aya thường chọn vị trí thứ hai nên khi đảo thứ tự, nhiều phiếu cho mỗi bên nửa điểm. Vì hai lượt có thể chọn hai hệ thống khác nhau, hòa chưa chứng minh hai câu trả lời có chất lượng tương đương.

Trong 365 bất đồng, 10 trường hợp hai judge chọn hai phương pháp đối lập, 355 trường hợp chỉ một judge hòa.

## Cập nhật tăng dần

Phân nhóm theo phiên bản đầu tiên chứa đủ tài liệu được gắn trong source_doc_ids. Mỗi ô so sánh là điểm Overall của phiên bản mới hơn.

| Đủ nguồn từ | Câu | v2 vs v1 | v3 vs v2 |
|---|---:|---:|---:|
| v1 | 18 | 59.72% | 50.00% |
| v2 | 21 | 54.76% | 51.19% |
| v3 | 45 | 56.11% | 52.22% |

VPO_01 là tập chung có thể so cả ba phiên bản. Với câu cần v3, cả v1 và v2 đều thiếu nguồn. Tập tài liệu gắn nhãn chỉ mô tả nguồn tham chiếu, chưa chứng minh hệ thống đã lấy được chúng.

## Hiệu năng

| Phương pháp | Index (s) | Gọi LLM khi index | Token ngữ cảnh ước tính | TB (s/câu) | P95 (s) | Cả lô (s) |
|---|---:|---:|---:|---:|---:|---:|
| Full | 12089.8 | 7426 | 3004 | 64.54 | 74.47 | 936.2 |
| NaiveRAG | 109.6 | 0 | 1900 | 56.15 | 66.98 | 814.1 |
| LightRAG | 33125.1 | 1367 | 2237 | 39.11 | 46.49 | 3285.0 |
| Zero-shot | 0.0 | 0 | 0 | 38.58 | 38.97 | 540.9 |
| w/o Chain | 12089.8 | 7426 | 987 | 44.22 | 46.75 | 636.9 |
| w/o Fusion | 12089.8 | 7426 | 1849 | 54.16 | 64.35 | 776.7 |
| v1 | 1178.5 | 819 | 2923 | 64.57 | 77.32 | 933.9 |
| v2 | 5090.0 | 3269 | 3005 | 64.94 | 76.26 | 938.6 |

LightRAG cần 2.74 lần thời gian xây chỉ mục của Full. Ở bước truy vấn, độ trễ trung bình của Full cao hơn LightRAG 25.43 giây/câu.

Thời gian index của v3 cộng dồn ba vòng. Hai biến thể dùng lại index của Full. Thời gian cả lô phụ thuộc số truy vấn chạy song song. TB và P95 đo độ trễ từng câu.

## Các phiếu cần đọc ở Step 5.2

- q_061 và q_082 · kiểm tra vì sao NaiveRAG khớp thêm ba ý ở mỗi câu.
- q_075 · cả hai giám khảo ưu tiên NaiveRAG nhưng Full khớp nhiều hơn một ý theo từ khóa.
- q_078 · kiểm tra bằng chứng Full bổ sung được khi mở rộng chuỗi nhãn.
- q_007 · đối chiếu tên Nguyễn Du với văn bản gốc và nhật ký gộp nhãn.

Các cặp có lựa chọn đối lập trực tiếp được liệt kê dưới đây. Ưu tiên q_080 vì hai cặp cùng bất đồng.

- q_048 · tagrag_full_vs_zeroshot · Qwen chọn zeroshot, Aya chọn tagrag_full.
- q_049 · tagrag_full_vs_zeroshot · Qwen chọn zeroshot, Aya chọn tagrag_full.
- q_070 · tagrag_full_vs_zeroshot · Qwen chọn tagrag_full, Aya chọn zeroshot.
- q_077 · tagrag_full_vs_zeroshot · Qwen chọn zeroshot, Aya chọn tagrag_full.
- q_080 · tagrag_full_vs_zeroshot · Qwen chọn tagrag_full, Aya chọn zeroshot.
- q_080 · tagrag_full_vs_naiverag · Qwen chọn tagrag_full, Aya chọn naiverag.
- q_034 · tagrag_full_vs_wo_chain · Qwen chọn tagrag_wo_chain, Aya chọn tagrag_full.
- q_047 · tagrag_full_vs_wo_chain · Qwen chọn tagrag_wo_chain, Aya chọn tagrag_full.
- q_072 · tagrag_full_vs_wo_chain · Qwen chọn tagrag_wo_chain, Aya chọn tagrag_full.
- q_018 · tagrag_full_vs_v2 · Qwen chọn tagrag_full, Aya chọn tagrag_v2.
