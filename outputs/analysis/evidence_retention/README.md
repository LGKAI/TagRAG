# 5.6 · Dữ kiện nào còn xuất hiện trong câu trả lời?

Trên CV04, ngữ cảnh của Hybrid khớp 23/99 cụm theo Strict KFR. Câu trả lời khớp 19/99 cụm, nhưng chỉ **16 cụm** khớp ở cả hai nơi. Vì thế có 7 cụm chỉ khớp trong ngữ cảnh và 3 cụm chỉ khớp trong câu trả lời. Lấy 23 trừ 19 sẽ bỏ qua ba lượt sau.

## So sánh trên 24 câu nhóm B

Mỗi dòng gồm 99 cụm. Bốn cột đếm loại trừ nhau. Tỷ lệ giữ lại bằng số cụm khớp cả hai chia cho số cụm khớp trong ngữ cảnh, làm tròn đến một chữ số thập phân.

| Phương pháp | Cả hai | Chỉ ngữ cảnh | Chỉ câu trả lời | Không bên nào | Giữ lại |
|---|---:|---:|---:|---:|---:|
| Hybrid | 16 | 7 | 3 | 73 | 16/23 (69,6%) |
| NaiveRAG | 8 | 13 | 6 | 72 | 8/21 (38,1%) |
| Full | 6 | 3 | 7 | 83 | 6/9 (66,7%) |
| Bỏ chuỗi | 4 | 2 | 9 | 84 | 4/6 (66,7%) |
| Bỏ hợp nhất | 6 | 1 | 5 | 87 | 6/7 (85,7%) |
| TagRAG v1 | 5 | 2 | 6 | 86 | 5/7 (71,4%) |
| TagRAG v2 | 7 | 2 | 7 | 83 | 7/9 (77,8%) |
| LightRAG | 2 | 1 | 8 | 88 | 2/3 (66,7%) |

Tỷ lệ cao có thể đi cùng độ phủ thấp. Ví dụ, bản bỏ hợp nhất giữ 6/7 cụm, còn Hybrid giữ 16/23. Khi dùng KFR từ khóa gốc, Hybrid giữ 53/73, NaiveRAG 49/71 và Full 25/34. Hai cách chấm chọn các tập dữ kiện khác nhau.

## Nếu chỉ xét những cụm cả hai ngữ cảnh đều khớp

| Cặp so sánh | Cụm chung | Câu trả lời bên trái khớp | Câu trả lời bên phải khớp | Cả hai trả lời cùng khớp |
|---|---:|---:|---:|---:|
| Hybrid và NaiveRAG | 21 | 15 | 8 | 8 |
| Hybrid và Full | 9 | 9 | 6 | 6 |
| NaiveRAG và Full | 8 | 6 | 6 | 5 |

Toàn bộ bảy lượt chênh lệch giữa Hybrid và NaiveRAG tập trung ở ba câu. Câu 61 đóng góp bốn lượt, câu 62 hai lượt và câu 72 một lượt. Khi kiểm định ở bước 5.7 nên lấy mẫu theo câu hỏi để giữ các cụm cùng câu đi chung. Các phương pháp dùng ngữ cảnh và lời nhắc khác nhau, nên chưa thể quy chênh lệch cho riêng phần tóm tắt.

## Hai phần ngữ cảnh của Hybrid

Với 23 cụm khớp trong ngữ cảnh đầy đủ, chúng tôi chấm riêng phần tóm tắt và phần trích nguồn để xem mỗi phần khớp được bao nhiêu cụm.

| Phần đạt Strict KFR khi chấm riêng | Cụm | Câu trả lời cũng khớp |
|---|---:|---:|
| Chỉ đoạn trích | 15 | 9 |
| Chỉ tóm tắt | 1 | 1 |
| Cả hai phần độc lập | 6 | 6 |
| Chỉ khi ghép hai phần | 1 | 0 |

Cụm 2 của câu 73 chỉ đạt ngưỡng khi ghép. Đoạn trích có “Trần Liễu” và “1237”, nhưng câu trả lời thiếu cả hai. Ở cụm 4 của câu 80, tên yêu cầu vẫn có mặt, còn mức khớp từ sau làm sạch không đạt ngưỡng. Vì thế cần đọc lại từng trường hợp trước khi gán lỗi lịch sử.

Trong nhóm câu hỏi liên sách, Hybrid khớp một cụm trong ngữ cảnh và một cụm trong câu trả lời trên tổng số 24 cụm. Hai lượt này thuộc **hai cụm khác nhau**. Ở hai tập mở rộng, Hybrid giữ 9/12 cụm khớp trong ngữ cảnh VPO_04 và 12/12 ở EXT_01. Mỗi tập chỉ có bốn câu đa dữ kiện.

## Cách tái lập và giới hạn

Chạy `python -B src/stage5_evidence_retention.py` từ thư mục gốc. Mã dùng CPU, đọc các câu trả lời và ngữ cảnh đã lưu, kiểm tra điểm câu trả lời với [kết quả Strict KFR](../kfr_strict/README.md) và đối chiếu số lượt khớp từ khóa trong ngữ cảnh với [kết quả cũ](../tagrag_hybrid_context_check.json).

- [summary.json](summary.json) chứa hai cách chấm, số liệu theo từng nhóm sách, từng phần của Hybrid và giao giữa các cặp phương pháp. Tỷ lệ có mẫu số bằng 0 được ghi là `null`.
- [facts.jsonl](facts.jsonl) chứa 876 lượt, gồm 8 × 99 trên CV04 và 3 × (16 + 12) trên hai tập mở rộng. Ghép theo `scope`, `method`, `qid`, `fact` với [điểm từng câu trả lời](../kfr_strict/facts.jsonl). Chỉ số `fact` bắt đầu từ 1. Trường `failed_checks` liệt kê điều kiện câu trả lời chưa đạt khi ngữ cảnh đã đạt.
- Zero-shot không truy xuất nên được loại khỏi phép đo. LightRAG lưu ngữ cảnh từ một lần truy vấn riêng, có thể khác ngữ cảnh lúc sinh. Các phiên bản v1 và v2 có ít sách hơn v3.
- Khớp ở cả hai nơi chưa chứng minh mô hình đã dùng đúng nguồn. Chỉ khớp ở câu trả lời cũng chưa đủ để kết luận mô hình bịa thông tin. Quy tắc có thể bỏ sót cách diễn đạt khác hoặc nhận nhầm khi các từ liên quan nằm rải rác.
