# 5.8 · Phân tích lỗi từ nguồn đến câu trả lời

**Điểm cần cải thiện ở Hybrid là giữ đúng quan hệ giữa nhân vật, thời gian và sự kiện.** Trong 16 lượt Hybrid đạt Strict KFR ở cả ngữ cảnh và câu trả lời, AI đánh giá 7 lượt đủ, 7 lượt thiếu và 2 lượt sai. Câu 62 và 69 cho thấy tên có thể khớp trong khi phần giải thích mâu thuẫn với bằng chứng.

Script kiểm tra 876 lượt từ bước 5.6. Phân tích dưới đây tập trung vào 297 lượt trên CV04 có nhãn AI (99 cụm × 3 phương pháp). Trong đó 75 lượt thuộc 6 câu có thêm nhãn của một người. Đơn vị đếm là một cụm tham chiếu của một phương pháp, nên cùng một cụm có thể xuất hiện ba lần. Nhãn AI và nhãn người được tổng hợp riêng.

## 1. Phân tích theo giai đoạn

| Strict KFR | NaiveRAG | Full | Hybrid | Tổng | AI đủ | AI thiếu | AI sai |
|---|---:|---:|---:|---:|---:|---:|---:|
| Không khớp ở cả hai nơi | 72 | 83 | 73 | 228 | 2 | 173 | 53 |
| Chỉ ngữ cảnh khớp | 13 | 3 | 7 | 23 | 0 | 20 | 3 |
| Chỉ câu trả lời khớp | 6 | 7 | 3 | 16 | 0 | 9 | 7 |
| Cả hai đều khớp | 8 | 6 | 16 | 30 | 9 | 14 | 7 |

- **Truy xuất.** Ở câu 82, cụm 3, tài liệu `VPO_03_doc_066` có tên Mạc Đĩnh Chi và năm 1308. Cả ba ngữ cảnh và cả ba câu trả lời đều thiếu hai dấu hiệu này. Chỉ sửa cách viết câu trả lời khó giải quyết được trường hợp này.
- **Sinh câu trả lời.** Ở câu 73, cụm 2, đoạn trích Hybrid có Trần Liễu và năm 1237 từ `VPO_03_doc_001`. Câu trả lời bỏ cả hai. Trong 7 lượt chỉ ngữ cảnh Hybrid khớp, 6 lượt thiếu ít nhất một tên đã xuất hiện. Lượt còn lại ở câu 80, cụm 4, không đạt ngưỡng từ khóa sau làm sạch. AI chấm thiếu cả 7. Người chấm có đánh giá hai lượt ở câu 63, trong đó cụm 1 được đánh giá sai.
- **Mâu thuẫn trong cùng câu trả lời.** Ở câu 62, cụm 5, Hybrid trích đúng ý người kể suýt chết rồi viết “cả ba đời đều bị rắn cắn chết”. Đối chiếu với `VPO_01_doc_015`, người kể vẫn sống. Strict KFR cho điểm vì các dấu hiệu từ vựng vẫn có mặt.
- **Quan hệ giữa hai nhan đề.** Ở câu 69, cụm 3, `VPO_02_doc_013` ghi hai tên Ngọc lang quy và Vương lang quy trong hai bản chép. Ngữ cảnh Hybrid đã gọi tên đầu là tiền thân của tên sau. Câu trả lời tiếp tục diễn giải thành hai tác phẩm. Lỗi này xuất hiện trước khi sinh dù cả hai bước đều khớp Strict KFR.

Một cụm có thể bao gồm nhiều mệnh đề. Không đạt Strict KFR có thể do thiếu một chi tiết hoặc do cách diễn đạt khác. Chỉ khớp ở câu trả lời cũng chưa chứng minh mô hình bịa thông tin. Cần đọc nguồn khi xác định nguyên nhân.

## 2. Tên riêng, thời gian và dấu hiệu nhiễu văn bản

| Dấu hiệu ở từng lượt | NaiveRAG | Full | Hybrid |
|---|---:|---:|---:|
| Thiếu ít nhất một tên được đánh dấu (93 cụm có tên) | 81 | 81 | 75 |
| Có tên trong ngữ cảnh nhưng thiếu tên đó ở câu trả lời | 26 | 15 | 23 |
| Thiếu ít nhất một năm (31 cụm có năm) | 27 | 30 | 27 |
| Có năm trong ngữ cảnh nhưng thiếu năm đó ở câu trả lời | 9 | 1 | 9 |
| Có năm nhưng không ghép được với chủ thể theo quy tắc | 3 | 2 | 5 |
| Khoảng năm ngay sau tên khác tham chiếu | 0 | 1 | 2 |
| Biến thể dấu trùng với ngữ cảnh và ít nhất một tài liệu nguồn | 2 | 1 | 2 |

Các hàng có thể trùng nhau. Tên bao gồm nhân vật, tác phẩm, địa danh và các tên khác được đánh dấu. Thiếu tên ở đây có nghĩa là thiếu đúng dạng chữ được chấp nhận. Tên viết tắt hoặc đại từ vẫn có thể đúng về nghĩa.

**Ba cặp năm sai đã đối chiếu với văn bản CV04.** Mã chỉ so sánh khi cả tham chiếu và câu trả lời đều ghi cặp năm trong ngoặc ngay sau tên nhân vật. Quy tắc này chỉ phát hiện một phần các mâu thuẫn về thời gian.

| Câu, cụm | Phương pháp | Nhân vật | Câu trả lời | Tham chiếu | Tài liệu |
|---|---|---|---|---|---|
| 71, 1 | Hybrid | Phan Huy Ích | 1733–1806 | 1751–1822 | VPO_02_doc_022 |
| 71, 3 | Hybrid | Nguyễn Thuật | 1742–1818 | 1842–1911 | VPO_02_doc_031 |
| 77, 1 | Full | Trần Minh Tông | 1282–1308 | 1300–1357 | VPO_03_doc_060 |

**Dấu vết trong dữ liệu đã xử lý.** Trong 9 lượt có biến thể tên nhiều từ trùng nhau khi bỏ dấu, 5 lượt có cùng biến thể trong nguồn và ngữ cảnh. Chúng thuộc ba cụm gồm “Liễu chỉ” ở `VPO_02_doc_008`, “Mỏng-cố” ở `VPO_03_doc_001` và “Niêm tung kệ” ở `VPO_03_doc_011`. Đây là các trường hợp cần rà soát giữa bản chép và đáp án. Chưa thể xác định lỗi OCR nếu chỉ dùng văn bản đã xử lý. Cùng một chuỗi xuất hiện trong tài liệu gắn với câu hỏi cũng chưa xác định được đường truyền lỗi.

## 3. Khi nào thước đo lệch với đánh giá đọc hiểu?

Chỉ nhãn Đủ được tính là dương tính. Ô nhận nhầm gồm cả trường hợp Thiếu lẫn Sai.

| Đánh giá đối chiếu | KFR | Nhận đúng | Nhận nhầm | Bỏ sót | Loại đúng |
|---|---|---:|---:|---:|---:|
| AI, 297 lượt | Từ khóa | 11 | 143 | 0 | 143 |
| AI, 297 lượt | Nghiêm ngặt | 9 | 37 | 2 | 249 |
| Người, 75 lượt | Từ khóa | 4 | 33 | 0 | 38 |
| Người, 75 lượt | Nghiêm ngặt | 2 | 9 | 2 | 62 |

Hai lượt bỏ sót của cả hai phép đối chiếu cùng là cụm 2 của câu 68, do NaiveRAG và Hybrid trả lời “Liễu chỉ” như dữ liệu nguồn trong khi đáp án dùng “Liễu chi”. Hai lượt này chỉ đại diện cho một cụm. Không nên bỏ dấu toàn cục hoặc điều chỉnh quy tắc theo chính 6 câu đã chấm.

## 4. Hướng thử nghiệm tiếp theo

Giữ nguyên ngữ cảnh Hybrid và ngân sách sinh. Yêu cầu mô hình trích bằng chứng cho từng quan hệ nhân vật, mốc năm và sự kiện trước khi diễn giải. Nếu nguồn thiếu thông tin, cho phép mô hình nêu rõ phần thiếu. Đánh giá trên cả 24 câu, báo riêng các ví dụ đã dùng để thiết kế cách sửa. Không đưa đáp án, nhãn chấm hoặc danh sách tên bắt buộc vào lời nhắc. Theo dõi cả mâu thuẫn và độ đầy đủ để tránh tăng điểm nhờ sao chép từ khóa.

## Tái lập

Chạy `python -B src/stage5_error_analysis.py` từ gốc repo với [dữ liệu bước 5.6](../evidence_retention/README.md). Mã tính lại KFR trên CPU và kiểm tra từng lượt với kết quả cũ. Nhãn người được phục dựng từ [bảng đồng thuận và các lượt bất đồng](../../../local/agreement.json) kết hợp với [phiếu AI](../../../local/ai_check/ai_review.json), rồi kiểm tra lại với [Check6](../kfr_strict/check6.json). Không gọi mô hình hay chấm thêm.

- [summary.json](summary.json) có số liệu theo tập và phương pháp. `cv04_focus` gộp ba phương pháp có đánh giá AI. Các nhóm có số đếm bằng 0 có thể vắng mặt.
- [facts.jsonl](facts.jsonl) có 876 lượt. Lọc theo `scope`, `method`, `qid` và `fact` từ 1. `gaps` liệt kê tên hoặc năm thiếu trong câu trả lời, tách các mục đã có trong ngữ cảnh khỏi các mục vắng cả hai nơi. `variants` lưu dấu vết biến thể. `date_conflicts` lưu cặp năm. `ai` và `human` bằng null khi chưa chấm. Trường `*_check` dùng Strict KFR và `*_legacy` dùng KFR từ khóa.
- Truy vết nguồn dùng [văn bản CV04](../../../data/processed/corpus_docs.jsonl) với các tài liệu gắn cho từng câu. Hai tập mở rộng chỉ có phân tích quy tắc tự động.
