# LM40 · Chọn bằng chứng trước khi viết

**Giữ TagRAG-Hybrid làm phương pháp chính.** Trên 24 câu nhóm B của CV04, câu trả lời hai lượt gần bản tham chiếu hơn theo ROUGE-L và BERTScore, nhưng khớp ít dữ kiện hơn. Cả hai hệ thống dùng cùng ngữ cảnh, trong đó có 23/99 cụm đạt Strict KFR.

| Chỉ số | Hybrid đã lưu | Hai lượt |
|---|---:|---:|
| ROUGE-L F1 | 0,1447 | 0,1566 |
| BERTScore F1, XLM-R-large | 0,8432 | 0,8555 |
| KFR từ khóa | 58/99 | 45/99 |
| Strict KFR | 19/99 | 14/99 |
| Khớp cả ngữ cảnh và câu trả lời | 16/23 | 11/23 |
| Cụm thiếu ít nhất một tên bắt buộc | 75/93 | 78/93 |
| Cụm thiếu ít nhất một năm bắt buộc | 27/31 | 31/31 |
| Độ dài trung bình theo bộ đếm từ | 504,2 | 281,3 |

Điểm BERTScore của Hybrid trong bảng 2 của báo cáo là 0,8431 từ lần chấm gốc. Mục 6.4 dùng 0,8432 khi chấm lại cùng lượt với phương pháp hai lượt trên Kaggle. Các nhãn đánh giá của AI và người chấm ở thí nghiệm trước chỉ áp dụng cho câu trả lời cũ.

## Những dữ kiện nào thay đổi?

Phương pháp hai lượt mất 6 cụm từng khớp và thêm 1 cụm. Trong 23 cụm khớp ngữ cảnh, mô hình mất 5/16 cụm từng giữ được và không khôi phục cụm nào trong 7 cụm từng bỏ sót. Một lượt mất và một lượt thêm còn lại đều nằm ngoài 23 cụm này.

| Câu và số thứ tự cụm | Thay đổi khi đối chiếu [từng cụm](facts.jsonl) với [câu trả lời](answers.jsonl) |
|---|---|
| 61 · 4, 5 | Mất hai cụm về Chu Lệ Vương. Mô hình đề xuất cả E31 và E36 có tên vua, nhưng cả hai nằm sau tám mã đầu tiên. |
| 62 · 1 | Mất một cụm dù E24 đã được đánh dấu và có cả “Khổng-tử” và “Tử-Lộ”. Câu trả lời bỏ cả hai tên. |
| 63 · 4 | Mất một cụm do thiếu tên tác phẩm “Vi quân nan”. Ngữ cảnh cũng chưa khớp đủ cụm này. |
| 65 · 4 | Thêm một cụm về thư mừng Vương Tham Nguyên cháy nhà. Khớp tên và từ khóa chưa xác nhận cách diễn giải của mô hình. |
| 67 · 2 | Mất một cụm so sánh thơ và từ do không đạt ngưỡng từ khóa. |
| 69 · 3 | Mất một cụm về dị bản “Ngọc lang quy” và “Vương lang quy”. Cả E04 và E05 đều không được đề xuất. |

Chênh lệch Strict KFR là **−5,05 điểm phần trăm**, khoảng tin cậy 95% từ −10,78 đến 0 khi lấy mẫu lại 10.000 lần theo câu, seed 42. Chỉ 6 câu có chênh lệch. Kiểm định hoán vị hai phía cho p = 12/64 = 0,1875. Đây là phép so sánh thăm dò sau khi đã xem lỗi, tách khỏi tám kiểm định ở bước 5.7. Chưa đủ bằng chứng để kết luận đánh dấu đoạn làm giảm độ chính xác.

## Kiểm tra lượt chạy

Qwen3-4B thực hiện 48 lượt sinh, dùng 179.083 token đầu vào và 10.007 token đầu ra. Hai lượt dùng chung ngân sách 768 token sinh mỗi câu. Tất cả đều kết thúc bình thường. Với 8/24 câu, mô hình đề xuất hơn tám mã hợp lệ. Chương trình chỉ đánh dấu tám mã hợp lệ khác nhau đầu tiên, vẫn giữ toàn bộ văn bản. Ví dụ ở câu 73, E32 chứa Trần Liễu và năm 1237 nhưng không được đánh dấu.

Lời nhắc mới còn yêu cầu khoảng 300 từ. Để tách ảnh hưởng của việc đánh dấu khỏi độ dài, lần thử tiếp theo nên dùng cùng lời nhắc và ngân sách trả lời trên các câu hỏi mới. Cho mô hình đọc cùng một văn bản hai lần, một lần có đánh dấu và một lần để nguyên.

Xem [tổng hợp và cấu hình](summary.json), [điểm CPU](auto.json), [điểm BERTScore từng câu](bertscore.json), [đoạn được đánh dấu và đáp án](review.md) hoặc [hướng dẫn chạy lại](../../docs/STAGE_5_9_KAGGLE.md).
