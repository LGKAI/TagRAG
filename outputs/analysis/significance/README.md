# 5.7 · Kiểm định theo câu hỏi trên CV04

**Kết luận.** Trong 24 câu nhóm B, Hybrid có nhiều lượt khớp Strict KFR hơn Full ở phần ngữ cảnh (23 so với 9 trên 99 cụm). Đây là bằng chứng mạnh nhất trong tám phép so sánh. Giá trị p hai phía là 0,0078 trước hiệu chỉnh và 0,0625 sau hiệu chỉnh Holm. Không phép so sánh nào đạt ngưỡng 0,05 sau hiệu chỉnh. Dữ liệu chưa đủ để khẳng định ưu thế ổn định của Hybrid hoặc kết luận các hệ thống tương đương.

## Bảng kết quả

Mỗi dòng lấy Hybrid trừ phương pháp đối chiếu. Chênh lệch và khoảng tin cậy (KTC) tính bằng điểm phần trăm. KTC 95% là khoảng bootstrap riêng cho từng dòng. Cột cuối áp dụng hiệu chỉnh Holm cho cả tám kiểm định hoán vị.

| Phương pháp | Chỉ số | Hybrid | Đối chiếu | Chênh lệch | KTC 95% | p gốc | p Holm |
|---|---|---:|---:|---:|---:|---:|---:|
| Full | Ngữ cảnh | 23/99 | 9/99 | +14,1 | 6,1 đến 23,7 | 0,0078 | 0,0625 |
| Full | Câu trả lời | 19/99 | 13/99 | +6,1 | −4,1 đến 17,0 | 0,4023 | 1,0000 |
| Full | Giữ lại | 16/23 | 6/9 | +2,9 | −50,0 đến 35,6 | 0,9219 | 1,0000 |
| Full | Giữ lại trên tập chung | 9/9 | 6/9 | +33,3 | 0,0 đến 60,0 | 0,2500 | 1,0000 |
| NaiveRAG | Ngữ cảnh | 23/99 | 21/99 | +2,0 | 0,0 đến 5,1 | 0,5000 | 1,0000 |
| NaiveRAG | Câu trả lời | 19/99 | 14/99 | +5,1 | −4,1 đến 15,8 | 0,5000 | 1,0000 |
| NaiveRAG | Giữ lại | 16/23 | 8/21 | +31,5 | 0,0 đến 56,8 | 0,1875 | 1,0000 |
| NaiveRAG | Giữ lại trên tập chung | 15/21 | 8/21 | +33,3 | 0,0 đến 59,3 | 0,2500 | 1,0000 |

**Giữ lại** tính trên những cụm mà ngữ cảnh của chính phương pháp đó khớp. **Giữ lại trên tập chung** chỉ xét cụm mà cả hai ngữ cảnh cùng khớp. Cả hai chỉ số đo mức trùng khớp theo quy tắc tên và thời gian. Chúng chưa xác minh mô hình đã dùng đúng nguồn.

## Mức ảnh hưởng của câu 61 và 62

Trên 21 cụm chung giữa Hybrid và NaiveRAG, cả bảy lượt chênh lệch đều đến từ ba câu hỏi. Câu 61 đóng góp bốn lượt, câu 62 hai lượt và câu 72 một lượt. Đổi nhãn theo ba câu này cho tám tổ hợp, trong đó hai tổ hợp có độ chênh tuyệt đối lớn bằng quan sát. Vì vậy p hai phía bằng 2/8 = 0,25.

Khi tạm bỏ câu 61 và 62, kết quả trên 22 câu còn lại như sau.

| Chỉ số | Hybrid | Full | NaiveRAG |
|---|---:|---:|---:|
| Ngữ cảnh | 14/89 | 4/89 | 12/89 |
| Câu trả lời | 10/89 | 10/89 | 11/89 |

Chênh lệch ở khâu truy xuất so với Full vẫn còn. Chênh lệch ở câu trả lời biến mất. Đây là phân tích độ nhạy sau khi quan sát dữ liệu. Bảng chính vẫn giữ đủ 24 câu.

## Phương pháp và cách tái lập

- Đầu vào là [kết quả bước 5.6](../evidence_retention/README.md). Phân tích chỉ xét CV04. VPO_04 và EXT_01 có bốn câu nhóm B mỗi tập, được báo cáo mô tả riêng ở bước 5.6.
- Mỗi lần bootstrap chọn lại 24 câu có hoàn lại, dùng cùng chỉ số cho cả hai hệ thống và giữ mọi cụm của một câu cùng nhau. Tính tỷ lệ từ tổng tử và tổng mẫu của mỗi lượt. Dùng 10.000 lượt, NumPy với seed 42, phân vị 2,5% và 97,5%. Hai tỷ lệ giữ lại so với Full có 11 lượt mẫu số bằng 0 mỗi chỉ số, nên KTC dùng 9.989 lượt hợp lệ.
- Dưới giả thuyết có thể hoán đổi hai phương pháp trong từng câu, kiểm định hai phía đếm tất cả cách đổi nhãn có độ chênh tuyệt đối ít nhất bằng quan sát. Tử và mẫu đổi cùng nhau. Các câu có cùng tử và mẫu ở hai bên được bỏ qua khi đếm vì chúng nhân đều số lần xuất hiện. KTC riêng có thể loại 0 trong khi p đã hiệu chỉnh vẫn trên 0,05.
- Đây là phân tích thăm dò trên một bộ câu hỏi cố định. Các câu có thể dùng chung văn bản nguồn. Khoảng tin cậy phản ánh biến thiên khi lấy lại mẫu câu hỏi trong tập này, chưa bao quát thay đổi mô hình, lần sinh hoặc ngữ liệu.
- Để kiểm tra cách lấy mẫu, mã tái tạo đúng hai KTC của KFR từ khóa trong báo cáo, từ 6,1 đến 26,0 điểm so với Full và từ −8,1 đến 14,3 điểm so với NaiveRAG. Hai kết quả này chỉ dùng để đối chiếu kỹ thuật.

Từ thư mục gốc chạy `python -B src/stage5_significance.py`. [summary.json](summary.json) ghi kết quả và số lượt hợp lệ. [per_question.json](per_question.json) ghi từng hàng theo thứ tự tử số Hybrid, mẫu số Hybrid, tử số đối thủ, mẫu số đối thủ.
