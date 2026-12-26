# Đối chiếu tên riêng và mốc thời gian trong KFR

Thử nghiệm Stage 5 dùng lại câu trả lời đã lưu. Có 1.003 lượt đối chiếu, gồm 99 cụm dữ kiện × 9 phương pháp trên CV04 và 28 cụm × 4 phương pháp trên hai tập mở rộng. Mỗi cụm được tính một lần cho mỗi phương pháp, kể cả khi chứa nhiều tên hoặc nhiều năm.

## Cách đọc kết quả

| Tập | Phương pháp | KFR gốc | Sau làm sạch | Thêm điều kiện tên và thời gian |
|---|---|---:|---:|---:|
| CV04 | TagRAG-Hybrid | 58/99 | 52/99 | 19/99 |
| CV04 | NaiveRAG | 54/99 | 51/99 | 14/99 |
| CV04 | TagRAG Full | 42/99 | 38/99 | 13/99 |
| CV04 | LightRAG | 39/99 | 35/99 | 10/99 |
| VPO_04 | TagRAG-Hybrid | 15/16 | 15/16 | 9/16 |
| EXT_01 | TagRAG-Hybrid | 12/12 | 12/12 | 12/12 |

[Xem tất cả phương pháp](summary.json) hoặc [tra từng lượt](facts.jsonl) theo `scope`, `method`, `qid` và `fact` (đánh số từ 1). Ví dụ, ở cụm 3 của câu `q_082`, cả Full và Hybrid đều được tính điểm gốc dù thiếu “Mạc Đĩnh Chi” và năm 1308. Hai câu trả lời này đã mất điểm ngay khi bỏ mã nguồn sách.

1. **KFR gốc** (`legacy`) dùng lại hàm Stage 4 và kiểm tra tổng số lượt khớp với kết quả đã lưu cho từng phương pháp.
2. **Sau làm sạch** (`masked`) bỏ mã sách, mã đoạn, chỉ dẫn số trang, URL và dấu định dạng thường gặp. Giữ ngưỡng khớp từ 45% và khớp ít nhất một nửa các số được Stage 4 xét nếu có.
3. **KFR nghiêm ngặt** (`strict`) yêu cầu đạt bước 2 và có đủ tên, năm trong [bảng yêu cầu](../../../data/eval/kfr_requirements.json). Bảng này do AI lập từ 127 cụm tham chiếu, chưa được người chấm xác nhận độc lập. Tên được so theo cụm liên tiếp, chuẩn hóa Unicode, giữ dấu tiếng Việt, cho phép khác chữ hoa, gạch nối và một số biến thể chính tả khai báo trong mã. Các số chỉ số lượng như 660 bài được tách khỏi mốc năm.

Mỗi năm phải xuất hiện trong cùng phần câu với chủ thể được gắn mốc, cách tối đa 48 từ tách bằng khoảng trắng. Trong số các chủ thể có mốc năm của cùng câu hỏi, ưu tiên tên gần nhất phía trước, hoặc tên đầu tiên nếu năm đứng trước. Khoảng năm ghi ngược bị đánh dấu. Dữ liệu thực chỉ có mốc đến năm. Kiểm thử ngày, tháng dùng ví dụ tự tạo.

**Giới hạn.** Quy tắc có thể bỏ sót cách gọi tắt, đại từ hoặc năm ở câu tiếp theo. Khi một người có nhiều sự kiện, việc nhắc đủ tên và năm vẫn có thể gán sai sự kiện. Điểm phù hợp để kiểm tra độ nhạy của KFR và tìm câu cần đọc lại. Chênh lệch giữa hai cách tính không đo mức thay đổi chất lượng mô hình.

## Đối chiếu với người chấm

[Check6](check6.json) gồm 6 câu, 25 cụm × 3 phương pháp. Chỉ nhãn *Đủ* được tính là dương tính. Cả *Thiếu* và *Sai* đều được tính là âm tính. So sánh này dùng phiếu của một thành viên, tách biệt với lượt AI chấm 24 câu.

| Chỉ số | Nhận đúng | Nhận nhầm | Bỏ sót | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gốc | 4 | 33 | 0 | 10,8% | 100% | 0,195 |
| Sau làm sạch | 4 | 28 | 0 | 12,5% | 100% | 0,222 |
| Nghiêm ngặt | 2 | 9 | 2 | 18,2% | 50% | 0,267 |

Cả hai lượt bỏ sót thuộc cụm 2 của `q_068`. NaiveRAG và Hybrid viết “Liễu chỉ” thay cho “Liễu chi” trong tham chiếu. Người chấm vẫn đánh giá đủ. Chỉ có 4 lượt dương tính trong 75 lượt, nên chưa thể khẳng định hiệu quả chung.

## Kiểm thử có kiểm soát

[Kiểm thử tự tạo](controls.json) giữ nguyên 127 cụm rồi lần lượt thay từ cuối của từng tên đã đánh dấu bằng XYZ hoặc tăng một năm đến mốc chưa có trong cụm. Cả hai cách tính đều nhận đủ 127 cụm gốc. KFR gốc vẫn cho điểm 324/324 lượt thay tên và 45/58 lượt đổi năm. Bản nghiêm ngặt loại cả 382 lượt đã sửa. Thử nghiệm này kiểm tra quy tắc trên chính các nhãn đã lập, không ước lượng độ chính xác trên câu trả lời tự nhiên.

## Chạy lại trên CPU

Từ thư mục gốc, chạy lệnh đầu để tạo lại kết quả. Lệnh thứ hai chạy cùng phép đo và đọc thêm phiếu Check6 cùng khóa giải mã trong `local/human_eval/check6/`. Chỉ số tổng hợp được ghi vào `check6.json` khi dùng tùy chọn này.

```bash
python -B src/stage5_kfr_strict.py
python -B src/stage5_kfr_strict.py --check6
```
