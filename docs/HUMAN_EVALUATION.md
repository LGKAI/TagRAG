# LM40 — Đối chiếu đánh giá của AI và người chấm

Trong đồ án cuối kỳ LM40, nhóm dùng lại bộ dữ liệu Hán–Việt CV04 từ giữa kỳ. AI chấm 24 câu nhóm B với 99 cụm dữ kiện tham chiếu cho từng phương pháp. Một thành viên chấm 6 câu trong số đó. Mẫu đối chiếu gồm 18 câu trả lời của NaiveRAG, TagRAG Full và TagRAG-Hybrid.

## Kết quả trên 6 câu chung

| Nội dung đối chiếu | Trùng nhau | Tỉ lệ | Cohen’s κ |
|---|---:|---:|---:|
| Nhãn từng cụm dữ kiện | 65/75 | 86,7% | 0,755 |
| Chọn câu trả lời tốt nhất, tính cả hòa | 5/6 | 83,3% | 0,739 |

Có 25 cụm dữ kiện, mỗi cụm được chấm trên 3 câu trả lời. Bảng dưới đây cho thấy 10 lượt khác nhau nằm ở đâu.

| Người chấm ↓ / AI → | Đủ | Thiếu | Sai |
|---|---:|---:|---:|
| Đủ | 4 | 0 | 0 |
| Thiếu | 1 | 37 | 0 |
| Sai | 0 | 9 | 24 |

Trong 9 lượt, người chấm nhận định câu trả lời sai còn AI đánh giá là thiếu thông tin. Lượt còn lại thuộc câu 68, khi người chấm đánh giá tiêu chí nhận dạng thể từ trong câu trả lời Hybrid là thiếu, còn AI cho là đủ. Đây cũng là câu duy nhất khác lựa chọn tổng thể. Người chấm chọn hòa và AI chọn Hybrid.

Mức đồng thuận cho thấy hai bên thường áp dụng tiêu chí giống nhau trên mẫu này. Sáu câu và một người chấm chỉ cho phép nhận xét bước đầu. Nhiều nhãn thuộc cùng một câu, và chỉ một lựa chọn khác đi đã làm tỉ lệ đồng thuận tổng thể thay đổi 16,7 điểm phần trăm. Kết quả phản ánh mức nhất trí giữa hai bên, không đo độ chính xác của AI.

## Thiết kế

- **Chọn mẫu.** Sau khi có kết quả AI, nhóm lấy mẫu phân tầng với seed 42 theo mã nguồn, không dựa vào điểm. Câu 61 và 82 đã được thảo luận trước nên được loại khỏi mẫu. Mỗi nhóm nguồn có một câu và hai nhóm được chọn ngẫu nhiên có thêm một câu. Mẫu gồm VPO_01 (63, 64), VPO_02 (68), VPO_03 (74) và CROSS (79, 84).
- **Chấm.** Phiếu hiển thị câu trả lời dưới các ký hiệu A/B/C, mỗi hoán vị xuất hiện một lần. Người chấm có thể tra văn bản CV04. Nhãn Đủ áp dụng khi đáp án nêu đúng các ý cần thiết của cả cụm. Thiếu áp dụng khi bỏ sót một phần hoặc toàn bộ. Sai áp dụng khi có mâu thuẫn với nguồn, kể cả khi một số ý đúng. Mỗi câu có thêm một lựa chọn tổng thể theo độ chính xác, đầy đủ và rõ ràng, có thể chọn hòa.
- **Đối chiếu.** Chương trình quy đổi ký hiệu về tên phương pháp theo từng câu rồi tính tỉ lệ trùng và Cohen’s κ không trọng số. AI chấm theo cụm dữ kiện trong phiên Codex. Đây là phép đánh giá bổ sung, khác với Qwen và Aya chấm theo cặp ở Stage 4.

## Tệp và cách chạy

[Nhận xét của AI](../local/ai_check/README.md) · [Nhãn AI](../local/ai_check/ai_review.json) · [Ma trận và các bất đồng](../local/agreement.json)

Trên máy đã lưu phiếu, chạy từ thư mục gốc để tính lại kết quả.

```powershell
python -B -X utf8 src/compare_ai_human.py compare
```

Phiếu gốc nằm ở `local/human_eval/check6/returned/CV04_Check6_final.json`. Tệp `private_key.json` cùng phiên cho biết thứ tự A/B/C. Cả hai được giữ trên máy người chấm. Bản tổng hợp `local/agreement.json` chỉ chứa kết quả đối chiếu.

Trên máy mới, lệnh `python -B -X utf8 src/compare_ai_human.py prepare` tạo một phiên Check6 với thứ tự trả lời mới. Mở `local/human_eval/check6/Check6.html`, chấm và xuất phiếu vào thư mục `returned` của phiên đó. Lệnh compare cập nhật bản tổng hợp từ phiếu hiện tại.
