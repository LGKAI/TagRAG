# LM40 · Kiểm tra và nộp bài

## Đối chiếu hướng dẫn đề tài LM, phần III

| Nội dung | Vị trí và bằng chứng |
|---|---|
| Định dạng | [PDF tiếng Anh](../report/LM40_Report.pdf), 4 trang gồm cả tài liệu tham khảo. Tệp LaTeX dùng style ACL trong `report/assets`. |
| Tóm tắt và mục 1–3 | Câu hỏi nghiên cứu, ví dụ đầu vào và đầu ra ở câu 82, công trình liên quan và điểm khác của Hybrid. |
| Mục 4–5 | Sơ đồ kiến trúc, ngữ liệu giữa kỳ CV04, đồ thị tăng dần, chín cấu hình, ngân sách sinh, độ đo và quy trình chấm. |
| Mục 6 | Kết quả định lượng, bỏ từng thành phần, kiểm định, ví dụ sai tên và năm, đánh giá AI và người, thử nghiệm hai lượt và hai tập mở rộng. |
| Mục 7–8 | Hạn chế về cỡ mẫu và người chấm, đề xuất kiểm soát độ dài, tóm tắt phương pháp. |
| Mục 9 | GitHub và Kaggle đã có trong báo cáo. Cần thêm liên kết Drive của gói đã tải lên trước khi nộp. |
| Tài liệu tham khảo | [BibTeX](../report/assets/references.bib) ghi bài báo, mô hình, ngữ liệu và độ đo. Dữ liệu mở rộng có nguồn và giấy phép ở từng bản ghi. |

## Tạo gói trên máy có dữ liệu CV04

Từ thư mục gốc của bản Git, dùng Python 3.10 trở lên, Git và các đầu vào được liệt kê trong [quy trình thực nghiệm](TEAM_WORKFLOW.md). Không cần cài GPU để đóng gói.

```powershell
python -B -X utf8 -m unittest discover -s tests
python -B -X utf8 tools/package_submission.py
```

Chương trình đọc các đường dẫn thuộc dự án do Git quản lý và chín tệp CV04 cục bộ cần cho Stage 0. Tệp mới tạo cần được thêm vào Git trước khi đóng gói. Chương trình kiểm tra ZIP và thay bản cũ trong `submission/`. Thư mục này chỉ lưu trên máy. Không đẩy dữ liệu thô lên GitHub.

- `LM40_Source_Data.zip` gồm mã, notebook, cấu hình, dữ liệu, kết quả, phiếu Check6, tài liệu dự án và bản báo cáo ở thời điểm đóng gói. Tệp `private_key.json` là bảng ánh xạ A/B/C của phiếu chấm.
- `LM40_Report.pdf` là bản báo cáo nộp riêng. Các đồ thị lớn có thể dựng từ Stage 1 hoặc lấy từ [Kaggle](https://www.kaggle.com/datasets/phmchnkhoa/tagrag-artifacts-v1-v3). Gói không chứa trọng số mô hình, ảnh scan, PDF sách hoặc lịch sử Git.

## Hoàn tất mục 9

1. Tạo thư mục Google Drive của nhóm. Tải `LM40_Source_Data.zip` lên, cấp quyền xem cho giảng viên theo yêu cầu của lớp và sao chép liên kết **thư mục**. Giữ phạm vi chia sẻ phù hợp với quyền sử dụng ngữ liệu.
2. Trong [LM40_Report.tex](../report/LM40_Report.tex), thêm `\href{URL_THU_MUC}{Google Drive}` ở mục 9, thay `URL_THU_MUC` bằng liên kết vừa sao chép. Có thể rút ngắn phần mô tả GitHub để dành chỗ cho liên kết.
3. Chạy `tectonic report/LM40_Report.tex`, kiểm tra số trang và liên kết rồi chạy lại `python -B -X utf8 tools/package_submission.py`. Thay ZIP trong cùng thư mục Drive để cả bản PDF bên trong cũng có liên kết.
4. Kiểm tra quyền tải bằng tài khoản có quyền tương đương người chấm. Nộp bản PDF mới trong `submission/` theo kênh của lớp.
