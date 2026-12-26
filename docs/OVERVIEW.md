# LM40 · Thiết kế thực nghiệm

## Dữ liệu và phạm vi

Nhóm dùng ba tập sách của CV04 để trả lời câu hỏi tiếng Việt. Mỗi tác phẩm có thể đi kèm tiểu dẫn, chú giải và bản dịch. Không huấn luyện thêm mô hình. Cả 84 câu đều dùng cho đánh giá, không có tập huấn luyện hoặc tập phát triển riêng.

| Mã | Tác phẩm | Dòng dóng hàng | Nội dung |
|---|---:|---:|---|
| VPO_01 | 25 | 1.177 | Hán văn tinh túy |
| VPO_02 | 179 | 2.254 | Thể loại từ Việt Nam thời trung đại |
| VPO_03 | 340 | 6.126 | Thơ văn Lý–Trần, tập II, quyển thượng |

Bảng dóng hàng giữ chữ Hán, phiên âm, dịch nghĩa và dịch thơ. Hệ thống lập chỉ mục phần tiếng Việt cùng văn xuôi đã lọc trùng, tạo [129 tài liệu và 746 đoạn](../data/processed/corpus_report.md). Tên có dấu, dị bản nhan đề và chữ nhận dạng sai vẫn có thể làm hai thực thể bị gộp. [Kiểm tra gộp nhãn](../outputs/analysis/ocr_merge_audit.md) dùng bản ghi đã lưu và không sửa đồ thị của lượt chạy chính.

## So sánh phương pháp

Mốc tham chiếu là [TagRAG](https://doi.org/10.18653/v1/2026.findings-acl.321). Nhóm cài đặt chuỗi nhãn, đồ thị có hướng không chu trình và tóm tắt theo miền, điều chỉnh lời nhắc và quy tắc gộp nhãn cho tiếng Việt. Đồ thị được cập nhật theo thứ tự ba tập sách. Qwen3-4B sinh tối đa 768 token mỗi câu, BGE-M3 dùng để truy xuất và đo tương đồng.

| Cấu hình | Câu hỏi thực nghiệm |
|---|---|
| Zero-shot | Mô hình trả lời được gì khi thiếu văn bản nguồn? |
| NaiveRAG | Sáu đoạn truy xuất bằng vector giữ được bao nhiêu chi tiết? |
| LightRAG | Đồ thị thực thể và quan hệ khác đồ thị nhãn ở chi phí và chất lượng nào? |
| TagRAG v1, v2, Full | Kết quả thay đổi ra sao khi lần lượt thêm sách? |
| Bỏ chuỗi nhãn, bỏ hợp nhất | Mỗi thành phần đóng góp gì khi dùng cả ba sách? |
| TagRAG-Hybrid | Đoạn văn gốc có bù được dữ kiện thiếu trong tóm tắt không? |

Với Hybrid, ngân sách mục tiêu 3.200 token gồm 1.200 token tóm tắt và 2.000 token cho một đến ba đoạn. Độ dài là ước tính. Biến thể hai lượt dùng nguyên ngữ cảnh Hybrid của 24 câu nhóm B. Đây là phép thử bổ sung, tách khỏi bảng chính.

## Cách đọc kết quả

- [Bộ câu hỏi](../data/eval/eval_report.md) có 60 câu tổng hợp và 24 câu nhiều dữ kiện. ROUGE-L, BERTScore, cosine và KFR dùng nhóm thứ hai.
- KFR từ khóa yêu cầu độ phủ từ ít nhất 45% và khớp ít nhất nửa số mốc số nếu có. Strict KFR loại mã sách và trang, kiểm tra tên và ghép năm với đúng chủ thể trong cùng mệnh đề. Tỷ lệ giữ lại lấy số cụm khớp cả hai bước chia cho số cụm khớp ngữ cảnh.
- Qwen2.5-14B và Aya Expanse 8B chấm bảy cặp ban đầu theo cả hai thứ tự. Tiêu chí gồm độ bao quát, độ đa dạng, khả năng hỗ trợ người đọc và lựa chọn tổng thể. Khi đổi thứ tự dẫn đến hai lựa chọn khác nhau, mỗi bên nhận nửa điểm. Ba cặp có Hybrid và các tập mở rộng dùng Qwen2.5.
- [Đánh giá theo dữ kiện](HUMAN_EVALUATION.md) dùng ba phương pháp và có người đối chiếu sáu câu. Cỡ mẫu nhỏ và chỉ có một người chấm giới hạn khả năng khái quát.
- [VPO_04 và EXT_01](../data/extra/extra_report.md) lần lượt kiểm tra cập nhật đồ thị với 20 truyện và lập chỉ mục riêng 12 bài AI/NLP. Mỗi tập chỉ có bốn câu tổng hợp và bốn câu nhiều dữ kiện.

Nguồn mô hình, thư viện, bài báo và các tập dữ liệu được ghi trong [danh mục tài liệu](../report/assets/references.bib), [mã tải dữ liệu](../src/stage0/fetch_extra_data.py) và [notebook](../notebooks).
