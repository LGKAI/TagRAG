# Báo cáo Tiền xử lý & Thống kê Ngữ liệu Tiếng Việt (TagRAG Corpus)

## 1. Tổng quan nguồn dữ liệu & Pipeline làm sạch
- **VPO_01 (*Hán Văn Tinh Túy* — Lãng Nhân)**: Khai thác từ `02_ocr_tho/ocr_results.jsonl` (375 trang). Dùng trực tiếp `layout_summary.dich_nghia_lines` cho các trang song ngữ 3 dòng để tránh lẫn phiên âm đứt đoạn, kết hợp tiểu dẫn, dịch thơ và tiểu sử đã lọc running header.
- **VPO_02 (*Thể Loại Từ Việt Nam Thời Trung Đại* — Phạm Văn Ánh)**: Khai thác trực tiếp lớp text nhúng sạch từ PDF gốc (trang 6–544 gồm *Lời nói đầu*, *Phần 1–3*, *Phụ lục 1*); loại bỏ bìa/mục lục (1–5), bảng thống kê Phụ lục 2 (545–551), ảnh Hán văn Phụ lục 3 (552–604), tài liệu tham khảo & chỉ mục (605–645); lọc các cụm ký tự Hán bị lỗi font trong ngoặc và ký hiệu nhiễu.
- **VPO_03 (*Thơ Văn Lý – Trần Tập II, Quyển Thượng* — Nguyễn Huệ Chi chủ biên)**: Khai thác từ `02_ocr_tho/ocr_results.jsonl` (795 trang) kết hợp bổ sung bản dịch nghĩa sạch trang 25 (*Thiền tông chỉ nam tự*); lọc running header, số trang, dòng OCR độ tin cậy quá thấp và các cụm ký tự in hoa vô nghĩa do VietOCR đọc nhầm chữ Hán.

## 2. Bảng thống kê quy mô dữ liệu (So sánh với TagRAG UltraDomain Mix)

| Tập dữ liệu | Nguồn trích xuất | Trang giữ lại | Số Docs | Số Chunks | Từ thô | Từ sau làm sạch | Tỷ lệ giữ (%) | Tokens ước tính (~1.45×) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VPO_01** (Hán Văn Tinh Túy) | VietOCR + layout_summary (375 pages) | 374/375 | 24 | 47 | 36,604 | 27,756 | 75.83% | 42,721 |
| **VPO_02** (Thể Loại Từ Việt Nam Thời Trung Đại) | PDF embedded text layer (pages 6–544 / 645) | 539/539 | 31 | 173 | 119,570 | 116,235 | 97.21% | 183,976 |
| **VPO_03** (Thơ Văn Lý – Trần Tập II, Quyển Thượng) | VietOCR (795 pages) + page 25 clean text supplement | 739/796 | 44 | 323 | 232,814 | 228,290 | 98.06% | 361,948 |
| **Tổng cộng (Vi-HanNom-RAG)** | **3 tác phẩm cổ điển** | **1652/1710** | **99** | **543** | **388,988** | **372,281** | **95.71%** | **588,645** |
| *Tham chiếu: UltraDomain Mix (TagRAG)* | *18 lĩnh vực (tiếng Anh)* | *-* | *61* | *579* | *-* | *-* | *-* | *619,009* |

## 3. Thống kê Chunking & Làm sạch nhiễu
- **Tham số chunking**: Target `~820` từ/chunk (`~1,189` tokens, khớp `chunk_size=1200` trong paper TagRAG), overlap `~70` từ (`~101` tokens).
- **Độ dài thực tế**: Trung bình `747.6` từ/chunk (`~1084.1` tokens); min `77` từ, max `820` từ.
- **Nhiễu đã loại bỏ**: `2,990` dòng running header / số trang / rác thuần ký tự, và `3,685` cụm ký tự Hán lỗi font hoặc cụm OCR rác nội dòng.
- **Hạn chế còn tồn tại (đưa vào Section 5 & Error Analysis)**: `VPO_01` và `VPO_03` vẫn còn rải rác lỗi dấu thanh tiếng Việt do VietOCR (ví dụ: nhầm `Tông` thành `Tòng`, `Phật` thành `Phát`, sai dấu hỏi/ngã ở tên riêng ít gặp). Đây là phép thử thực tế tốt để đánh giá khả năng tổng hợp & khử nhiễu ở mức *Knowledge Summary* của TagRAG so với *NaiveRAG*.

## 4. Mẫu dữ liệu sau làm sạch
### VPO_01 — Hán Văn Tinh Túy (Lãng Nhân)
```text
THÚC-HƯỚNG HẠ TUYÊN.TỬ BẦN
THÚC-HƯỞNG CHÚC MỪNG
TUYÊN-TỬ NGHèo
Tả Khâu Minh
Thúc-Hướng thăm hàn tuyên-tử
Tuyên-tử lo nghèo, Thúc-Hướng ngỏ lời mừng
Tuyên-tử nói: ta có danh là khanh-tướng
nhưng không có thực, không lầy gì theo được bạn
Bởi thề nên lo. Bác mừng ta là lý gì?
Nói: Xưa Loan-vũ-tử ruộng không có đủ trăm người,
lộc không đủ cúng tê cha mẹ
đức hạnh được tuyên dương, thuận phép nước
Hàn-tuyên-Tử đương than nghèo khồ,
Thúc-Hướng nghe, hớn...
```

### VPO_02 — Thể Loại Từ Việt Nam Thời Trung Đại (Phạm Văn Ánh)
```text
TỪ- KHÁI NIỆM, ĐẶC ĐIỂM VÀ MỘT số NÉT
VỀ THỂ LOẠI TỪTẠI ĐÔNG Á
1.1. Khái niệm thể loại từ
Từ (ÍT) là thể loại văn học có nguồn gốc từ Trung Quốc,
nguyên tên đầy đủ là khúc tử từ có nghĩa là phần lời
của bài hát. Sáng tác từ ban đầu được thực hiện theo nguyên tắc
“tiên nhạc hậu từ” (trước lời sau), “ỷ thanh
điền từ”
- dựa vào âm nhạc để điền lời), hoặc “
y thanh
điền từ”
- nương vào âm nhạc để điền lời); trên cơ sở
bản nhạc có sẵn (yến nhạc người...
```

### VPO_03 — Thơ Văn Lý – Trần Tập II, Quyển Thượng (Nguyễn Huệ Chi chủ biên)
```text
Nhân Tông) nhằm dụ nước ta quy phụ và bắt Nhàn, Tông thân sang châu, Nhưng do
kết quả bà lần chiến thắng oanh liệt của nhân dân ta, do thái độ mềm mỏng nhưng
kiên quyết của vua tỏi nhà Trần, đối: với nước tư. hiền khanh: đã phải có Thái độ
kinh nè, Trong bài thợ họa đáp với vua Trần, Hiện Khanh đã viết
An-nam tuy tiều văn chương tại.
Vị khả khinh đàm tỉnh đề oa.
Nghĩa là
Nước An-nam tuy nhỏ-nhirng có văn chương
Chưa thê nói một cách nông cạn họ t...
```
