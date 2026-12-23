# Báo Cáo Tiền Xử Lý Ngữ Liệu Vi-HanNom-RAG (Chuẩn Dóng Hàng CV04)

## 1. Kiến trúc tích hợp ngữ liệu
- **Lớp song song 4 cột đã hiệu đính bản in (`04_dong_hang/VPO_0X_parallel.tsv`):** **9.557 dòng dóng hàng** trên **544 tác phẩm** (`12.199` bản sửa ô theo ảnh scan, `0` cờ lệch Hán–Âm, `0` dồn đoạn), trình bày sạch theo cấu trúc *Tiêu đề + Phiên âm Hán–Việt + Dịch nghĩa + Dịch thơ*.
- **Lớp khảo chứng học thuật không trùng lặp:** giữ trọn Tiểu dẫn & Tiểu sử (`VPO_01`), Phần 1–2 lý luận & khảo biện (`VPO_02`, trích đa nền tảng bằng PyMuPDF), Tiểu sử & Khảo đính/Chú thích (`VPO_03` + bản dịch sạch trang 25) đã khử dòng trùng với bảng dóng hàng.

## 2. Thống kê quy mô ngữ liệu

| Bộ sách | Nguồn tích hợp | Tác phẩm dóng hàng | Dòng dóng hàng | Docs | Chunks | Từ sạch | Tokens (~1.45×) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **VPO_01** | CV04 Aligned TSV (25 works, 1,177 rows) + Tiểu dẫn/Tiểu sử prose | 25 | 1,177 | 25 | 63 | 34,574 | 53,551 |
| **VPO_02** | PyMuPDF embedded text (p.6–135) + CV04 Aligned TSV (179 works, 2,254 rows) | 179 | 2,254 | 37 | 218 | 127,764 | 204,225 |
| **VPO_03** | CV04 Aligned TSV (340 works, 6,126 rows) + deduplicated bios/notes + p.25 clean | 340 | 6,126 | 67 | 465 | 286,654 | 456,298 |
| **Tổng cộng** | **3 bộ sách (CV04 Aligned)** | **544** | **9,557** | **129** | **746** | **448,992** | **714,074** |

- **Chunking:** TB `660.1` từ/chunk (`~957.2` tokens), min `132`, max `932`.
- **Khử nhiễu & trùng lặp:** loại `2,744` dòng header/số trang, khử `12,282` dòng OCR trùng với TSV dóng hàng sạch, lọc `3,916` cụm ký tự rác.
