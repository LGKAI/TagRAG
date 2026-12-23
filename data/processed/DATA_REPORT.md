# Báo Cáo Tiền Xử Lý Ngữ Liệu Vi-HanNom-RAG v2 (Chuẩn Dóng Hàng CV04 100%)

## 1. Nâng cấp cốt lõi so với bản tiền xử lý cũ
- Thay thế hoàn toàn phần văn thơ OCR thô bị lệch dòng bằng **9.557 dòng dóng hàng 4 cột đã hiệu đính bản in (`04_dong_hang/VPO_0X_parallel.tsv`, 544 tác phẩm, 12.199 bản sửa ô theo ảnh scan, 0 cờ lệch Hán–Âm, 0 dồn đoạn)**.
- Giữ đầy đủ **hệ thống khảo chứng học thuật** (Tiểu dẫn & Tiểu sử `VPO_01`, Phần 1–2 lý luận & khảo biện `VPO_02` trích bằng PyMuPDF đa nền tảng, Tiểu sử & Khảo đính/Chú thích `VPO_03` + bản dịch sạch trang 25) đã khử trùng lặp dòng với bảng dóng hàng.

## 2. Thống kê quy mô ngữ liệu mới

| Bộ sách | Nguồn tích hợp | Tác phẩm dóng hàng | Dòng dóng hàng | Docs | Chunks | Từ sạch | Tokens (~1.45×) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **VPO_01** | CV04 Aligned TSV (25 works, 1,177 rows) + Tiểu dẫn/Tiểu sử prose | 25 | 1,177 | 25 | 63 | 34,574 | 53,986 |
| **VPO_02** | PyMuPDF embedded text (p.6–135) + CV04 Aligned TSV (179 works, 2,254 rows) | 179 | 2,254 | 37 | 218 | 128,324 | 204,441 |
| **VPO_03** | CV04 Aligned TSV (340 works, 6,126 rows) + deduplicated bios/notes + p.25 clean | 340 | 6,126 | 67 | 465 | 286,094 | 455,647 |
| **Tổng cộng** | **3 bộ sách (v2 Aligned)** | **544** | **9,557** | **129** | **746** | **448,992** | **714,074** |

- **Chunking:** TB `660.1` từ/chunk (`~957.2` tokens), min `132`, max `932`.
- **Khử nhiễu & trùng lặp:** loại `2,744` dòng header/số trang, khử `12,282` dòng OCR trùng với TSV dóng hàng sạch, lọc `3,916` cụm ký tự rác.
