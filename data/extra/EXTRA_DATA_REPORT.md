# Báo Cáo Kiểm Chứng Ngữ Liệu Mở Rộng (Stage 6 Extra Data)

> Lưu trữ riêng tại `data/extra/` — **không ghi đè** tập frozen `data/processed/` (543 chunks) của Stage 1–5.

## 1. Bảng Thống Kê & Kiểm Chứng Chất Lượng (`--verify`)

| Tập dữ liệu | Miền & Nguồn mở | Bản quyền | Số Docs | Số Chunks | Tổng từ | Est. Tokens | TB từ/chunk | Tỷ lệ dấu TV min | Max Doc Jaccard | Lỗi Markup / Trùng | Trạng thái |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`VPO_04`** | *Truyền kỳ mạn lục* (Nguyễn Dữ, Wikisource TV) | Public Domain | 20 | 91 | 61,876 | 96,925 | 734.6 | 48.7% | 0.4265 | 0 / 0 | **PASS** |
| **`EXT_01`** | *Trí tuệ nhân tạo & NLP* (Wikipedia TV) | CC BY-SA 4.0 | 12 | 59 | 41,231 | 64,556 | 754.6 | 72.3% | 0.4739 | 0 / 0 | **PASS** |

## 2. Giá trị khoa học của 2 tập dữ liệu mới

1. **`VPO_04` (*Truyền kỳ mạn lục* — Nguyễn Dữ):**
   - Cùng miền văn học trung đại Hán–Việt với `VPO_01..03`, dùng trực tiếp để kiểm thử **Incremental Update vòng `v4`** (`v3 → v4`).
   - Kết nối trực tiếp với lỗi trọng tâm đã phát hiện ở Stage 4–5: phân biệt tác gia **Nguyễn Dữ** (thế kỷ XVI, *Truyền kỳ mạn lục*) với **Nguyễn Du** (thế kỷ XVIII–XIX, *Hán Văn Tinh Túy* `VPO_01`).
2. **`EXT_01` (*Vi-AI-NLP Mini Corpus*):**
   - Miền hoàn toàn mới (Khoa học Máy tính / AI / NLP tiếng Việt hiện đại, không có nhiễu OCR), dùng để kiểm thử khả năng **tổng quát hóa đa miền (Cross-Domain Generalization)** của `TagRAG` và `TagRAG-Hybrid v2` với Root Domain `"TRÍ TUỆ NHÂN TẠO VÀ XỬ LÝ NGÔN NGỮ TỰ NHIÊN"`.
