# Kiểm Toán Định Lượng OCR-Aware Merging & Đánh Giá Context-Gated Gate

## 1. Tổng quan toàn bộ 158 quy tắc dấu thanh (243/287 sự kiện gộp)

| Chỉ số | Quy tắc duy nhất (Rules) | Sự kiện gộp (Events) |
|---|---:|---:|
| Tổng quy tắc khác biệt dấu thanh (`diacritic_or_tone_diff`) | 158 | 243 |
| **Bị chặn bởi Context-Gated Filter (`BLOCK_MERGE`)** | **5** (3.16%) | **5** (2.06%) |
| Cho phép gộp (`ALLOW_MERGE`) | 153 (96.84%) | 238 |
| — Trong số cho phép gộp: **Đảo lại chiều đúng (`clean` làm gốc)** | **49** (32.03%) | **97** |

## 2. Kiểm chứng trên tập nhãn thực thể lịch sử & chiều lỗi OCR

- **Chặn gộp nhầm thực thể khác biệt (Distinct-Entity Collisions):** Chặn được **2/23** quy tắc (8.7%).
- **Khắc phục đảo chiều chuẩn hóa (`clean → typo` do first-seen):** Xử lý đúng **20/30** quy tắc (66.67%, trong đó đảo chiều trực tiếp sang từ chuẩn 20 quy tắc).

## 3. Ví dụ tiêu biểu bị chặn gộp nhầm (`BLOCK_MERGE`)

| Từ nguồn (`from`) | Từ đích cũ (`to`) | Hits (from / to) | VPO_02 (clean) | Doc Jaccard | Lý do chặn |
|---|---|---:|---:|---:|---|
| `NGUYỄN DỮ` | `NGUYỄN DU` | 5 / 11 | 5 / 10 | 0.00 | `both_attested_in_clean_VPO02_distinct_docs` |
| `ĐÔNG HÁN` | `ĐỒNG HÀN` | 4 / 3 | 2 / 1 | 0.00 | `both_attested_in_clean_VPO02_distinct_docs` |
| `HÀ VĂN TÁN` | `HÀ VĂN TẤN` | 2 / 3 | 0 / 0 | 0.00 | `balanced_disjoint_corpus_entities` |
| `HÀ VĂN TĂN` | `HÀ VĂN TẤN` | 2 / 3 | 0 / 0 | 0.00 | `balanced_disjoint_corpus_entities` |
| `ĐÔNG-SƠN` | `ĐỘNG SƠN` | 6 / 7 | 0 / 0 | 0.00 | `balanced_disjoint_corpus_entities` |

## 4. Ví dụ đảo chiều chuẩn hóa từ `typo` về `clean` (`direction_corrected = True`)

| Từ chuẩn (`from`) | Đích cũ bị lỗi (`to`) | Số lần gộp | Hits (from / to) | Đích mới đề xuất |
|---|---|---:|---:|---|
| `TRẦN TUNG` | `TRÀN TUNG` | 12 | 47 / 9 | **`TRẦN TUNG`** |
| `PHẠM TÚ CHÂU` | `PHẠM TỨ CHÂU` | 11 | 25 / 6 | **`PHẠM TÚ CHÂU`** |
| `TRÙNG DƯƠNG VÔ THI` | `TRÚNG DƯƠNG VÔ THI` | 5 | 2 / 0 | **`TRÙNG DƯƠNG VÔ THI`** |
| `KHẢO ĐÍNH` | `KHẢO ĐÌNH` | 5 | 125 / 55 | **`KHẢO ĐÍNH`** |
| `TRẦN ANH TÔNG` | `TRẦN ẢNH TÔNG` | 5 | 14 / 4 | **`TRẦN ANH TÔNG`** |
| `TRẦN THÁNH TÔNG` | `TRẦN THÀNH TÔNG` | 4 | 15 / 6 | **`TRẦN THÁNH TÔNG`** |
| `LÊ QUANG VIỆN` | `LE QUANG VIỆN` | 3 | 9 / 0 | **`LÊ QUANG VIỆN`** |
| `PHẠM MẠI` | `PHẠM MAI` | 3 | 12 / 1 | **`PHẠM MẠI`** |
| `KINH PHẬT` | `KINH PHẠT` | 3 | 10 / 0 | **`KINH PHẬT`** |
| `TÔ ĐÔNG PHA` | `TÔ ĐÔNG PHẠ` | 2 | 6 / 0 | **`TÔ ĐÔNG PHA`** |

## 5. Ví dụ sửa lỗi OCR đúng được giữ nguyên (`ALLOW_MERGE`)

| Biến thể OCR (`from`) | Đích chuẩn (`to`) | Số lần gộp | Hits (from / to) |
|---|---|---:|---:|
| `CHỦ THÍCH` | `CHÚ THÍCH` | 13 | 179 / 121 |
| `ĐỖ VĂN HỲ` | `ĐỖ VĂN HỶ` | 5 | 14 / 19 |
| `TỪ VĂN TRUNG ĐẠI` | `TỰ VĂN TRUNG ĐẠI` | 3 | 0 / 0 |
| `TRẦN THẢI TÔNG` | `TRẦN THÁI TÔNG` | 3 | 5 / 19 |
| `TRẦN QUỐC CHẦN` | `TRẦN QUỐC CHÂN` | 3 | 0 / 1 |
| `DANG TRAN CON` | `ĐẶNG TRẦN CÔN` | 2 | 0 / 24 |
| `QUÁN NIỆM` | `QUAN NIỆM` | 2 | 0 / 37 |
| `TRƯNG DƯƠNG` | `TRÙNG DƯƠNG` | 2 | 0 / 23 |
| `ĐIỀU THƠ TRUNG ĐẠI` | `ĐIỆU THƠ TRUNG ĐẠI` | 2 | 0 / 0 |
| `ĐỊA ĐÁNH TRONG VĂN HỌC` | `ĐỊA ĐẠNH TRONG VĂN HỌC` | 2 | 0 / 0 |
