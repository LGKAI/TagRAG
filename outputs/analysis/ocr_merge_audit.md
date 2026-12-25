# Kiểm Toán Định Lượng OCR-Aware Merging & Đánh Giá Context-Gated Gate

## 1. Tổng quan toàn bộ 178 quy tắc dấu thanh (336/387 sự kiện gộp)

| Chỉ số | Quy tắc duy nhất (Rules) | Sự kiện gộp (Events) |
|---|---:|---:|
| Tổng quy tắc khác biệt dấu thanh (`diacritic_or_tone_diff`) | 178 | 336 |
| **Bị chặn bởi Context-Gated Filter (`BLOCK_MERGE`)** | **7** (3.93%) | **9** (2.68%) |
| Cho phép gộp (`ALLOW_MERGE`) | 171 (96.07%) | 327 |
| — Trong số cho phép gộp: **Đảo lại chiều đúng (`clean` làm gốc)** | **55** (32.16%) | **109** |

## 2. Kiểm chứng trên tập nhãn thực thể lịch sử & chiều lỗi OCR

- **Chặn gộp nhầm thực thể khác biệt (Distinct-Entity Collisions):** Chặn được **1/3** quy tắc (33.33%).
- **Khắc phục đảo chiều chuẩn hóa (`clean → typo` do first-seen):** Xử lý đúng **5/5** quy tắc (100.0%, trong đó đảo chiều trực tiếp sang từ chuẩn 4 quy tắc).

## 3. Ví dụ tiêu biểu bị chặn gộp nhầm (`BLOCK_MERGE`)

| Từ nguồn (`from`) | Từ đích cũ (`to`) | Hits (from / to) | VPO_02 (clean) | Doc Jaccard | Lý do chặn |
|---|---|---:|---:|---:|---|
| `NGUYỄN DỮ` | `NGUYỄN DU` | 5 / 11 | 5 / 10 | 0.00 | `both_attested_in_clean_VPO02_distinct_docs` |
| `ĐÔNG-SƠN` | `ĐỘNG SƠN` | 11 / 10 | 0 / 0 | 0.00 | `balanced_disjoint_corpus_entities` |
| `LƯƠNG NHƯ HỘC` | `LƯƠNG NHỮ HỘC` | 3 / 1 | 3 / 1 | 0.00 | `both_attested_in_clean_VPO02_distinct_docs` |
| `NHÀ NGUYỄN` | `NHÀ NGUYÊN` | 8 / 33 | 7 / 6 | 0.05 | `both_attested_in_clean_VPO02_distinct_docs` |
| `CHINH PHU GỬI VỀ` | `CHINH PHU GÙI VỀ` | 3 / 1 | 3 / 1 | 0.00 | `both_attested_in_clean_VPO02_distinct_docs` |
| `ĐIỀU-NGƯ` | `ĐIỀU NGỰ` | 4 / 2 | 0 / 1 | 0.00 | `balanced_disjoint_corpus_entities` |
| `VIÊN CÔNG` | `VIỄN CÔNG` | 5 / 7 | 0 / 0 | 0.00 | `balanced_disjoint_corpus_entities` |

## 4. Ví dụ đảo chiều chuẩn hóa từ `typo` về `clean` (`direction_corrected = True`)

| Từ chuẩn (`from`) | Đích cũ bị lỗi (`to`) | Số lần gộp | Hits (from / to) | Đích mới đề xuất |
|---|---|---:|---:|---|
| `TRẦN ANH TÔNG` | `TRẦN ẢNH TÔNG` | 10 | 14 / 4 | **`TRẦN ANH TÔNG`** |
| `PHẠM TÚ CHÂU` | `PHẠM TỨ CHÂU` | 9 | 25 / 6 | **`PHẠM TÚ CHÂU`** |
| `PHẬT PHÁP` | `PHÁT PHÁP` | 8 | 41 / 4 | **`PHẬT PHÁP`** |
| `TÌNH YÊU` | `TÌNH YẾU` | 7 | 10 / 0 | **`TÌNH YÊU`** |
| `ĐỖ VĂN HỶ` | `ĐỖ VĂN HỲ` | 6 | 19 / 14 | **`ĐỖ VĂN HỶ`** |
| `ĐIỆU TỪ TRUNG ĐẠI` | `DIỄU TỪ TRUNG ĐẠI` | 5 | 0 / 0 | **`ĐIỆU TỪ TRUNG ĐẠI`** |
| `ĐỊA ĐÁNH TRONG VĂN BẢN` | `ĐỊA DANH TRONG VĂN BẢN` | 4 | 0 / 0 | **`ĐỊA ĐÁNH TRONG VĂN BẢN`** |
| `CÔNG CHÚA` | `CÔNG CHƯA` | 3 | 198 / 2 | **`CÔNG CHÚA`** |
| `PHẠM TRỌNG YÊM` | `PHẠM-TRỌNG-YÉM` | 2 | 3 / 1 | **`PHẠM TRỌNG YÊM`** |
| `THẦN TƯỢNG` | `THẦN TƯỞNG` | 2 | 3 / 0 | **`THẦN TƯỢNG`** |

## 5. Ví dụ sửa lỗi OCR đúng được giữ nguyên (`ALLOW_MERGE`)

| Biến thể OCR (`from`) | Đích chuẩn (`to`) | Số lần gộp | Hits (from / to) |
|---|---|---:|---:|
| `LỊCH SỬ THỜI TRUNG ĐẠI` | `LỊCH SỬ THỜI TRƯNG ĐẠI` | 33 | 0 / 0 |
| `NHÂN VẬT LỊCH SỬ THỜI TRUNG ĐẠI` | `NHÂN VẬT LỊCH SỬ THỜI TRƯNG ĐẠI` | 27 | 0 / 0 |
| `NHÂN VẬT VĂN HỌC TRUNG ĐẠI` | `NHÂN VẬT VĂN HÓC TRUNG ĐẠI` | 8 | 0 / 0 |
| `CHỦ THÍCH` | `CHÚ THÍCH` | 8 | 179 / 377 |
| `PHÉP TRỊ DÂN KHOAN VÃ MÃNH` | `PHÉP TRỊ DÂN KHOAN VÀ MÃNH` | 6 | 0 / 0 |
| `TRẦN NHÀN TÔNG` | `TRẦN NHÂN TÔNG` | 6 | 6 / 43 |
| `THƠ THỜI ĐẠI LÝ–TRẦN` | `THƠ THƠI ĐẠI LÝ–TRẦN` | 3 | 0 / 0 |
| `TRẦN THẢI TÔNG` | `TRẦN THÁI TÔNG` | 3 | 5 / 19 |
| `KHẢO ĐÌNH` | `KHẢO ĐÍNH` | 3 | 55 / 382 |
| `TRẦN THÀNH TÔNG` | `TRẦN THÁNH TÔNG` | 3 | 6 / 14 |
