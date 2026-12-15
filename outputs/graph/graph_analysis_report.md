# TagRAG Knowledge Graph Structural & Semantic Analysis

## 1. Quy mô Đồ thị, Tính hợp lệ DAG và Tái sử dụng Tăng dần (v1 → v2 → v3)

| Snapshot | Chunks | $|V_o|$ | $|E_o|$ | $|V_d|$ | $|E_d|$ | L0 / L1 / L2 / L3 | Valid DAG | Multi-parent Nodes | Elapsed (s) | LLM Calls | Reuse Rate |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `tagrag_v1` | 47 (+47) | 295 | 268 | 477 | 500 | 1 / 93 / 252 / 131 | YES | 16 (3.4%) | 1,178.5 | 819 | — |
| `tagrag_v2` | 220 (+173) | 1,219 | 1,230 | 1,682 | 1,796 | 1 / 267 / 937 / 477 | YES | 77 (4.6%) | 3,911.5 | 2,450 | 403/477 (84.5%) |
| `tagrag_v3` | 543 (+323) | 2,724 | 3,121 | 3,637 | 3,935 | 1 / 485 / 2071 / 1080 | YES | 186 (5.1%) | 6,999.8 | 4,157 | 1495/1682 (88.9%) |

## 2. Đánh giá Kế thừa Ngữ nghĩa (Semantic Inheritance Cosine Similarity — `BAAI/bge-m3`, `tagrag_v3`)

| Cặp quan hệ / Tầng | Số lượng | Mean Cosine | Std | Median | P10 | P90 |
|---|---:|---:|---:|---:|---:|---:|
| Edge `L0->L1` | 485 | **0.9080** | 0.0396 | 0.9158 | 0.8579 | 0.9473 |
| Edge `L1->L1` | 165 | **0.8895** | 0.0504 | 0.8905 | 0.8202 | 0.9510 |
| Edge `L1->L2` | 2,185 | **0.8220** | 0.0757 | 0.8255 | 0.7242 | 0.9172 |
| Edge `L1->L3` | 48 | **0.7400** | 0.0534 | 0.7508 | 0.6629 | 0.7974 |
| Edge `L2->L2` | 17 | **0.7656** | 0.0819 | 0.7773 | 0.6300 | 0.8520 |
| Edge `L2->L3` | 1,035 | **0.7737** | 0.0706 | 0.7804 | 0.6727 | 0.8584 |
| **All Parent→Child Edges** | 3,935 | **0.8215** | 0.0817 | 0.8248 | 0.7123 | 0.9250 |
| Random Non-Edge Baseline (`seed=42`) | 2,000 | 0.6460 | 0.1010 | 0.6416 | 0.5206 | 0.7801 |

> **Chênh lệch Kế thừa Ngữ nghĩa (All Edges − Random Baseline):** `+0.1755` cosine similarity.

### Độ tương đồng từ Gốc L0 xuống các tầng sâu (`root_to_layer`)

| Khoảng cách từ Root | Số Domain | Mean Cosine | Median |
|---|---:|---:|---:|
| `L0->L1` | 485 | 0.9080 | 0.9158 |
| `L0->L2` | 2,071 | 0.7546 | 0.7547 |
| `L0->L3` | 1,080 | 0.6474 | 0.6496 |

## 3. Kiểm toán OCR-Aware Merging & Cycle Prevention (`tagrag_v3`)

- **OCR Merges tổng cộng:** `287` sự kiện (`176` quy tắc duy nhất) — theo loại: `{'object': 253, 'domain': 34}`, theo nhóm: `{'format_punctuation_only': 44, 'diacritic_or_tone_diff': 243}`.
- **Quy tắc khác biệt dấu thanh / chính tả (`diacritic_or_tone_diff`):** `158` quy tắc duy nhất:

| Kind | From (Merged Variant) | To (Canonical) | Count |
|---|---|---|---:|
| `object` | `CHỦ THÍCH` | `CHÚ THÍCH` | 13 |
| `object` | `TRẦN TUNG` | `TRÀN TUNG` | 12 |
| `object` | `PHẠM TÚ CHÂU` | `PHẠM TỨ CHÂU` | 11 |
| `object` | `TRÙNG DƯƠNG VÔ THI` | `TRÚNG DƯƠNG VÔ THI` | 5 |
| `object` | `ĐỖ VĂN HỲ` | `ĐỖ VĂN HỶ` | 5 |
| `object` | `KHẢO ĐÍNH` | `KHẢO ĐÌNH` | 5 |
| `object` | `TRẦN ANH TÔNG` | `TRẦN ẢNH TÔNG` | 5 |
| `object` | `TRẦN THÁNH TÔNG` | `TRẦN THÀNH TÔNG` | 4 |
| `object` | `LÊ QUANG VIỆN` | `LE QUANG VIỆN` | 3 |
| `domain` | `TỪ VĂN TRUNG ĐẠI` | `TỰ VĂN TRUNG ĐẠI` | 3 |
| `object` | `TRẦN THẢI TÔNG` | `TRẦN THÁI TÔNG` | 3 |
| `object` | `TRẦN QUỐC CHẦN` | `TRẦN QUỐC CHÂN` | 3 |
| `object` | `PHẠM MẠI` | `PHẠM MAI` | 3 |
| `domain` | `KINH PHẬT` | `KINH PHẠT` | 3 |
| `object` | `TÔ ĐÔNG PHA` | `TÔ ĐÔNG PHẠ` | 2 |
| `object` | `DANG TRAN CON` | `ĐẶNG TRẦN CÔN` | 2 |
| `object` | `VỌNG GIANG NAM` | `VỢNG GIANG NAM` | 2 |
| `object` | `QUÁN NIỆM` | `QUAN NIỆM` | 2 |
| `object` | `LÝ VĂN PHỨC` | `LÝ VĂN PHÚC` | 2 |
| `object` | `TRƯNG DƯƠNG` | `TRÙNG DƯƠNG` | 2 |
| `domain` | `ĐIỀU THƠ TRUNG ĐẠI` | `ĐIỆU THƠ TRUNG ĐẠI` | 2 |
| `domain` | `ĐỊA ĐÁNH TRONG VĂN HỌC` | `ĐỊA ĐẠNH TRONG VĂN HỌC` | 2 |
| `object` | `TRẦN CANH` | `TRẦN CẢNH` | 2 |
| `object` | `VÔ TƯỞNG` | `VÔ TƯỚNG` | 2 |
| `object` | `CHỨ THÍCH` | `CHÚ THÍCH` | 2 |
| `object` | `TRÌNH THIỀN SƯ` | `TRỊNH THIỀN SƯ` | 2 |
| `object` | `NHÀ TỔNG` | `NHÀ TỐNG` | 2 |
| `object` | `TRÀN QUỐC TUẤN` | `TRẦN QUỐC TUẤN` | 2 |
| `object` | `TRẦN NHÀN TÔNG` | `TRẦN NHÂN TÔNG` | 2 |
| `object` | `NGUYỄN ĐÚC VÂN` | `NGUYỄN ĐỨC VĂN` | 2 |
| `object` | `BĂNG THÀNH` | `BĂNG THANH` | 2 |
| `object` | `NAM TRÂN` | `NAM TRẦN` | 2 |
| `object` | `PHẠM NGỘ` | `PHẠM NGÔ` | 2 |
| `domain` | `NHÂN VẬT TRUYỀN THUYẾT` | `NHÂN VẬT TRUYỆN THUYẾT` | 2 |
| `domain` | `ĐỊA ĐÁNH VÀ TRUYỀN THUYẾT` | `ĐỊA ĐÁNH VÀ TRUYỆN THUYẾT` | 2 |
| `object` | `NGUYỄN TỊCH` | `NGUYỄN TÍCH` | 1 |
| `object` | `TƯ TƯỞNG TÂN` | `TƯ TƯỞNG TẦN` | 1 |
| `domain` | `TƯ TƯỞNG HÁN PHI` | `TƯ TƯỞNG HÀN PHI` | 1 |
| `object` | `HOA GIÁN PHÁI` | `HOA GIAN PHÁI` | 1 |
| `object` | `THỈ DƯ ĐỒ PHỔ` | `THI DƯ ĐỒ PHỔ` | 1 |
| `object` | `TÂN KHÍ TẠT` | `TÂN KHÍ TẬT` | 1 |
| `object` | `NGÔN CHỈ THỈ TẬP` | `NGÔN CHÍ THI TẬP` | 1 |
| `object` | `NGUYEN HUY OANH` | `NGUYỄN HUY OÁNH` | 1 |
| `object` | `NGUYEN HUY VINH` | `NGUYỄN HUY VINH` | 1 |
| `object` | `THAC DINH DI CAO` | `THẠC ĐÌNH DI CAO` | 1 |
| `object` | `ĐIỂU THƠ` | `ĐIỀU THƠ` | 1 |
| `object` | `HOA THIỀU NGÂM LỤC` | `HOA THIỂU NGÂM LỤC` | 1 |
| `object` | `CHU ĐOÀN TRÍ` | `CHU DOÃN TRÍ` | 1 |
| `object` | `HƯỢNG CHU DI` | `HUỐNG CHU DI` | 1 |
| `object` | `TRƯƠNG VIỄM` | `TRƯƠNG VIÊM` | 1 |
| `object` | `THIỆN UYÊN TẬP ANH` | `THIỀN UYẾN TẬP ANH` | 1 |
| `object` | `THIỀN UYỂN TẬP ANH` | `THIỀN UYẾN TẬP ANH` | 1 |
| `object` | `PHÙNG KHÁC KHOAN` | `PHÙNG KHẮC KHOAN` | 1 |
| `object` | `NGUYỄN DỮ` | `NGUYỄN DU` | 1 |
| `object` | `HÒA TRÌNH NGẪU BÚT LỤC` | `HOA TRÌNH NGẪU BÚT LỤC` | 1 |
| `object` | `NGUYỄN THANH TÙNG` | `NGUYEN THANH TUNG` | 1 |
| `object` | `NGUYỄN NGỌC THIỂM` | `NGUYỄN NGỌC THIỀM` | 1 |
| `object` | `CHỈNH PHU KÍ HOÀN` | `CHINH PHU KÍ HOÀN` | 1 |
| `object` | `CHINH PHU GỬI VỀ` | `CHINH PHU GÙI VỀ` | 1 |
| `object` | `TRƯƠNG PHÒNG` | `TRƯỜNG PHÒNG` | 1 |
| `object` | `TRÚNG DƯƠNG VÔ THI KÍ` | `TRÙNG DƯƠNG VÔ THI KÍ` | 1 |
| `object` | `NGÔ KÍNH SỘ` | `NGÔ KÍNH SƠ` | 1 |
| `object` | `TÀM PHƯƠNG NHÃ TẬP` | `TẦM PHƯƠNG NHÃ TẬP` | 1 |
| `object` | `PHẠM NGUYÉN DU` | `PHẠM NGUYỄN DU` | 1 |
| `object` | `MINH QUYÊN THỈ TẬP` | `MINH QUYÊN THI TẬP` | 1 |
| `object` | `TẠ HIÊN TIÊN SÌNH` | `TẠ HIÊN TIÊN SINH` | 1 |
| `object` | `DIỆU LIỆN TẬP` | `DIỆU LIÊN TẬP` | 1 |
| `object` | `TÌNH YẾU` | `TÌNH YÊU` | 1 |
| `object` | `THẾ KỈ XIX` | `THẾ KÌ XIX` | 1 |
| `object` | `VIỆT NAM KÌ PHỪNG SỰ LỤC` | `VIỆT NAM KÌ PHÙNG SỰ LỤC` | 1 |
| `object` | `THỜI ĐẠI NGUYÊN` | `THỜI ĐẠI NGUYỄN` | 1 |
| `object` | `NHỚ NHUNG` | `NHỚ NHƯNG` | 1 |
| `object` | `PHAN THẠNH GIẢN` | `PHAN THANH GIẢN` | 1 |
| `object` | `TỪ TUYẾN` | `TỪ TUYỂN` | 1 |
| `domain` | `TỪ TUYỂN` | `TỪ TUYẾN` | 1 |
| `object` | `TRẦN THÁI TỔNG` | `TRẦN THÁI TÔNG` | 1 |
| `object` | `NIẾT BẢN` | `NIẾT BÀN` | 1 |
| `object` | `SẮC TƯƠNG` | `SẮC TƯỚNG` | 1 |
| `object` | `KINH PHẬT` | `KINH PHẠT` | 1 |
| `object` | `THIÊN ĐỊNH` | `THIỀN ĐỊNH` | 1 |
| `object` | `KHÔNG TỬ` | `KHỔNG-TỬ` | 1 |
| `object` | `ĐỖ VĂN HÝ` | `ĐỖ VĂN HỶ` | 1 |
| `object` | `THUẬN THIÊN` | `THUẬN THIEN` | 1 |
| `object` | `TRẦN CÀNH` | `TRẦN CẢNH` | 1 |
| `object` | `BÁCH TRƯỢNG` | `BÁCH TRƯƠNG` | 1 |
| `object` | `NGUYỄN ĐỨC VÂN` | `NGUYỄN ĐỨC VĂN` | 1 |
| `object` | `THỬ THỜI VÔ THƯỜNG KỆ` | `THỬ THỜI VÔ THƯƠNG KỆ` | 1 |
| `object` | `ĐÀI GIÁC` | `ĐẠI GIÁC` | 1 |
| `object` | `THỪ THỜI VÔ THƯỜNG KỆ` | `THỬ THỜI VÔ THƯƠNG KỆ` | 1 |
| `object` | `ĐỖ VĂN HỸ` | `ĐỖ VĂN HỶ` | 1 |
| `object` | `TRÚC LÂM` | `TRỤC LÂM` | 1 |
| `object` | `PHÉP TRỊ DÂN KHOAN VÃ MÃNH` | `PHÉP TRỊ DÂN KHOAN VÀ MÃNH` | 1 |
| `object` | `VĂN HÓC TRUNG QUỐC` | `VĂN HỌC TRUNG QUỐC` | 1 |
| `object` | `TRÀN CẢNH` | `TRẦN CẢNH` | 1 |
| `object` | `THIỆN TÔNG` | `THIỀN TÔNG` | 1 |
| `object` | `KHÁO ĐỊNH` | `KHẢO ĐÌNH` | 1 |
| `object` | `TAM MUỘI` | `TAM MUỐI` | 1 |
| `object` | `NGÔI THIỀN` | `NGỒI THIÊN` | 1 |
| `object` | `TRƯỜNG PHÓNG` | `TRƯỜNG PHÒNG` | 1 |
| `object` | `THIẾN SƯ` | `THIỀN SƯ` | 1 |
| `object` | `THIÊN TÔNG` | `THIỀN TÔNG` | 1 |
| `object` | `ĐÔNG HÁN` | `ĐỒNG HÀN` | 1 |
| `object` | `HÀ VĂN TÁN` | `HÀ VĂN TẤN` | 1 |
| `object` | `HÀ VĂN TĂN` | `HÀ VĂN TẤN` | 1 |
| `object` | `PHẠM THỊ TÂM` | `PHẠM THỊ TÀM` | 1 |
| `object` | `NGŨ THỨC` | `NGỮ THỤC` | 1 |
| `object` | `TƯỆ TRUNG THƯỢNG SĨ` | `TUỆ TRUNG THƯỢNG SĨ` | 1 |
| `object` | `TƯ TƯỞNG THIÊN HỌC` | `TƯ TƯỞNG THIỀN HỌC` | 1 |
| `object` | `ĐỊCH NGHĨA` | `DỊCH NGHĨA` | 1 |
| `object` | `NGÔ TẤT TỔ` | `NGÔ TẤT TỐ` | 1 |
| `object` | `ĐỊCH THƠ` | `DỊCH THƠ` | 1 |
| `object` | `CÔNG CHÚA PHỤNG DƯONG` | `CÔNG CHÚA PHỤNG DƯƠNG` | 1 |
| `object` | `TRUYỀN THỐNG` | `TRUYỀN THÔNG` | 1 |
| `object` | `TRẦN NHẬN TÔNG` | `TRẦN NHÂN TÔNG` | 1 |
| `object` | `NGÔ TẬT TỐ` | `NGÔ TẤT TỐ` | 1 |
| `object` | `TRUYỆN THUYẾT` | `TRUYỀN THUYẾT` | 1 |
| `object` | `TRẦN NHÂN TỔNG` | `TRẦN NHÂN TÔNG` | 1 |
| `object` | `ĐÀO DUY ẢNH` | `ĐÀO DUY ANH` | 1 |
| `object` | `TRẦN THÁI TONG` | `TRẦN THÁI TÔNG` | 1 |
| `object` | `TỘI PHÚC` | `TÔI PHỤC` | 1 |
| `object` | `TRẦN QUỐC TUẦN` | `TRẦN QUỐC TUẤN` | 1 |
| `object` | `ĐÔNG-SƠN` | `ĐỘNG SƠN` | 1 |
| `object` | `KHAO ĐÍNH` | `KHẢO ĐÌNH` | 1 |
| `object` | `PHỤC ĐIỀN` | `PHÚC ĐIỀN` | 1 |
| `object` | `TRẦN_NHẬN_TÔNG` | `TRẦN NHÂN TÔNG` | 1 |
| `object` | `VÔ NHÍ THƯỢNG NHÂN` | `VÔ NHỊ THƯỢNG NHÂN` | 1 |
| `object` | `ĐÀO PHÁT` | `ĐẠO PHẬT` | 1 |
| `object` | `TÂM MUỘI` | `TAM MUỐI` | 1 |
| `object` | `THẬP ĐỊA` | `THÁP DỊA` | 1 |
| `object` | `ĐỒNG SƠN` | `ĐỘNG SƠN` | 1 |
| `object` | `ĐOÀN NHỮ HẢI` | `ĐOÀN NHỮ HÀI` | 1 |
| `object` | `HÓA CHÂU` | `HOA CHÂU` | 1 |
| `object` | `THIỆN ĐỊA` | `THIÊN ĐỊA` | 1 |
| `object` | `TRƯƠNG HÀN SIÊU` | `TRƯƠNG HÁN SIÊU` | 1 |
| `object` | `TRẦN QUANG TRIỆU` | `TRẦN QUANG TRIỀU` | 1 |
| `object` | `PHẠM TÙ CHÂU` | `PHẠM TỨ CHÂU` | 1 |
| `object` | `PHẠM TỪ CHÂU` | `PHẠM TỨ CHÂU` | 1 |
| `object` | `NGUYỄN SƯỢNG` | `NGUYỄN SƯỜNG` | 1 |
| `object` | `TRƯNG QUỐC` | `TRUNG QUỐC` | 1 |
| `object` | `LÝ ĐẠO TÀI` | `LÝ ĐẠO TÁI` | 1 |
| `object` | `NGHIÊU THUÂN` | `NGHIÊU THUẨN` | 1 |
| `object` | `ĐÌNH VĂN CHẤP` | `ĐINH VĂN CHẤP` | 1 |
| `object` | `THIẾU LĂNG` | `THIỆU LĂNG` | 1 |
| `object` | `NGUYỄN VĂN LÃNG` | `NGUYỄN VĂN LẮNG` | 1 |
| `object` | `MẠC ĐỈNH CHI` | `MẠC ĐÌNH CHỈ` | 1 |
| `object` | `BẰNG THANH` | `BĂNG THANH` | 1 |
| `domain` | `ĐỊA DANH LỊCH SỬ` | `ĐỊA ĐÁNH LỊCH SỬ` | 1 |
| `domain` | `NIỆM PHẢT` | `NIỆM PHẬT` | 1 |
| `domain` | `VĂN HÓA TRUNG ĐẠI` | `VĂN HOÁ TRUNG ĐẠI` | 1 |
| `domain` | `TRANG THÁI TƯ TƯỞNG` | `TRẠNG THÁI TƯ TƯỞNG` | 1 |
| `domain` | `NHÀ TRAN` | `NHÀ TRẦN` | 1 |
| `domain` | `VĂN BẢN CỔ ĐIỆN` | `VĂN BẢN CỔ ĐIỂN` | 1 |
| `domain` | `TRẦN QUỐC TUẦN` | `TRẦN QUỐC TUẤN` | 1 |
| `domain` | `TƯ TƯỞNG THIỆN` | `TƯ TƯỞNG THIỀN` | 1 |
| `domain` | `TƯ TƯỞNG PHẬT THİỀN` | `TƯ TƯỞNG PHẬT–THIỀN` | 1 |
| `domain` | `ĐỊA DANH TRUNG QUỐC` | `ĐỊA ĐÁNH TRUNG QUỐC` | 1 |
| `domain` | `VĂN HỌC THỜI KỲ LÝ–TRẦN` | `VĂN HỌC THỜI KY LÝ–TRẦN` | 1 |
| `domain` | `VĂN THƯ TRUNG ĐẠI` | `VĂN THỦ TRUNG ĐẠI` | 1 |

- **Cycles Prevented tổng cộng:** `75` cạnh ngược bị chặn (`12` cặp `(parent, child)` duy nhất). Top 10 cặp bị chặn nhiều nhất:

| Parent (Blocked) | Child | Count | Sample Object Tags |
|---|---|---:|---|
| `THỂ LOẠI TỪ TRUNG ĐẠI` | `TỪ TRUNG ĐẠI` | 24 | TIẾT VĂN NGỘ, VỰC NGOẠI TỪ TUYỂN, TỪ TẬP |
| `TƯ TƯỞNG NHO–PHẬT–THIỀN` | `THƠ VĂN LÝ–TRẦN` | 12 | QUÁN TÂM, BỆNH, VỌNG NIỆM |
| `TƯ TƯỞNG NHO–PHẬT–THIỀN` | `VĂN HỌC THỜI TRUNG ĐẠI` | 11 | CHIA BUÔN, VUI TRƯỚC, LO TRƯỚC |
| `THỂ LOẠI TỪ TRUNG ĐẠI` | `THƠ VĂN LÝ–TRẦN` | 10 | TRƯƠNG CHÍ HOÀ, NIÊN ĐẠI, THUYỀN KHẮN |
| `THỂ LOẠI TỪ TRUNG ĐẠI` | `VĂN HỌC TRUNG ĐẠI` | 9 | BÀ HỎA, ĐÀO-HOA TIÊN, TỪ VĂN HỌC |
| `VĂN BẢN TRUNG ĐẠI` | `THỂ LOẠI TỪ TRUNG ĐẠI` | 3 | SAO ĐẨU SAO BÍCH, RẮN, VOI |
| `THƠ VĂN LÝ–TRẦN` | `VĂN HỌC TRUNG ĐẠI` | 1 | ĐÀO-HOA Ô |
| `THỂ LOẠI TỪ` | `TỪ TRUNG ĐẠI` | 1 | THI VĂN TẠP TẬP |
| `THƠ VĂN TRUNG ĐẠI` | `THỂ LOẠI TỪ TRUNG ĐẠI` | 1 | THIỆU THU |
| `THƠ VĂN LÝ–TRẦN` | `TƯ TƯỞNG PHẬT–THIỀN` | 1 | TRÚC THIÊN |

## 4. Top Hub Domains & Độ dài Tóm tắt (`tagrag_v3`)

- **Summary word count (3,637 nodes):** mean `152.6415` words (median `151.0`, min/max `109`–`273`, p10/p90 `135.0`–`172.0`).
- **Top 5 L1/L2 Out-Degree Hubs (excl. Root):** `THỂ LOẠI TỪ TRUNG ĐẠI` (L1, out=379), `TƯ TƯỞNG NHO–PHẬT–THIỀN` (L1, out=290), `THƠ VĂN LÝ–TRẦN` (L1, out=279), `TƯ TƯỞNG PHẬT–THIỀN` (L1, out=111), `TƯ TƯỞNG PHẬT` (L1, out=77)
- **Top 5 Object-Rich Domains:** `THỂ LOẠI TỪ TRUNG ĐẠI` (L1, |Vo|=120), `NGHỆ THUẬT TỪ ĐIỆU VÀ CÁCH LUẬT` (L2, |Vo|=25), `THỂ LOẠI TỪ THỜI TRUNG ĐẠI` (L2, |Vo|=25), `THỂ LOẠI TỪ VIỆT NAM THỜI TRUNG ĐẠI` (L1, |Vo|=13), `TƯ TƯỞNG THIỀN` (L1, |Vo|=13)

## 5. Minh họa Subgraph Tiêu biểu (`tagrag_v3`)

Xem thêm sơ đồ vector tại `outputs/graph/dag_sample.svg`.

```mermaid
flowchart TD
    n0["L0: VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI"]
    n1["L1: TƯ TƯỞNG NHO–PHẬT–THIỀN"]
    n2["L2: THỂ LOẠI TỪ THỜI TRUNG ĐẠI"]
    n3["L3: DỊ-NGHỊ TRONG VĂN HỌC THỜI TRUNG ĐẠI"]
    n4["Vo: DỊ-NGHỊ"]
    n5["L2: CHỦ ĐỀ VĂN HỌC"]
    n6["L3: CUỘC SỐNG"]
    n7["Vo: CUỘC SỐNG"]
    n8["L1: THƠ VĂN LÝ–TRẦN"]
    n9["L2: BÀI THƠ"]
    n10["L3: BẾN ĐÔ SÔNG LƯƠNG"]
    n11["Vo: BẾN ĐÔ SÔNG LƯƠNG"]
    n12["L1: THỂ LOẠI TỪ TRUNG ĐẠI"]
    n13["L2: TỪ VĂN HỌC TRUNG ĐẠI"]
    n14["L3: Ý NGHĨA VÀ SỬ DỤNG TỪ"]
    n15["Vo: LỤC ĐỊA"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n1 --> n5
    n5 --> n6
    n6 --> n7
    n0 --> n8
    n8 --> n2
    n8 --> n9
    n9 --> n10
    n10 --> n11
    n0 --> n12
    n12 --> n9
    n12 --> n13
    n13 --> n14
    n14 --> n15
```
