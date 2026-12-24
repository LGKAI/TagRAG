# TagRAG Knowledge Graph Structural & Semantic Analysis

## 1. Quy mô Đồ thị, Tính hợp lệ DAG và Tái sử dụng Tăng dần (v1 → v2 → v3)

| Snapshot | Chunks | $|V_o|$ | $|E_o|$ | $|V_d|$ | $|E_d|$ | L0 / L1 / L2 / L3 | Valid DAG | Multi-parent Nodes | Elapsed (s) | LLM Calls | Reuse Rate |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `tagrag_v1` | 63 (+63) | 362 | 378 | 543 | 579 | 1 / 99 / 283 / 160 | YES | 27 (5.0%) | 1,417.1 | 968 | — |
| `tagrag_v2` | 281 (+218) | 1,454 | 1,580 | 1,942 | 2,085 | 1 / 288 / 1083 / 570 | YES | 96 (5.0%) | 4,601.1 | 2,887 | 454/543 (83.6%) |
| `tagrag_v3` | 746 (+465) | 3,575 | 4,187 | 4,675 | 5,066 | 1 / 574 / 2641 / 1459 | YES | 241 (5.2%) | 9,525.0 | 5,855 | 1674/1942 (86.2%) |

## 2. Đánh giá Kế thừa Ngữ nghĩa (Semantic Inheritance Cosine Similarity — `BAAI/bge-m3`, `tagrag_v3`)

| Cặp quan hệ / Tầng | Số lượng | Mean Cosine | Std | Median | P10 | P90 |
|---|---:|---:|---:|---:|---:|---:|
| Edge `L0->L1` | 574 | **0.8913** | 0.0427 | 0.8986 | 0.8448 | 0.9314 |
| Edge `L1->L1` | 214 | **0.8776** | 0.0563 | 0.8834 | 0.7976 | 0.9455 |
| Edge `L1->L2` | 2,771 | **0.8140** | 0.0790 | 0.8163 | 0.7112 | 0.9164 |
| Edge `L1->L3` | 81 | **0.7451** | 0.0628 | 0.7501 | 0.6586 | 0.8195 |
| Edge `L2->L1` | 4 | **0.7940** | 0.0398 | 0.7866 | 0.7511 | 0.8093 |
| Edge `L2->L2` | 40 | **0.7782** | 0.0743 | 0.7950 | 0.6584 | 0.8624 |
| Edge `L2->L3` | 1,382 | **0.7629** | 0.0699 | 0.7660 | 0.6708 | 0.8497 |
| **All Parent→Child Edges** | 5,066 | **0.8101** | 0.0826 | 0.8129 | 0.7016 | 0.9162 |
| Random Non-Edge Baseline (`seed=42`) | 2,000 | 0.6368 | 0.0974 | 0.6309 | 0.5137 | 0.7686 |

> **Chênh lệch Kế thừa Ngữ nghĩa (All Edges − Random Baseline):** `+0.1733` cosine similarity.

### Độ tương đồng từ Gốc L0 xuống các tầng sâu (`root_to_layer`)

| Khoảng cách từ Root | Số Domain | Mean Cosine | Median |
|---|---:|---:|---:|
| `L0->L1` | 574 | 0.8913 | 0.8986 |
| `L0->L2` | 2,641 | 0.7335 | 0.7319 |
| `L0->L3` | 1,459 | 0.6315 | 0.6340 |

## 3. Kiểm toán OCR-Aware Merging & Cycle Prevention (`tagrag_v3`)

- **OCR Merges tổng cộng:** `387` sự kiện (`207` quy tắc duy nhất) — theo loại: `{'object': 268, 'domain': 119}`, theo nhóm: `{'format_punctuation_only': 51, 'diacritic_or_tone_diff': 336}`.
- **Quy tắc khác biệt dấu thanh / chính tả (`diacritic_or_tone_diff`):** `178` quy tắc duy nhất:

| Kind | From (Merged Variant) | To (Canonical) | Count |
|---|---|---|---:|
| `domain` | `LỊCH SỬ THỜI TRUNG ĐẠI` | `LỊCH SỬ THỜI TRƯNG ĐẠI` | 33 |
| `domain` | `NHÂN VẬT LỊCH SỬ THỜI TRUNG ĐẠI` | `NHÂN VẬT LỊCH SỬ THỜI TRƯNG ĐẠI` | 27 |
| `object` | `TRẦN ANH TÔNG` | `TRẦN ẢNH TÔNG` | 10 |
| `object` | `PHẠM TÚ CHÂU` | `PHẠM TỨ CHÂU` | 9 |
| `domain` | `NHÂN VẬT VĂN HỌC TRUNG ĐẠI` | `NHÂN VẬT VĂN HÓC TRUNG ĐẠI` | 8 |
| `object` | `CHỦ THÍCH` | `CHÚ THÍCH` | 8 |
| `object` | `PHẬT PHÁP` | `PHÁT PHÁP` | 8 |
| `object` | `TÌNH YÊU` | `TÌNH YẾU` | 7 |
| `object` | `PHÉP TRỊ DÂN KHOAN VÃ MÃNH` | `PHÉP TRỊ DÂN KHOAN VÀ MÃNH` | 6 |
| `object` | `ĐỖ VĂN HỶ` | `ĐỖ VĂN HỲ` | 6 |
| `object` | `TRẦN NHÀN TÔNG` | `TRẦN NHÂN TÔNG` | 6 |
| `domain` | `ĐIỆU TỪ TRUNG ĐẠI` | `DIỄU TỪ TRUNG ĐẠI` | 5 |
| `domain` | `ĐỊA ĐÁNH TRONG VĂN BẢN` | `ĐỊA DANH TRONG VĂN BẢN` | 4 |
| `domain` | `THƠ THỜI ĐẠI LÝ–TRẦN` | `THƠ THƠI ĐẠI LÝ–TRẦN` | 3 |
| `object` | `TRẦN THẢI TÔNG` | `TRẦN THÁI TÔNG` | 3 |
| `object` | `KHẢO ĐÌNH` | `KHẢO ĐÍNH` | 3 |
| `object` | `TRẦN THÀNH TÔNG` | `TRẦN THÁNH TÔNG` | 3 |
| `object` | `CÔNG CHÚA` | `CÔNG CHƯA` | 3 |
| `domain` | `NHÀ TRAN` | `NHÀ TRẦN` | 3 |
| `object` | `PHẠM TRỌNG YÊM` | `PHẠM-TRỌNG-YÉM` | 2 |
| `object` | `NGUYỄN DỮ` | `NGUYỄN DU` | 2 |
| `object` | `THẦN TƯỢNG` | `THẦN TƯỞNG` | 2 |
| `object` | `VỌNG GIANG NAM` | `VỢNG GIANG NAM` | 2 |
| `object` | `ĐIỀU MÃN ĐÌNH PHƯƠNG` | `ĐIỆU MÃN ĐÌNH PHƯƠNG` | 2 |
| `object` | `ĐẠO THIỆN` | `ĐẠO THIỀN` | 2 |
| `object` | `TRIỆU CHÂU` | `TRỊỆU CHÂU` | 2 |
| `object` | `NGUYỄN ĐỨC VÂN` | `NGUYỄN ĐỨC VĂN` | 2 |
| `object` | `ĐỊA NGỤC` | `ĐỊA NGỰC` | 2 |
| `object` | `TƯ TƯỞNG ĐẠO PHÁT` | `TƯ TƯỞNG ĐẠO PHẬT` | 2 |
| `object` | `TRÀN TUNG` | `TRẦN TUNG` | 2 |
| `object` | `TRỊ THỨC` | `TRÍ THỨC` | 2 |
| `object` | `TRẦN QUỐC TUẦN` | `TRẦN QUỐC TUẤN` | 2 |
| `object` | `GIÁC MÔNG THÁT` | `GIẶC MÔNG THÁT` | 2 |
| `object` | `CÂU HỮU CÂU VÔ` | `CẦU HỮU CẦU VÔ` | 2 |
| `object` | `TRẦN CÀNH` | `TRẦN CẢNH` | 2 |
| `object` | `ĐÔNG-SƠN` | `ĐỘNG SƠN` | 2 |
| `object` | `ĐÀO TIỀM` | `ĐÀO TIÊM` | 2 |
| `domain` | `THƠ THỜI LÝ–TRẦN` | `THƠ THƠI LÝ–TRẦN` | 2 |
| `domain` | `THƠ CỔ ĐIỂN` | `THƠ CỔ ĐIỆN` | 2 |
| `domain` | `VĂN BẢN CỔ ĐIỂN` | `VĂN BẢN CỔ ĐIỆN` | 2 |
| `domain` | `CÔNG CHÚA` | `CÔNG CHƯA` | 2 |
| `object` | `TIỂU-DÂN` | `TIỂU-DẪN` | 1 |
| `object` | `LAN ĐÌNH` | `LÂN ĐÌNH` | 1 |
| `object` | `LAN-ĐÌNH` | `LÂN ĐÌNH` | 1 |
| `object` | `TRƯỜNG HỌ TƯỌNG` | `TRƯỜNG HỌ TƯỞNG` | 1 |
| `object` | `NHA CHÁY` | `NHÀ CHÁY` | 1 |
| `object` | `PHÙ KIẾN` | `PHÙ KIÊN` | 1 |
| `object` | `HOA GIAN TẬP` | `HOA GIÁN TẬP` | 1 |
| `object` | `PHÁI TỪ HÀO PHÓNG` | `PHÁI TỪ HÀO PHONG` | 1 |
| `object` | `TÂN KHÍ TẠT` | `TÂN KHÍ TẬT` | 1 |
| `object` | `KHÂM ĐỊNH TỪ PHỔ` | `KHÁM ĐỊNH TỪ PHỔ` | 1 |
| `object` | `THA NGÃ THIÊN HOÀNG` | `THA NGA THIÊN HOÀNG` | 1 |
| `object` | `PHÁI HÀO PHÓNG` | `PHÁI HÀO PHONG` | 1 |
| `object` | `TRUYỆN KÌ TÂN PHẢ` | `TRUYỀN KÌ TÂN PHẢ` | 1 |
| `object` | `HOA VIÊN KI NGỘ TẬP` | `HÒA VIÊN KÌ NGỘ TẬP` | 1 |
| `object` | `THẠC ĐÌNH DI CẢO` | `THẠC ĐÌNH DI CAO` | 1 |
| `object` | `MINH QUYÊN THỈ TẬP` | `MINH QUYÊN THI TẬP` | 1 |
| `object` | `QUAN ĐỒNG HẢI` | `QUAN ĐÔNG HẢI` | 1 |
| `object` | `NGUYÊN HOÀNG TRUNG` | `NGUYỄN HOÀNG TRUNG` | 1 |
| `object` | `TẬP CHÍ NGHIÊN CỨU VĂN HỌC` | `TẠP CHÍ NGHIÊN CỨU VĂN HỌC` | 1 |
| `object` | `TẬP CHÍ HÁN NÔM` | `TẠP CHÍ HÁN NÔM` | 1 |
| `object` | `LƯƠNG NHƯ HỘC` | `LƯƠNG NHỮ HỘC` | 1 |
| `object` | `NHÀ NGUYỄN` | `NHÀ NGUYÊN` | 1 |
| `object` | `THIỀN UYẾN TẬP ANH` | `THIỀN UYỂN TẬP ANH` | 1 |
| `object` | `THIỆN UYẾN TẬP ANH` | `THIỀN UYỂN TẬP ANH` | 1 |
| `object` | `NGUYỄN NGỌC THIỂM` | `NGUYỄN NGỌC THIỀM` | 1 |
| `object` | `CHINH PHU GỬI VỀ` | `CHINH PHU GÙI VỀ` | 1 |
| `object` | `ĐIÊU YẾT KIM MÔN` | `ĐIỀU YẾT KIM MÔN` | 1 |
| `object` | `HOA VIÊN KÌ NGỘ TẬP` | `HÒA VIÊN KÌ NGỘ TẬP` | 1 |
| `object` | `ĐIỆU YẾT KIM MÔN` | `ĐIỀU YẾT KIM MÔN` | 1 |
| `object` | `THIỆN THU TUẾ` | `THIÊN THU TUẾ` | 1 |
| `object` | `ĐIỀU TÂY GIANG NGUYỆT` | `ĐIỆU TÂY GIANG NGUYỆT` | 1 |
| `object` | `ĐẰNG VƯƠNG` | `ĐĂNG VƯƠNG` | 1 |
| `object` | `TRUNG HOÀ` | `TRUNG HOA` | 1 |
| `object` | `ĐIỀU ĐÀO NGUYÊN ỨC CỐ NHÂN` | `ĐIỆU ĐÀO NGUYÊN ỨC CỐ NHÂN` | 1 |
| `object` | `ĐIỀU NAM CA TỬ` | `ĐIỆU NAM CA TỬ` | 1 |
| `object` | `LÝ VĂN PHỨC` | `LÝ VĂN PHÚC` | 1 |
| `object` | `THỈ VĂN TẠP TẬP` | `THI VĂN TẠP TẬP` | 1 |
| `object` | `HỨA HỮU PHU` | `HỨA HỮU PHƯ` | 1 |
| `object` | `NGUYÊN THỨ SƠN` | `NGƯYÊN THỨ SƠN` | 1 |
| `object` | `THỦY NHẠC THUYẾT` | `THUỶ NHẠC THUYẾT` | 1 |
| `object` | `TỪ LẠM CHÍNH VẬN` | `TỪ LÂM CHỈNH VẬN` | 1 |
| `domain` | `NHÀ TỐNG` | `NHÀ TÔNG` | 1 |
| `domain` | `ĐIỀU TỪ TRUNG ĐẠI` | `DIỄU TỪ TRUNG ĐẠI` | 1 |
| `domain` | `ĐỊA ĐÁNH` | `ĐỊA DANH` | 1 |
| `domain` | `ĐỊA DANH VĂN HỌC` | `ĐỊA ĐÁNH VĂN HỌC` | 1 |
| `domain` | `TÁC GIẢ THỜI NGUYỄN` | `TÁC GIẢ THỜI NGUYÊN` | 1 |
| `object` | `NIẾT-BẢN` | `NIẾT BÀN` | 1 |
| `object` | `VÔ TƯƠNG` | `VÔ TƯỚNG` | 1 |
| `object` | `THẦN TƯƠNG` | `THẦN TƯỞNG` | 1 |
| `object` | `NIẾM NHÓM` | `NIỆM NHÓM` | 1 |
| `object` | `ĐỊCH NGHĨA` | `DỊCH NGHĨA` | 1 |
| `object` | `THIÊN SƯ` | `THIỀN SƯ` | 1 |
| `object` | `THIÊN HÀ` | `THIÊN-HẠ` | 1 |
| `object` | `ĐỨC THẾ TÔN` | `ĐỨC THỂ TÒN` | 1 |
| `object` | `CẦY ĐỒ ĐÂY KHO` | `CÂY ĐỒ ĐÂY KHO` | 1 |
| `object` | `TRẦN CÀNG` | `TRẦN CẢNG` | 1 |
| `object` | `BÁCH TRƯỢNG` | `BÁCH TRƯƠNG` | 1 |
| `object` | `TRÍỆU CHÂU` | `TRỊỆU CHÂU` | 1 |
| `object` | `PHẬT TẬT` | `PHẬT TÁT` | 1 |
| `object` | `KHẢO ĐỈNH` | `KHẢO ĐÍNH` | 1 |
| `object` | `NGHIỆP BÁO` | `NGHIỆP BẢO` | 1 |
| `object` | `CÔN LƯÂN` | `CÔN-LUÂN` | 1 |
| `object` | `VÔNG NIỆM` | `VỌNG NIỆM` | 1 |
| `object` | `QUỸ VƯƠNG` | `QUỶ VƯƠNG` | 1 |
| `object` | `ĐỊCH THƠ` | `DỊCH THƠ` | 1 |
| `object` | `NHẪN NHỤC` | `NHÃN NHỤC` | 1 |
| `object` | `NAM TUỀN` | `NAM TUÊN` | 1 |
| `object` | `PHỊN NĂO` | `PHỊN NĀO` | 1 |
| `object` | `THỦY LẠO` | `THỦY LAO` | 1 |
| `object` | `TRÀN CẢNH` | `TRẦN CẢNH` | 1 |
| `object` | `TRẦN THÁNH TÒNG` | `TRẦN THÁNH TÔNG` | 1 |
| `object` | `NGUYỆN HÀNH` | `NGUYỄN HÀNH` | 1 |
| `object` | `ĐIỀU-NGƯ` | `ĐIỀU NGỰ` | 1 |
| `object` | `TRẦN HOANG` | `TRẦN HOÀNG` | 1 |
| `object` | `TRÀN NHÃN TÔNG` | `TRẦN NHÂN TÔNG` | 1 |
| `object` | `TRẦN THÁNH TỎNG` | `TRẦN THÁNH TÔNG` | 1 |
| `object` | `THIÊN HỌC` | `THIỀN HỌC` | 1 |
| `object` | `TÔNG MIỆU` | `TÔNG MIỄU` | 1 |
| `object` | `CÔNG CHÚA PHỤNG DƯƠNG` | `CÔNG CHÚA PHÚNG DƯƠNG` | 1 |
| `object` | `TRẦN NHAN TÔNG` | `TRẦN NHÂN TÔNG` | 1 |
| `object` | `TRẦN THÁI TỔNG` | `TRẦN THÁI TÔNG` | 1 |
| `object` | `THẢO DƯƠNG` | `THẢO ĐƯỜNG` | 1 |
| `object` | `THƯƠNG SĨ` | `THƯỢNG SĨ` | 1 |
| `object` | `TỊNH TRÌ` | `TÌNH TRĨ` | 1 |
| `object` | `TRẦN THÁI TONG` | `TRẦN THÁI TÔNG` | 1 |
| `object` | `TRẦO-CHÂU` | `TRÀO-CHÂU` | 1 |
| `object` | `NGUYỄN SĨ CỐ` | `NGUYỄN SĨ CÓ` | 1 |
| `object` | `HÁN VŨ ĐẾ` | `HÀN VŨ ĐẾ` | 1 |
| `object` | `NHÀ NAM TỔNG` | `NHÀ NAM TỐNG` | 1 |
| `object` | `TRẦN ÁNH TÔNG` | `TRẦN ẢNH TÔNG` | 1 |
| `object` | `BUÍ TÔNG HOÀN` | `BÙI TÒNG HOÀN` | 1 |
| `object` | `QUA AN-LONG` | `QUÁ AN-LONG` | 1 |
| `object` | `TRƯỞNG CÔNG CHÚC THIÊN CHÀN` | `TRƯỞNG CÔNG CHÚC THIÊN CHÂN` | 1 |
| `object` | `ĐÀO GIÁO` | `ĐẠO GIÁO` | 1 |
| `object` | `BIA CHÙA` | `BIA CHÚA` | 1 |
| `object` | `TRƯỜNG-TẢN` | `TRƯỜNG-TÀN` | 1 |
| `object` | `PHÚC ĐIỀN` | `PHỤC ĐIỀN` | 1 |
| `object` | `TRƯỜNG-TÁN` | `TRƯỜNG-TÀN` | 1 |
| `object` | `TRÚC LẦM` | `TRÚC LÂM` | 1 |
| `object` | `TRẦN TỤNG` | `TRẦN TUNG` | 1 |
| `object` | `TĨNH GIỚI` | `TỊNH GIỚI` | 1 |
| `object` | `TÁM NGHIỆP` | `TAM NGHIỆP` | 1 |
| `object` | `TĂNG VÂN` | `TĂNG VẤN` | 1 |
| `object` | `PHẬT TÔN` | `PHẬT TỐN` | 1 |
| `object` | `HUYỆN QUANG` | `HUYỀN QUANG` | 1 |
| `object` | `ĐỒNG SƠN` | `ĐỘNG SƠN` | 1 |
| `object` | `HOÀNG XUÂN HÂN` | `HOÀNG XUẢN HẶN` | 1 |
| `object` | `ĐỘC GIÁO` | `ĐỘC GIẢO` | 1 |
| `object` | `HOÀNG XUÂN HÃN` | `HOÀNG XUẢN HẶN` | 1 |
| `object` | `TRƯNG DƯƠNG` | `TRÙNG DƯƠNG` | 1 |
| `object` | `NGUYỄN ĐÚC VÂN` | `NGUYỄN ĐỨC VĂN` | 1 |
| `object` | `TRẦN THUYÊN` | `TRẦN THUYỀN` | 1 |
| `object` | `NGUYỄN SƯỢNG` | `NGUYỄN SƯỜNG` | 1 |
| `object` | `ĐẠO PHÁT` | `ĐẠO PHẬT` | 1 |
| `object` | `VIẾN CÔNG` | `VIỄN CÔNG` | 1 |
| `object` | `VIÊN CÔNG` | `VIỄN CÔNG` | 1 |
| `object` | `SÔNG BẠCH-ĐĂNG` | `SÔNG BẠCH ĐẰNG` | 1 |
| `object` | `PHÁP NHÃN` | `PHÁP NHÂN` | 1 |
| `object` | `TRẦN MINH TỘNG` | `TRẦN MINH TÔNG` | 1 |
| `object` | `PHẠM NGÔ` | `PHẠM NGỘ` | 1 |
| `object` | `THIỀN TỐN` | `THIỀN TÔN` | 1 |
| `object` | `MẠC ĐĨNH CHI` | `MẠC ĐÌNH CHỈ` | 1 |
| `object` | `MẠC ĐÌNH CHÍ` | `MẠC ĐÌNH CHỈ` | 1 |
| `object` | `MẠC ĐÌNH CHI` | `MẠC ĐÌNH CHỈ` | 1 |
| `domain` | `NIẾT BẢN` | `NIẾT BÀN` | 1 |
| `domain` | `THƯ TICH` | `THƯ TÍCH` | 1 |
| `domain` | `KHÁI NIỆM VÔ TƯỢNG` | `KHÁI NIỆM VÔ TƯỚNG` | 1 |
| `domain` | `ĐỊA ĐẠNH TRONG VĂN BẢN` | `ĐỊA DANH TRONG VĂN BẢN` | 1 |
| `domain` | `TƯ TƯỞNG NHO GIÁ` | `TƯ TƯỞNG NHO GIẢ` | 1 |
| `domain` | `NGƯỜI QUÂN TỬ` | `NGƯỜI QUÁN TỬ` | 1 |
| `domain` | `NHÀ NƯỚC VÀ CHÍNH TRỊ` | `NHÀ NƯỚC VÀ CHÍNH TRI` | 1 |
| `domain` | `THIÊN HỌC` | `THIỀN HỌC` | 1 |
| `domain` | `THƠ THƠI TRUNG ĐẠI` | `THƠ THỜI TRUNG ĐẠI` | 1 |
| `domain` | `ĐỊA ĐẠNH TRONG THƠ CA` | `ĐỊA ĐÁNH TRONG THƠ CA` | 1 |
| `domain` | `ĐỊA ĐẠNH LỊCH SỬ` | `ĐỊA ĐÁNH LỊCH SỬ` | 1 |
| `domain` | `TRẦN ANH TÔNG` | `TRẦN ẢNH TÔNG` | 1 |
| `domain` | `ĐỊA NHÂN VĂN HỌC` | `ĐỊA NHÃN VĂN HỌC` | 1 |

- **Cycles Prevented tổng cộng:** `90` cạnh ngược bị chặn (`13` cặp `(parent, child)` duy nhất). Top 10 cặp bị chặn nhiều nhất:

| Parent (Blocked) | Child | Count | Sample Object Tags |
|---|---|---:|---|
| `VĂN HỌC THỜI TRUNG ĐẠI` | `THƠ VĂN LÝ–TRẦN` | 33 | QUÊ MẦU, THẠCH-HÀO LẠI, NGƯỜI THẦN |
| `THỂ LOẠI TỪ TRUNG ĐẠI` | `THƠ VĂN LÝ–TRẦN` | 17 | THIÊN THU, TRƯNG-THU, ĐÊM KHUY |
| `THỂ LOẠI TỪ TRUNG ĐẠI` | `VĂN HỌC TRUNG ĐẠI` | 13 | LỜI NGƯỜI BẮT RẮN, CUNG QUẢNG HÀN, DÙNG ĐIỂN |
| `TƯ TƯỞNG NHO–PHẬT–THIỀN` | `THƠ VĂN LÝ–TRẦN` | 11 | NHÃN, THÂN THÁI, VƯỢT QUÁ VỌNG NIỆM |
| `VĂN HỌC THỜI TRUNG ĐẠI` | `TƯ TƯỞNG NHO–PHẬT–THIỀN` | 6 | QUÁC CHÂU, THUẾ MÁ, PHÉP THA TỘI |
| `VĂN BẢN TRUNG ĐẠI` | `THỂ LOẠI TỪ TRUNG ĐẠI` | 3 | BÁT ĐẦU, VỆ LƯNG, LÊ |
| `TƯ TƯỞNG NHO–PHẬT–THIỀN` | `VĂN HỌC TRUNG ĐẠI` | 1 | THẦY |
| `THỂ LOẠI THƠ TRUNG ĐẠI` | `THƠ VĂN LÝ–TRẦN` | 1 | ĐIỆU GIANG THÀNH MAI HOA DẪN |
| `THỂ LOẠI THƠ TRUYỀN THỐNG` | `THƠ VĂN LÝ–TRẦN` | 1 | NIỆM NÔ KIỀU |
| `THỂ LOẠI TỪ TRUNG ĐẠI` | `THỂ LOẠI VĂN HỌC TRUNG ĐẠI` | 1 | BỐN NÚI |

## 4. Top Hub Domains & Độ dài Tóm tắt (`tagrag_v3`)

- **Summary word count (4,675 nodes):** mean `153.4259` words (median `152.0`, min/max `108`–`280`, p10/p90 `135.0`–`173.0`).
- **Top 5 L1/L2 Out-Degree Hubs (excl. Root):** `THỂ LOẠI TỪ TRUNG ĐẠI` (L1, out=462), `TƯ TƯỞNG NHO–PHẬT–THIỀN` (L1, out=403), `THƠ VĂN LÝ–TRẦN` (L1, out=338), `TƯ TƯỞNG PHẬT–THIỀN` (L1, out=142), `VĂN HỌC THỜI TRUNG ĐẠI` (L1, out=101)
- **Top 5 Object-Rich Domains:** `THỂ LOẠI TỪ TRUNG ĐẠI` (L1, |Vo|=104), `THỂ LOẠI TỪ THỜI TRUNG ĐẠI` (L2, |Vo|=34), `TỪ TRUNG ĐẠI` (L2, |Vo|=27), `NGHỆ THUẬT TỪ ĐIỆU VÀ CÁCH LUẬT` (L2, |Vo|=24), `TÁC GIẢ TỪ TRUNG ĐẠI` (L1, |Vo|=21)

## 5. Minh họa Subgraph Tiêu biểu (`tagrag_v3`)

Xem thêm sơ đồ vector tại `outputs/graph/dag_sample.svg`.

```mermaid
flowchart TD
    n0["L0: VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI"]
    n1["L1: TƯ TƯỞNG NHO–PHẬT–THIỀN"]
    n2["L2: TỪ TRUNG ĐẠI"]
    n3["L3: CHÙM TỪ ĐIỆU TRUNG ĐẠI"]
    n4["Vo: ĐẠI ĐỒNG THỨ 4"]
    n5["L2: NHÂN VẬT TRONG THƠ VĂN"]
    n6["L3: NGƯỜI NÓI CHUYỆN TRONG TRẠNG THÁI"]
    n7["Vo: NAM TUYẾN"]
    n8["L1: THƠ VĂN LÝ–TRẦN"]
    n9["L2: THỂ LOẠI TỪ THỜI TRUNG ĐẠI"]
    n10["L3: CUNG ĐIỆP TRONG VĂN HỌC THỜI TRUNG ĐẠI"]
    n11["Vo: CUNG ĐIỆP"]
    n12["L1: THỂ LOẠI TỪ TRUNG ĐẠI"]
    n13["L2: TÁC PHẨM TỪ TRUNG ĐẠI"]
    n14["L3: CHÂU PHONG TẠP THẢO"]
    n15["Vo: CHÂU PHONG TẠP THẢO"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n1 --> n5
    n5 --> n6
    n6 --> n7
    n0 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
    n8 --> n2
    n0 --> n12
    n12 --> n2
    n12 --> n13
    n13 --> n14
    n14 --> n15
```
