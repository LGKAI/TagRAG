# Báo Cáo Rà Soát, Các Mục Đã Sửa & Checklist Cần Hoàn Thiện Trước Khi Nộp

- **Ngày rà soát:** 21/12/2026
- **Nhánh:** `main` (từ commit `780f53a`)
- **Trạng thái kiểm thử offline:** `python -B src/analyze_results.py` **PASS** (`84 questions, 9 methods, 7 pairs`) • `python -m unittest discover -s tests` **9/9 PASS**.
- **Yêu cầu chạy lại Kaggle:** **KHÔNG CẦN** (toàn bộ dữ liệu 9/9 phương pháp × 84 câu và 17 file phiếu chấm đã đóng băng và xác thực checksum).

---

## 1. Các mục đã sửa xong trong đợt rà soát này (Mức 2)

### 1.1. Sửa biểu đồ [coverage_cost.png](../outputs/analysis/coverage_cost.png) trong [analyze_results.py](../src/analyze_results.py)
- **Vấn đề cũ:** Cột 3 vẽ `Mean query latency (s)` khiến `LightRAG` (`39.1s/q`) trông nhanh nhất (nhanh hơn cả `TagRAG Full` `64.5s` và `Hybrid` `82.4s`), dễ gây hiểu nhầm ngược vì các runner có mức concurrency và số LLM calls/câu khác nhau (`LightRAG` chạy 2 calls/câu và mất tổng cộng `3,285s` wall-time). Ngoài ra `analyze_results.py` cũ chưa hỗ trợ phương pháp thứ 9 (`tagrag_hybrid`).
- **Đã sửa:**
  - Cập nhật `src/analyze_results.py` để hỗ trợ đầy đủ **9 hệ thống** (gồm `Hybrid` màu cam, tính index time `3.39h` = `Full` + `NaiveRAG` và đọc `wall_elapsed_sec = 1,175s` từ `tagrag_hybrid_stats.json`).
  - Đổi cột 3 sang **`Query wall-time (84q, s)`**: `Full` (**936s**), `Hybrid` (**1,175s**), `NaiveRAG` (**814s**) so với `LightRAG` (**3,285s** — chậm hơn `Full` **3.51×**).
  - Đã chạy lại script và kiểm tra trực quan hình mới: bố cục rõ, không chồng chữ.

### 1.2. Xác minh cơ chế budget của `TagRAG-Hybrid` ([tagrag_hybrid.py](../src/tagrag_hybrid.py))
- **Nghi vấn ban đầu:** Cấu hình ghi `summary_budget = 1200` nhưng log `tagrag_hybrid_context_check.json` báo `avg_summary_tokens = 1,676.9`.
- **Kết quả kiểm tra:** **Không phải lỗi code.** Hàm `build_hybrid_context()` cấp tối đa `1,200` token cho *target domain summaries* (`[Mục tiêu]`), sau đó thêm *NaiveRAG chunks* (`~1,377` tok), rồi tận dụng phần ngân sách còn dư trong trần `3,200` token để **backfill thêm *ancestor chain summaries*** (`summary_tokens = used_summary_tok + used_chain_tok = 1,676.9`, tổng context trung bình `3,090.4 ≤ 3,200`). Đã cập nhật diễn đạt chính xác trong `report/report.tex`.

### 1.3. Gia cố lập luận khoa học trong [report.tex](../report/report.tex)
- **Giải thích `Zero-shot (39/99) > Full (35/99) & LightRAG (36/99)` (Sec. 6.1):** Bổ sung giải thích trực tiếp (tri thức tham số sẵn của `Qwen3-4B` về lịch sử/văn học kinh điển Việt Nam + ngưỡng khớp từ khóa 45% khá lỏng, trong khi semantic recall của `Zero-shot` thấp nhất chỉ `4/99`).
- **Đồng bộ số liệu Efficiency (Caption Fig. 2 & Sec. 6.3):** Cập nhật sang `total query wall-time` (`936s` vs `3,285s`, chú thích rõ sự khác biệt về concurrency và `1` vs `2` LLM calls/câu).
- **Làm rõ bất đối xứng Judge & lý do `TagRAG-Hybrid` thua `Full` (Sec. 6.4):** Ghi rõ Stage 5 chỉ chấm bằng `Qwen2.5-14B` vì `Aya-8B` bị bias vị trí 2 tới `90.99%`; điều chỉnh giải thích `Hybrid` thua `Full (33.3%)` từ chênh lệch 15 từ (`523 vs 538 words`) sang sự đánh đổi giữa mạch văn tổng hợp (essay-like fluency) và mật độ dữ kiện từ chunk OCR thô dưới chấm điểm không có nguồn gốc.
- **Minh bạch tuyệt đối Proposal #2 — OCR Merge Audit (Abstract, Sec. 6.4 & Sec. 7):** Ghi rõ đây là **offline audit** (chưa rebuild đồ thị), nêu trung thực con số **`2/23 (8.7%)` curated collision recall** và thừa nhận **2 false-positive blocks trên cùng học giả `Hà Văn Tấn`** (`HÀ VĂN TÁN / HÀ VĂN TĂN → HÀ VĂN TẤN`).

---

## 2. Các lỗi & mục CÒN CẦN SỬA / KIỂM TRA LẠI trước khi nộp

### A. Mức 1 — Bắt buộc trước khi nộp (Nguy cơ bị trừ điểm trực tiếp nếu bỏ qua)
- [x] **Khôi phục đúng chuẩn template ACL gốc trong `report/report.tex`:**
  - Đã gỡ toàn bộ lệnh ép lề/khoảng cách (`\geometry`, `\columnsep`, `\textfloatsep`, `\dbltextfloatsep`, `\renewenvironment{abstract}`, `\bibsep`) khỏi `report/report.tex`, giữ chuẩn 100% `acl.sty` gốc và bố cục gọn đẹp đúng **4 trang trọn vẹn** (bao gồm đủ 9 mục + 3 bảng + 2 hình + 11 tài liệu tham khảo).
- [ ] **Đóng gói Google Drive & gắn URL thật vào Section 9:**
  - Hiện `report/report.tex` (Sec. 9) mới ghi `"...and our Google Drive archive."` — **chưa có link** (cần nhóm upload gói nộp và chèn URL thật vào Sec. 9 + Slide 20).
- [x] **Biên dịch lại `report/report.pdf` (XeLaTeX/Tectonic):**
  - Đã biên dịch lại `report/report.pdf` với `report.tex` chuẩn ACL và `coverage_cost.png` (wall-time) mới nhất — xác minh đúng **4 trang**, không tràn lề, không Overfull box.

### B. Kiểm tra & sửa 5 lỗi nhỏ trên Canva cho [slide.pdf](../report/slide.pdf) (20/20 slide)
- [x] **Slide 4 (`02 / LITERARY CORPUS`):** Đã sửa chân trang thành *"Two OCR volumes and one clean PDF volume contain 99 documents"*.
- [x] **Slide 12 (`NAME MATCHING`) & Slide 18 (`CONCLUSIONS`):** Đã sửa thành **Offline OCR audit**, nêu trung thực *"Flagging risky merges (5/158)"*, *"2/23 curated collision recall; 2 false blocks on Hà Văn Tấn"*, và *"reverses 49 inverted rules"*.
- [x] **Slide 7 (`24 FACTUAL QUESTIONS`):** Giữ khớp 8 thanh biểu đồ nền cố định trên Canva và hiển thị rõ dải nổi bật `Stage 5 TagRAG-Hybrid (ROUGE-L .1349 #1 · BERTScore .8421 · Lexical 52/99 · Semantic 14/99 #1)` ngay bên dưới bảng.
- [x] **Slide 9 (`COMPONENTS AND COST`):** Đã sửa `2.7× faster` → `2.74× faster` và bổ sung `3.51× faster in wall-time (936s vs. 3,285s)`.
- [x] **Slide 17 (`TAGRAG-HYBRID`):** Đã nêu rõ *"Under Qwen2.5-14B alone (Aya omitted: 90.99% pos-2 bias)"* và sửa chân trang thành *"Mixing verbatim OCR spans with summaries trades essay-like fluency for factual density under reference-free LLM judging"*. *(Còn gắn link Google Drive vào Slide 20 khi hoàn tất upload Drive).*

### C. Mức 3 — Hoàn thiện Repo & Trích dẫn
- [x] **Cập nhật [README.md](../README.md):** Đã bổ sung đầy đủ 9 phương pháp (`tagrag_hybrid`), `notebooks/05_kaggle_tagrag_hybrid.ipynb`, `src/audit_ocr_merges.py`, `src/analyze_results.py`, thư mục `report/` và lệnh tái lập Stage 5.
- [x] **Kiểm tra metadata trích dẫn trong [references.bib](../report/references.bib):** Đã xác nhận khớp chính xác trang 1 của `docs/Paper TagRAG - 2026.pdf` (`Findings of the Association for Computational Linguistics: ACL 2026, pages 6434–6456`).
- [ ] *(Tùy chọn nếu còn chỗ trong 4 trang)* Bổ sung 1 sơ đồ kiến trúc nhỏ gọn cho TagRAG + TagRAG-Hybrid ở Sec. 2/Sec. 4.
