# LM40 · TagRAG trên ngữ liệu Hán–Việt

Khi một bài thơ, tiểu sử tác giả và chú giải nằm ở các tập sách khác nhau, hệ thống hỏi đáp giữ được những tên riêng và niên đại nào? Nhóm thử nghiệm [TagRAG của Tao và cộng sự](https://doi.org/10.18653/v1/2026.findings-acl.321) trên **CV04**, bộ ngữ liệu được xây dựng từ đồ án giữa kỳ. **LM40** là mã đề tài cuối kỳ.

[Báo cáo ACL](report/LM40_Report.pdf) · [LaTeX](report/LM40_Report.tex) · [Thiết kế thực nghiệm](docs/OVERVIEW.md) · [Chạy trên Kaggle](docs/TEAM_WORKFLOW.md) · [Đóng gói](docs/SUBMISSION.md)

## Kết quả chính

Tất cả phương pháp dùng Qwen3-4B. Trong 84 câu hỏi, 60 câu yêu cầu tổng hợp và 24 câu có tổng cộng 99 cụm dữ kiện để đối chiếu. Bảng dưới đây dùng 24 câu có đáp án tham chiếu.

| Phương pháp | ROUGE-L | BERTScore | KFR từ khóa | Strict KFR | Giữ lại từ ngữ cảnh |
|---|---:|---:|---:|---:|---:|
| NaiveRAG | 0,1321 | 0,8404 | 54/99 | 14/99 | 8/21 |
| TagRAG Full | 0,1220 | 0,8389 | 42/99 | 13/99 | 6/9 |
| TagRAG-Hybrid | 0,1447 | 0,8431 | 58/99 | 19/99 | 16/23 |

Hybrid ghép đoạn văn gốc vào phần tóm tắt. So với Full, số cụm khớp nghiêm ngặt tăng từ 9 lên 23 trong ngữ cảnh và từ 13 lên 19 trong câu trả lời. Cả tám kiểm định ghép cặp đều có p sau hiệu chỉnh Holm lớn hơn 0,05. Một cụm khớp vẫn có thể chứa diễn giải sai.

- [Định lượng](outputs/analysis/quantitative.md) và [sáu ví dụ đối chiếu nguồn](outputs/analysis/results_analysis.md)
- [Tên riêng và năm](outputs/analysis/kfr_strict/README.md), [dữ kiện được giữ lại](outputs/analysis/evidence_retention/README.md), [kiểm định](outputs/analysis/significance/README.md) và [phân tích lỗi](outputs/analysis/error_analysis/README.md)
- [Đánh giá AI và người chấm](docs/HUMAN_EVALUATION.md) trên 24 và 6 câu, với 65/75 nhãn trùng nhau
- [Thêm tác phẩm và chuyển miền](outputs/extra/extra_eval_report.md) trên VPO_04 và EXT_01
- [Sinh câu trả lời hai lượt](outputs/stage5_evidence/README.md) trên cùng 24 ngữ cảnh Hybrid. ROUGE-L tăng lên 0,1566 nhưng Strict KFR giảm xuống 14/99. Lời nhắc mới cũng yêu cầu câu trả lời ngắn hơn.

## Kiểm tra bằng CPU

Chạy các lệnh từ thư mục gốc với Python 3.10 trở lên. Các kiểm thử dùng dữ liệu có sẵn, không tải mô hình. Bản clone GitHub thiếu đầu vào gốc CV04 nên bỏ qua riêng phép thử dựng lại ngữ liệu. Gói nộp đầy đủ có các tệp này.

```bash
python -m pip install -r requirements-cpu.txt
python -B -X utf8 -m src.stage0.build_eval_dataset --verify
python -B -X utf8 -m src.stage4.evaluate --stage check
python -B -X utf8 -m src.stage5.evidence_guided check
python -B -X utf8 -m unittest discover -s tests
```

Stage 4 kiểm tra tám phương pháp ban đầu. Hybrid là phương pháp thứ chín, được bổ sung ở Stage 5. Các notebook GPU cài thư viện trong phiên Kaggle của từng thí nghiệm.

## Cấu trúc dự án

| Thư mục | Nội dung |
|---|---|
| [data](data) | Ngữ liệu đã xử lý, bộ câu hỏi, quy tắc chấm, văn xuôi bổ sung và hai tập mở rộng |
| [src/common](src/common) | Kết nối mô hình và lời nhắc tiếng Việt |
| [src/stage0](src/stage0) · [stage1](src/stage1) | Xử lý ngữ liệu, tạo câu hỏi, dựng và phân tích đồ thị |
| [src/stage2](src/stage2) · [stage3](src/stage3) | Suy luận TagRAG, Zero-shot, NaiveRAG và LightRAG |
| [src/stage4](src/stage4) | Chấm tự động, so sánh cặp, đối chiếu phiếu và thống kê chi phí |
| [src/stage5](src/stage5) | Hybrid, ngữ liệu mở rộng, truy vết lỗi, thống kê và chọn bằng chứng |
| [notebooks](notebooks) · [tests](tests) | Bảy notebook Kaggle và kiểm thử cục bộ |
| [outputs](outputs) · [local](local) | Kết quả các lần chạy, phiếu ẩn danh và bảng đối chiếu |
| [report](report) | Bản PDF, LaTeX và tệp tạo hình |

## Tái tạo phân tích và báo cáo

Các lệnh sau ghi lại bảng phân tích và hình từ kết quả có sẵn. Để chỉ biên dịch PDF, dùng lệnh cuối với Tectonic và phông Times New Roman.

```bash
python -B -X utf8 -m src.stage5.analyze_results
python -B -X utf8 -m src.stage5.plot_report_figures
python -B -X utf8 -m src.stage5.kfr_strict --check6
python -B -X utf8 -m src.stage5.evidence_retention
python -B -X utf8 -m src.stage5.significance
python -B -X utf8 -m src.stage5.error_analysis
python -B -X utf8 report/assets/figures.py
tectonic report/LM40_Report.tex
```
