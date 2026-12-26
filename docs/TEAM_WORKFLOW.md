# LM40 · Chạy lại thực nghiệm

## Chọn bước cần chạy

Để đối chiếu số liệu báo cáo, dùng [các lệnh CPU](../README.md) với dữ liệu đã lưu. Muốn tạo câu trả lời mới, nhập notebook tương ứng vào Kaggle, bật Internet và chọn GPU T4 ×2. Các notebook lấy mã từ nhánh `main` trừ bản chọn bằng chứng có sẵn mã và dữ liệu.

| Bước | Đầu vào và kết quả |
|---|---|
| [Stage 1](../notebooks/stage1_kaggle_tagrag_build.ipynb) | Đọc `data/processed`, thêm từng sách và lưu ba đồ thị v1–v3. Để thử 20 đoạn, bật `RUN_PILOT` và tắt `RUN_FULL_INCREMENTAL`. |
| [Stage 2](../notebooks/stage2_kaggle_baselines_and_infer.ipynb) | Gắn [đồ thị v1–v3](https://www.kaggle.com/datasets/phmchnkhoa/tagrag-artifacts-v1-v3) hoặc kết quả Stage 1. Chạy TagRAG, các biến thể, Zero-shot và NaiveRAG. |
| [Stage 3](../notebooks/stage3_kaggle_lightrag_baseline.ipynb) | LightRAG lập chỉ mục độc lập từ các đoạn CV04. Có thể gắn lại chỉ mục dở dang để tiếp tục. |
| [Stage 4](../notebooks/stage4_kaggle_evaluation.ipynb) | Đọc tám bộ đáp án trong `outputs/inference`. Đặt `CPU_ONLY = True` để kiểm tra dữ liệu. Khi dùng GPU, `LIMIT_QUESTIONS = 2` giới hạn phần so sánh cặp, điểm tự động vẫn dùng 24 câu B. |
| [Stage 5 · Hybrid](../notebooks/stage5_kaggle_tagrag_hybrid.ipynb) | Dùng lại ngữ cảnh Full và NaiveRAG, chấm thêm ba cặp bằng Qwen2.5. |
| [Stage 5 · Mở rộng](../notebooks/stage5_kaggle_extra_experiments.ipynb) | Gắn đồ thị v3 khi thêm VPO_04. EXT_01 có đồ thị riêng. |
| [Stage 5 · Bằng chứng](STAGE5_EVIDENCE.md) | Dùng bản chụp của 24 ngữ cảnh Hybrid. Có thể chạy kiểm tra đầu vào mà không cần GPU. |

Mỗi phiên Kaggle có thư mục làm việc riêng. Các notebook có thể đọc câu trả lời hoặc checkpoint từ bản sao GitHub. Khi chạy mới, dùng một bản sao riêng, chuyển kết quả cũ của phương pháp cần sinh ra ngoài thư mục đầu ra và kiểm tra số câu thực sự được sinh trong log. Trước khi chạy đánh giá, đối chiếu mã câu hỏi và đưa các tệp mới về đúng thư mục đầu vào. Lưu ZIP khi phiên còn hoạt động. Không ghép số liệu của các lượt khác nhau vào cùng một bảng.

## Dựng lại CV04

Dữ liệu đã xử lý là đầu vào cho Stage 1. Để dựng lại từ đầu, giải nén gói LM40 có `data/CV04`. Thư mục này không được đồng bộ lên GitHub.

- Mỗi thư mục `CV04_VPO_01`, `CV04_VPO_02`, `CV04_VPO_03` chứa hai bảng `parallel` và `provenance` trong `04_dong_hang`.
- VPO_01 và VPO_03 dùng thêm `02_ocr_tho/ocr_results.jsonl`. VPO_03 có văn bản bổ sung trang 25 ở `01_nguon/bai_03_thien_tong_chi_nam_tu_dich_nghia.txt`.
- VPO_02 bắt đầu từ trang 134. [Tệp bổ sung](../data/supplements/vpo02_prose.json) giữ 13 mục mở đầu và chú giải theo mã tác phẩm, trích từ phiên bản `5526e81`.

```bash
python -B -X utf8 -m src.stage0.preprocess_corpus
python -B -X utf8 -m src.stage0.build_eval_dataset --build --verify
python -B -X utf8 -m unittest discover -s tests -p "test_stage0*.py"
```

Phép thử dựng lại so sánh từng tài liệu và đoạn với bản lưu. Mốc kiểm tra gồm 129 tài liệu, 746 đoạn, 84 câu và 99 cụm dữ kiện. Để kiểm tra trước khi ghi lại dữ liệu, chạy riêng lệnh kiểm thử cuối.

Hai tập mở rộng có sẵn tại [data/extra](../data/extra). Mỗi bản ghi tài liệu có đường dẫn nguồn và giấy phép. Khi cần tái tạo kết quả báo cáo, dùng các bản này vì nội dung trên trang nguồn có thể thay đổi.
