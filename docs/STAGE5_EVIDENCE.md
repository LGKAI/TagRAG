# LM40 · Bước 5.9 trên Kaggle

Mục tiêu là kiểm tra liệu việc chọn bằng chứng trước khi viết có giúp Qwen3-4B giữ đúng tên, năm và quan hệ giữa các sự kiện. Thí nghiệm chỉ sinh lại 24 câu nhóm B của CV04, từ `q_061` đến `q_084`. Không chạy lại các giai đoạn trước.

## Chạy trên Kaggle

1. Tạo notebook riêng tư tại [Kaggle Code](https://www.kaggle.com/code). Nhập [stage5_kaggle_evidence_guided.ipynb](../notebooks/stage5_kaggle_evidence_guided.ipynb) từ máy qua **File → Import Notebook**. Khi lấy tệp từ GitHub, dùng **Download raw file**.
2. Chọn **Accelerator → GPU T4 ×2**, bật **Internet** để cài gói và tải mô hình. Không cần thêm dataset, đăng nhập GitHub hay cài thư viện thủ công.
3. Mặc định ô 1 có `MODE = "full"`, `RUN_BERT = True`, `BATCH_SIZE = 4`. Chọn **Run All** một lần. Mỗi GPU chạy một tiến trình riêng. Trên một GPU tương thích, chương trình xử lý lần lượt cùng bộ câu hỏi.
4. Kiểm tra các mốc bên dưới. Nếu dùng phiên tương tác, tải ZIP về máy trước khi tắt phiên GPU. Tránh khởi chạy thêm một lượt nền bằng Save & Run All khi đã có kết quả.
5. Đặt ZIP tải về trong `outputs/kaggle/` trên máy, giữ nguyên tên. Chỉ cần một ZIP, ưu tiên bản đầy đủ. Nội dung bên trong đã dùng đường dẫn `outputs/stage5_evidence/`.

| Mốc | Ý nghĩa | Việc cần làm |
|---|---|---|
| `INPUT OK` | Đúng 24 câu, 99 cụm, 24 ngữ cảnh | Tiếp tục chạy nếu đang dùng GPU |
| `RUNTIME OK` | Import được thư viện và nhận CUDA | Chờ tải Qwen3-4B |
| `5.9 \| n/24 checkpoint` | Đã lưu n câu trong phiên | Tiến độ cập nhật theo lô |
| `CORE OK \| 24/24` | Đã chấm CPU và lưu ZIP dự phòng | Chờ ô 6 nếu bật BERTScore |
| `FULL OK \| 24/24` | Đã chấm thêm BERTScore | Tải `/kaggle/working/stage5_evidence_outputs.zip` |

**Chạy thử.** Đổi `MODE` ở ô 1 thành `"pilot"` và chạy tất cả. Khi thấy `PILOT OK`, xem kết quả, đổi lại `"full"` rồi chạy tất cả trong **cùng phiên**. Hai checkpoint đầu vẫn được dùng lại nếu mã và đầu vào không đổi. Cách này phải nạp lại mô hình. Có thể chọn `"check"` trên CPU để chỉ kiểm tra đầu vào.

**Xử lý lỗi.** Nếu ô 4 bị ngắt, chạy lại ô 4 rồi các ô sau trong cùng phiên. Khi thiếu VRAM, đặt `BATCH_SIZE = 2` hoặc `1` ở ô 1 và chạy lại. Nếu dừng ở 0/24 lâu, xem cuối tệp `/kaggle/working/stage5_evidence_gpu0.log` và `stage5_evidence_gpu1.log`. Giới hạn chờ của ô sinh là 60 phút. Nếu mất phiên, checkpoint trong thư mục làm việc có thể không còn. Nếu chỉ lỗi ở ô 6, chạy lại ô 6 hoặc tải `stage5_evidence_outputs_core.zip`. Bản dự phòng thiếu BERTScore nhưng có đủ câu trả lời và các chỉ số CPU.

## Thiết kế và cách đọc kết quả

- Mỗi câu giữ nguyên văn bản ngữ cảnh đã lưu của Hybrid. Mã chia theo tiêu đề và cửa sổ tối đa 72 từ, gán mã E01, E02… rồi yêu cầu chọn tối đa 8 đoạn. Chỉ các mã hợp lệ được dùng để đánh dấu văn bản ở lượt hai. Khi danh sách rỗng, lượt hai dùng nguyên ngữ cảnh và ghi nhận trường hợp này.
- Lượt chọn dùng tối đa 64 token, nhiệt độ 0. Lượt trả lời nhận 768 trừ số token đã dùng ở lượt chọn, nhiệt độ 0,6 và top-p 0,95. Cả hai lượt dùng [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) tắt chế độ suy nghĩ, qua [vLLM 0.11.2](https://docs.vllm.ai/en/v0.11.2/examples/offline_inference/basic/). Đây là 48 lượt sinh trên 24 câu. Việc đọc ngữ cảnh hai lần làm tăng chi phí đầu vào. Giới hạn 8.192 token của bộ máy là cho mỗi lần gọi, không mở rộng nội dung truy xuất.
- Ngữ cảnh, câu hỏi và chỉ dẫn là dữ liệu duy nhất trong lời nhắc. Bản tham chiếu, nhãn chấm, tên và năm cần khớp, cùng câu trả lời Hybrid cũ không tham gia chọn đoạn hay viết đáp án. Chỉ phần trả lời cuối được chấm.
- [Lượt chạy đã hoàn tất](../outputs/stage5_evidence/README.md) gồm đủ 24 câu và điểm BERTScore từng câu. Mốc đối chứng dùng lại 24 câu trả lời Hybrid đã lưu. ROUGE-L và KFR được tính lại trên CPU, còn BERTScore của cả hai bộ câu trả lời được tính cùng lượt trên Kaggle.
- Chỉ số chính là chênh lệch Strict KFR của câu trả lời so với Hybrid cũ. Dùng bootstrap 10.000 lượt và kiểm định hoán vị hai phía theo câu như bước 5.7. Đây là phân tích thăm dò vì đã xem lỗi trên bộ câu hỏi này khi thiết kế lời nhắc. Hai phương pháp cũng khác số lượt gọi và cách đánh dấu ngữ cảnh. Không gộp phép so sánh mới vào tám kiểm định trước.
- Đọc thêm số cụm khôi phục trong 7 lượt chỉ ngữ cảnh khớp, số cụm mất trong 16 lượt từng khớp cả hai, số năm và tên bị bỏ sót, ROUGE-L và BERTScore. Kiểm tra thủ công cả mâu thuẫn như câu 62, dị bản ở câu 69, niên đại ở câu 71 và thông tin bị bỏ qua ở câu 73. Không lấy nhãn AI hay nhãn người chấm câu trả lời cũ để gán cho kết quả mới.

## Tệp đầu ra

| Tệp trong ZIP | Nội dung |
|---|---|
| `answers.jsonl` | 24 câu trả lời, mã đoạn đã chọn, dấu kiểm tra ngữ cảnh, số token và lý do dừng |
| `summary.json` | So sánh hai hệ thống, kiểm định và cấu hình. Xem `empty_selection`, `selector_at_limit`, `answer_at_limit` trước khi kết luận |
| `facts.jsonl` | Đối chiếu 99 cụm, các tên hoặc năm thiếu và cặp năm mâu thuẫn |
| `auto.json` | ROUGE-L và KFR từ khóa theo từng câu, tính trên CPU |
| `bertscore.json` | F1 từng câu bằng XLM-R-large cho cả hai hệ thống, chỉ có trong ZIP đầy đủ |
| `review.md` | Đoạn đã chọn và câu trả lời để đọc lại |
| `run_source.py` | Bản lưu mã của lượt chạy |

## Kiểm tra cục bộ

Để đối chiếu bộ kết quả đã lưu, chạy `python -B -X utf8 -m unittest discover -s tests -p test_stage5_evidence_guided.py`. Kiểm thử đọc các tệp trong `outputs/stage5_evidence/`, kiểm tra chữ ký đầu vào, tính lại điểm CPU, kiểm định và trung bình các điểm BERTScore đã lưu. Không cần ZIP hoặc GPU. [Phiên bản gốc trên Kaggle](https://github.com/LGKAI/TagRAG/tree/2ee7600aa29640fc76f0e538c0f5d6c404ea34d1) lưu mã trước khi tách thư mục. Mã hiện tại dùng đường dẫn mới. Dấu kiểm tra của lượt chạy cũ được giữ nguyên.

Từ gốc repo, chạy `python -B -m src.stage5.evidence_guided check`. Nếu sửa mã 5.9 hoặc bộ chấm, chạy `python -B -m src.stage5.bundle_evidence` để đồng bộ ô 2a và 2b, rồi `python -B -m unittest discover -s tests -p test_stage5_evidence_guided.py`. Ô 2a chứa bản nén các tệp văn bản trong danh sách của script đóng gói. Không có phiếu Check6 hoặc khóa cá nhân. Mã không tải repo trong lúc chạy.
