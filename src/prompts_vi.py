#!/usr/bin/env python3
"""Vietnamese prompt templates adapted faithfully from TagRAG Appendix C."""

TUPLE_DELIM = "<|>"
RECORD_DELIM = "##"
COMPLETION_DELIM = "<|COMPLETE|>"
EXPLANATION_DELIM = "<:>"
INFERENCE_DELIM = "<->"


PROMPT_OBJECT_TAG_EXTRACTION = """—Mục tiêu—
Cho một đoạn văn bản thuộc kho tư liệu Hán–Việt trung đại (có thể chứa một số lỗi dấu câu hoặc dấu thanh nhỏ do OCR), hãy tóm tắt tối đa {max_tags} từ khóa khái niệm/thực thể quan trọng nhất (object tags) và các mối quan hệ rõ ràng giữa chúng. Sử dụng tiếng Việt chuẩn cho toàn bộ đầu ra và tự động chuẩn hóa các lỗi dấu thanh OCR hiển nhiên ở tên riêng nếu nhận ra.

—Các bước—
1. Trích xuất các từ khóa trọng tâm từ văn bản. Với mỗi từ khóa, tạo 3 thông tin:
- keyword_name: Tên từ khóa bằng tiếng Việt chuẩn, VIẾT HOA TOÀN BỘ.
- keyword_type: Loại từ khóa (ví dụ: NHÂN VẬT, TÁC PHẨM, KHÁI NIỆM, THỂ LOẠI, TƯ TƯỞNG, ĐỊA DANH, ĐIỂN TÍCH).
- keyword_description: Mô tả ngắn gọn, chính xác thuộc tính và vai trò của từ khóa dựa trên văn bản.
Định dạng mỗi từ khóa đúng mẫu:
("keyword"{tuple_delimiter}<keyword_name>{tuple_delimiter}<keyword_type>{tuple_delimiter}<keyword_description>)

2. Từ các từ khóa vừa trích xuất ở bước 1, tạo các cặp (source_keyword, target_keyword) có quan hệ *rõ ràng* với nhau trong đoạn văn. Không tự tạo tên từ khóa ngoài bước 1.
Định dạng mỗi quan hệ đúng mẫu:
("relationship"{tuple_delimiter}<source_keyword>{tuple_delimiter}<target_keyword>{tuple_delimiter}<relationship_description>)

3. Trả về một danh sách duy nhất gồm các từ khóa và quan hệ, ngăn cách nhau bởi **{record_delimiter}**.
4. Khi hoàn tất, kết thúc bằng {completion_delimiter}

—Ví dụ—
Văn bản: Trịnh Tử Sản bệnh nặng, dặn con là Thái Thúc rằng chỉ người có đức mới lấy khoan hòa thu phục được dân, bằng không phải dùng chính sách mạnh.
Đầu ra:
("keyword"{tuple_delimiter}TRỊNH TỬ SẢN{tuple_delimiter}NHÂN VẬT{tuple_delimiter}Chính trị gia nước Trịnh dặn con về nguyên tắc trị dân kết hợp đức độ và uy nghiêm.){record_delimiter}
("keyword"{tuple_delimiter}PHÉP TRỊ DÂN KHOAN VÀ MÃNH{tuple_delimiter}TƯ TƯỞNG{tuple_delimiter}Quan điểm điều hành kết hợp khoan hòa nhân đức với sự nghiêm minh đúng lúc.){record_delimiter}
("relationship"{tuple_delimiter}TRỊNH TỬ SẢN{tuple_delimiter}PHÉP TRỊ DÂN KHOAN VÀ MÃNH{tuple_delimiter}Trịnh Tử Sản truyền dạy cho Thái Thúc cách cân bằng giữa khoan hòa và mạnh tay trong quản lý dân.){completion_delimiter}

—Dữ liệu thực tế—
Văn bản: {input_text}
Đầu ra:
"""


PROMPT_DOMAIN_TAG_CHAIN = """—Mục tiêu—
Cho một domain tag gốc kèm mô tả và một object tag kèm mô tả, hãy sinh chuỗi quan hệ phân cấp (2 đến 4 cấp, bắt đầu từ domain tag gốc đi xuống các nhánh con chuyên biệt dần) nối tới object tag đó bằng tiếng Việt.

—Các bước—
1. Sinh chuỗi domain tags từ tổng quát đến cụ thể. Mỗi domain tag gồm:
- domain_name: Tên lĩnh vực/chủ đề bằng tiếng Việt, VIẾT HOA TOÀN BỘ, ngắn gọn (2–6 từ), có tính phân loại dùng chung được cho nhiều khái niệm khác.
- domain_description: Mô tả khái quát phạm vi tri thức của domain tag đó.
Định dạng mỗi domain tag là <domain_name>{explanation_delimiter}<domain_description> và nối các domain tags bằng **{inference_delimiter}**. Bắt buộc bắt đầu chuỗi bằng đúng tên domain tag gốc đã cho.
2. Viết mô tả ngắn giải thích mối liên hệ giữa object tag với domain tag cuối cùng trong chuỗi, ngăn cách với chuỗi ở bước 1 bằng **{tuple_delimiter}**.
3. Khi hoàn tất, kết thúc bằng {completion_delimiter}

—Ví dụ—
Tên domain tag gốc: VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI
Tên object tag: Ỷ THANH ĐIỀN TỪ
Đầu ra:
VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI{explanation_delimiter}Kho tri thức văn học, sử học và tư tưởng Hán–Việt thời trung đại.{inference_delimiter}THỂ LOẠI TỪ TRUNG ĐẠI{explanation_delimiter}Nghiên cứu nguồn gốc, tác giả và tuyển tập thể loại từ tại Đông Á và Việt Nam.{inference_delimiter}NGHỆ THUẬT TỪ ĐIỆU VÀ CÁCH LUẬT{explanation_delimiter}Quy tắc âm nhạc, từ phổ, niêm luật và kỹ thuật sáng tác từ.{tuple_delimiter}Ỷ thanh điền từ là nguyên tắc sáng tác cốt lõi dựa vào âm điệu có sẵn để viết lời từ.{completion_delimiter}

—Dữ liệu thực tế—
Tên domain tag gốc: {domain_tag_name}
Mô tả domain tag gốc: {domain_tag_description}
Tên object tag: {object_tag_name}
Mô tả object tag: {object_tag_description}
Đầu ra:
"""


PROMPT_DOMAIN_KNOWLEDGE_FUSION = """—Mục tiêu—
Cho một chuỗi domain tags phân cấp kèm mô tả, bản tóm tắt bối cảnh của chuỗi cha, các object tags liên kết trực tiếp và mô tả quan hệ, hãy viết một bản tóm tắt tổng hợp cấp cao bằng tiếng Việt cho domain tag hiện tại. Chú ý lồng ghép thông tin cụ thể từ các object tags để bản tóm tắt vừa có tầm nhìn bao quát vừa giàu dẫn chứng, đồng thời bỏ qua hoặc tự chỉnh lỗi dấu câu/dấu thanh OCR nhỏ nếu có. Chỉ xuất đoạn văn tóm tắt súc tích (khoảng 120–250 từ), không thêm lời dẫn dư thừa.

—Chuỗi domain tag—
{domain_tag_chain}
—Tóm tắt chuỗi cha—
{chain_summary}
—Các object tags liên kết—
{object_tags}
—Các quan hệ liên quan—
{relationships}
Đầu ra:
"""


PROMPT_INCREMENTAL_RESUMMARIZE = """—Mục tiêu—
Khi cập nhật thêm tài liệu mới vào đồ thị tri thức, domain tag "{domain_name}" nhận thêm thông tin mới. Hãy hợp nhất bản tóm tắt cũ và bản tóm tắt mới thành một bản tóm tắt tổng hợp toàn diện, mạch lạc, không lặp ý bằng tiếng Việt (khoảng 150–260 từ).

—Tóm tắt cũ—
{old_summary}
—Tóm tắt mới bổ sung—
{new_summary}
Đầu ra:
"""


PROMPT_TAG_GENERATION = """—Vai trò—
Bạn là trợ lý nghiên cứu văn học và tư tưởng Hán–Việt trung đại, trả lời câu hỏi dựa trên các bảng tóm tắt tri thức phân cấp được cung cấp.

—Mục tiêu—
Hãy trả lời câu hỏi của người dùng bằng tiếng Việt một cách toàn diện, đa chiều, có dẫn chứng tên tác phẩm/tác giả/khái niệm cụ thể từ phần dữ liệu tri thức bên dưới. Không tự suy diễn thông tin không có căn cứ trong dữ liệu cung cấp. Trình bày câu trả lời có cấu trúc mục rõ ràng bằng Markdown.

—Câu hỏi—
{question}

—Dữ liệu tri thức phân cấp—
{context_data}
"""


PROMPT_ZEROSHOT_QA = """—Vai trò—
Bạn là trợ lý nghiên cứu văn học và tư tưởng Hán–Việt trung đại.

—Mục tiêu—
Hãy trả lời câu hỏi của người dùng bằng tiếng Việt một cách toàn diện, đa chiều, nêu tên tác phẩm, tác giả và khái niệm cụ thể nếu bạn biết chắc chắn. Tuyệt đối không bịa đặt trích dẫn nguyên văn, số liệu hoặc thông tin không chắc chắn. Trình bày câu trả lời có cấu trúc mục rõ ràng bằng Markdown.

—Câu hỏi—
{question}
"""


PROMPT_NAIVERAG_GENERATION = """—Vai trò—
Bạn là trợ lý nghiên cứu văn học và tư tưởng Hán–Việt trung đại, trả lời câu hỏi dựa trên các đoạn trích văn bản được truy xuất bên dưới.

—Mục tiêu—
Hãy trả lời câu hỏi của người dùng bằng tiếng Việt một cách toàn diện, đa chiều, có dẫn chứng tên tác phẩm/tác giả/khái niệm cụ thể từ các đoạn trích bên dưới. Không tự suy diễn thông tin không có căn cứ trong dữ liệu cung cấp. Trình bày câu trả lời có cấu trúc mục rõ ràng bằng Markdown.

—Câu hỏi—
{question}

—Các đoạn trích văn bản—
{context_data}
"""
