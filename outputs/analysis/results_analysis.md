# Step 5.2 — Đối chiếu câu trả lời với văn bản nguồn

**Hai ca đề xuất cho báo cáo ACL là q_080 và q_082.** Một ca cho thấy sai tên đã có trong ngữ cảnh. Ca kia cho thấy đáp án tham chiếu có thể bỏ sót một sự kiện được nguồn xác nhận. Hai ca bổ sung cho nhau khi giải thích giới hạn của chấm cặp và độ phủ từ khóa.

Sáu ca được chọn có chủ đích từ [phân tích định lượng](quantitative.md). Chúng minh họa cơ chế lỗi và giới hạn đo lường. Tần suất trong mẫu này không đại diện cho 84 câu. Phạm vi xác minh là [ngữ liệu đã xử lý](../../data/processed/corpus_docs.jsonl), còn lỗi OCR và chưa đối chiếu bản in.

## Kết quả đối chiếu

KFR ghi số ý khớp từ khóa trên tổng số ý. Hòa nghĩa là đảo vị trí làm đổi lựa chọn. Full là TagRAG v3. [Dữ liệu từng ca](case_studies.json) lưu mã nguồn, khoảng ký tự, đoạn trích, hai lượt chấm và chỉ số của bốn hệ thống.

| Câu | Đối chứng | KFR Full | KFR đối chứng | Qwen | Aya |
|---|---|---:|---:|---|---|
| q_080 | NaiveRAG | 2/4 | 3/4 | Full | NaiveRAG |
| q_082 | NaiveRAG | 0/4 | 3/4 | NaiveRAG | Hòa |
| q_061 | NaiveRAG | 2/5 | 5/5 | Hòa | Hòa |
| q_075 | NaiveRAG | 3/4 | 2/4 | NaiveRAG | NaiveRAG |
| q_078 | w/o Chain | 3/4 | 3/4 | Full | Full |
| q_007 | NaiveRAG | — | — | NaiveRAG | Hòa |

## q_080 · Sai tên đã xuất hiện trong ngữ cảnh

*So sánh tư tưởng trị quốc và vai trò của lòng dân giữa các tác phẩm cổ văn Trung Hoa trong VPO_01 (Tử Sản, Thiệu Công, Âu Dương Tu) với đường lối chính trị của triều Trần trong VPO_03 (Trần Quốc Tuấn, Trần Nhân Tông, Trần Minh Tông)?*

Văn bản xác định Trịnh Tử-Sản dặn Thái-Thúc. Full nêu được ý phối hợp khoan hòa và uy nghiêm, nhưng đổi tên thành Trần Tử Sản rồi đặt ông vào triều Trần. NaiveRAG lại ghép Tử Sản với Tôn Tử.

- `VPO_01_doc_001` — «TRỊ DÂN Tả Khâu Minh TIỂU DẪN. — Tả Khâu Minh làm thái-sử nước Lỗ, Trịnh Tử-Sản bệnh nặng, bảo con là Thái-Thúc rằng Ta chết, con sẽ giữ chính-quyền Chỉ kẻ có đức mới có thể lầy khoan hòa cho dân phục còn thì không gì bằng chính-sách mạnh như lửa cháy, dân»

| Hệ thống | Ngữ cảnh truy xuất (trích) | Câu trả lời (trích) |
|---|---|---|
| Full | [L2 ／ Mục tiêu] TRẦN TỬ SẢN Nhà nước thời Trần là lĩnh vực nghiên cứu tích hợp bao gồm văn học, sử học và tư tưởng, phản ánh | 1. Tư tưởng trị quốc của Trần Tử Sản - Trần Tử Sản là một trong những nhân vật tiêu biểu trong chính trị thời Trần, |
| NaiveRAG | [Đoạn 1 ／ VPO_03 ／ VPO_03_doc_030 ／ TRẦN CẢNH (THÁI TÔNG, 1218–1277) (trang 30+) (trang 42+) (trang 54+) (trang 66+) (trang 76+) | điển (VPO_01) 1. Tử Sản – Tôn Tử (trích đoạn từ "Tử Sản") - Tư tưởng trị quốc: Tử Sản nhấn mạnh vai trò của |

Ngữ cảnh Full mở đầu bằng nhãn TRẦN TỬ SẢN và mô tả nhân vật thời Trần. Câu trả lời lặp lại cả hai. Có thể định vị lỗi trước bước sinh. Chưa xác định được lỗi bắt đầu từ trích xuất nhãn, gộp hay tóm tắt. Qwen và Aya chọn hai bên khác nhau, dù cả hai câu trả lời đều cần sửa tên.

## q_082 · Một sự kiện có căn cứ ngoài bốn ý tham chiếu

*Các tác phẩm và câu chuyện về ngoại giao, đi sứ phương Bắc (nhà Tống, Nguyên, Thanh) hoặc tiếp đón sứ thần xuất hiện ở những tác gia nào qua VPO_02 và VPO_03, và gắn với sự kiện gì?*

Full nhắc đúng việc Tát Chỉ Ngõa sang báo tin Văn Tông nhà Nguyên lên ngôi. Chú thích trong tài liệu 042 còn nêu khả năng có Triệu Tử Kỳ. Full trình bày cả hai sứ thần như điều chắc chắn và bỏ sót chuyến đi sứ năm 1308 của Mạc Đĩnh Chi.

- `VPO_03_doc_042` · ngoài danh sách tham chiếu — «ĐVSKTT, năm Tân mùi (1331), Tát Chỉ Ngõa sang nước ta đề báo tin vùa Văn Tông nhà Nguyên lên ngồi. Có thề bài thơ thủ tặng này lâm - vào dịp đó, và sử bộ Nguyên còn có thêm Triệu Tử Kỳ chứ không phải chỉ một mình Tát Chỉ Ngốa nhir AVSKTY ghi. (2) Chuyên»
- `VPO_03_doc_044` — «minh, tinh liêm khiết, thắng thắn, làm quan nhưng vẫn nghèo. Năm 1308 đi sứ nguyên, nhiều lần bị thử tài nhưng đều ứng đối trôi chảy, tỏ ra rất nhanh trí. Khi tiết cứng cỏi của Mạc Đĩnh Chỉ còn được truyền lại trong nhiều giai thoại về chuyến đi»

| Hệ thống | Ngữ cảnh truy xuất (trích) | Câu trả lời (trích) |
|---|---|---|
| Full | đến nước ta báo tin Văn Tông lên ngôi, thể hiện mối liên hệ giữa chính trị và văn hóa. Các tác phẩm của nhà thơ như Phạm Thái, | nước ta để báo tin về việc Văn Tông lên ngôi. - Sự kiện này là minh chứng cho mối quan hệ chính trị và văn hóa bền |
| NaiveRAG | niên hiệu Cảnh Hung (1773). Chữ “Nguyễn J5t” sửa sang bên phải thành chữ “Viện . Theo đó, Lê Quang Nguyễn thành Lê Quang | nhà Thanh vào năm Quý Tỵ (1773) trong niên hiệu Cảnh Hưng. - Tuy nhiên, có thể có sự nhầm lẫn về thời gian |

Chi tiết về Văn Tông có trong ngữ cảnh Full và được giữ lại khi sinh. Tài liệu 042 nằm ngoài source_doc_ids của câu này. Vì vậy 0/4 ý khớp vẫn có thể đi kèm một chi tiết đúng. Cần giữ nguyên mức độ dè dặt của chú thích khi kể lại. NaiveRAG có 3/4 ý khớp nhưng cũng thiếu mốc 1308. Đối chiếu thêm từng quan hệ người–sự kiện trước khi dùng điểm từ khóa để xếp hạng.

## q_061 · Gán lời can gián cho sai người

*Trong hai thiên truyện lấy từ Tả Khâu Minh ở đầu sách Hán Văn Tinh Túy (Tử Sản dặn con phép trị dân và Thiệu Công can vua cấm dị nghị), quan điểm dùng khoan hòa với uy vũ và ví von miệng dân như dòng sông được trình bày cụ thể ra sao?*

Tử Sản ví chính sách mạnh với lửa và khoan nhu với nước. Ở thiên thứ hai, người can vua dùng hình ảnh ngăn sông để nói về cấm dân lên tiếng. Bản OCR ghi Chiêu-công trong thân bài, còn câu hỏi dùng Thiệu Công.

- `VPO_01_doc_001` — «khoan hòa cho dân phục còn thì không gì bằng chính-sách mạnh như lửa cháy, dân trông là sợ, nên ít kẻ chết vì lửa Nước mém yêu, dân ưa đùa-rõn, nên chết nhiều Vì thế khoan hồng là khó Đầu mây tháng rồi chết, Thái-Thúc lên cầm quyền Tử-Sản bệnh, khó»
- `VPO_01_doc_002` — «tìm ra kẽ rất mầu trị yên Chiêu-công nói: ây là che lập vậy thôi ngừa miệng dân cũng như ngừa sông Sông úng võ đê thì hại rất nhiều Dân cũng như sông vậy Cho nên vì sông, thì phải khơi dòng vì dân phải lầy lời mà tỏ ra vì dân, cho tự đáy lòng nói ra, nên»

| Hệ thống | Ngữ cảnh truy xuất (trích) | Câu trả lời (trích) |
|---|---|---|
| Full | [L3 ／ Mục tiêu] TRỊ DÂN KHOAN HÒA VÀ MÃNH Quan điểm điều hành thời trung đại tích hợp văn học, sử học và tư tưởng Nho–Phật–Thiền, | Trong hai thiên truyện trên, Trịnh Tử Sản sử dụng hình ảnh "miệng dân như dòng sông" để thể hiện quan điểm về sự hòa hợp giữa khoan |
| NaiveRAG | là che lập vậy thôi ngừa miệng dân cũng như ngừa sông Sông úng võ đê thì hại rất nhiều Dân cũng như sông vậy Cho nên vì sông, thì | vua" từ Tả Khâu Minh, Thiệu Công dùng ví von miệng dân như dòng sông để thuyết phục vua Lệ-vương rằng dân phải |

Full nêu đúng chủ đề khoan và nghiêm nhưng quy cả ẩn dụ miệng dân cho Tử Sản. Ngữ cảnh Full có nhãn về chính sách khoan và mạnh, thiếu cụm miệng dân. NaiveRAG lấy hai đoạn đầu sách và gán ẩn dụ cho Thiệu Công theo câu hỏi. LightRAG diễn giải bằng dòng sông uốn lượn, bỏ mất cơ chế vỡ đê. Dấu hiệu phù hợp với thiếu bằng chứng khi truy xuất, chưa tách được ảnh hưởng của Fusion.

## q_075 · Điểm từ khóa và lựa chọn của giám khảo khác nhau

*Vai trò lãnh đạo và đường lối kháng chiến chống Nguyên–Mông của Trần Quốc Tuấn và vua Trần Nhân Tông thể hiện qua những sự kiện và văn bản nào trong VPO_03?*

Nguồn 023 ghi lập luận quân ta quen chiến trận, quân đối phương sợ đi xa. Full đưa thêm trận Đông Quan năm 1285 mà ngữ cảnh và các nguồn gắn nhãn không xác nhận. NaiveRAG gán văn bia chùa Khai Nghiêm cho Trần Quốc Tuấn, trong khi dòng ký tên tại tài liệu 039 ghi Trương Hán Siêu.

- `VPO_03_doc_023` — «sạch được bụi Hồ. Nếu nay họn chúng lại sang thì quản linh của ta đã quen chiến, trận, mà quân linh của chúng thì sợ phải đi xa, hơn nữa lại đã chờn về thất bại của nhà nhau Hằng và Quán (?), nên không còn lòng nào chiến đấu nữa, Cứ ý thần xem ra thì đánh»
- `VPO_03_doc_039` · ngoài danh sách tham chiếu — «kiêm Thiêm tri nội mật viện sự, chường bao từ kim ngư đại nha thủy trương hán siêu thắng phủ kỳ DỊCH NGHĨA VĂN BIA CHÙA KHAI-NGHIÊM (4) Tượng giáo (-) đặt ra là đề đạo Phật dùng là rín phương tiện tế độ chúng sinh, chỉnh vi muốn khiến cho những kê ngụ mà không giác ngò,»

| Hệ thống | Ngữ cảnh truy xuất (trích) | Câu trả lời (trích) |
|---|---|---|
| Full | trước quân xâm lược. Trần Quốc Tuấn là nhân vật đưa ra chiến lược trong kháng chiến, Trần Khánh Dư là nhà văn, sử gia ghi chép về kháng | quan: - Chiến thắng ở trận Đông Quan (1285): Trần Quốc Tuấn là người đưa ra chiến lược "Binh thường thuận" (tức là |
| NaiveRAG | Nhàn Tông PHIÊN ÂM: KHAI NGHIÊM TỰ BÍ KÝ Tượng giáo do thiết, nãi phù đồ thi dộ nhìn phương, liện. Cái dục sử ngu nhì vô trì, mê nhi | VPO_03?  1. Văn bản "Khai Nghiêm Tự Bí Ký" – Trần Quốc Tuấn - Vai trò lãnh đạo: Trần Quốc Tuấn là một trong những nhà |

Full khớp 3/4 ý và NaiveRAG khớp 2/4. Cả hai giám khảo chọn NaiveRAG. Đoạn về Khai Nghiêm đã được NaiveRAG lấy từ tài liệu 039 ngoài tập tham chiếu. Tên tác phẩm đúng vẫn có thể đi kèm tác giả sai. Cần chấm riêng quan hệ tác giả–văn bản và kiểm tra các chi tiết được model bổ sung.

## q_078 · Thêm chuỗi nhãn vẫn thiếu chứng cứ khảo đính

*Các ghi chú khảo đính văn bản trong VPO_03 chỉ ra những vấn đề gì về bài trùng tác giả (như Thiên Trường hành cung, Tiết sơn, Tĩnh Bang cảnh vật) và các bộ thư tịch nền dùng để đối chiếu?*

Chú thích 024 dựa vào ĐVSKTT và TTTPHT để quy bài thơ về Thiên Trường cho Trần Thánh Tông năm 1289. Đoạn 013 ghi trường hợp trùng với thơ Trần Quang Khải. Cả Full và w/o Chain đều bỏ qua mốc 1289 và tên Trần Quang Khải.

- `VPO_03_doc_024` — «sau trận thắng quản Nguyên lần thứ ba, vào tháng Năm năm: Kỷ sửu (1289), Thượng hoàng (Thánh Tông) về thăm Thiên-trường và làm bài này, TTTPHT cũng chép vào thơ của Trần Thánh Tông Chúng tôi theo ĐVSKTT và TTTPHT một nghìn cây quit và bảo con rằng»
- `VPO_03_doc_013` — «bài thơ đưới nhiều đề tài và nhiều thể loại, trong dỏ có một bài Tịnh-bang cảnh vật?3 Hộ 5 tổ trùng với bài Đề dã thự K?27 gỗ của Trần Quang Khải 15, 4, và bài Tít sơn khả hơi 13 ư T với thơ Trần Thái Tông 3R x X - Phần thứ ba gồm một bài Thượng sĩ hành trạng»

| Hệ thống | Ngữ cảnh truy xuất (trích) | Câu trả lời (trích) |
|---|---|---|
| Full | [L2 ／ Mục tiêu] TRÙNG TU Văn học và tư tưởng Hán–Việt thời trung đại là lĩnh vực nghiên cứu tích hợp về văn học, sử học | đề về trùng tác giả và tính giao thoa văn hóa  1.1. Tính trùng tác giả trong văn học Hán–Việt trung đại - Các tác phẩm |
| w/o Chain | [L2 ／ Mục tiêu] TRÙNG TU Văn học và tư tưởng Hán–Việt thời trung đại là lĩnh vực nghiên cứu tích hợp về văn học, sử học | từ Thiên Trường hành cung của Tống), Tiết sơn (trùng tác từ Tiết sơn của Tống), và Tĩnh Bang cảnh vật (trùng |

Cả hai ngữ cảnh mở bằng TRÙNG TU. Dù Full có 3.132 token ước tính so với 938 khi bỏ Chain, cả hai đều thiếu mốc 1289. Bản bỏ Chain gán các bài cho đời Tống, Full nói chung về giao thoa văn hóa. Hai giám khảo cùng chọn Full. Một ưu tiên tương đối chưa đủ chứng minh Chain khôi phục được chứng cứ cần thiết.

## q_007 · Kiểm tra giả thuyết gộp nhầm tên do OCR

*Biến cố chính trị và cảnh ngộ giáng trích hoặc thời loạn đã định hình tâm thế sáng tác của các văn nhân từ thời Đường–Tống đến Nguyễn Du, Đinh Nhật Thận, Kỳ Đồng như thế nào?*

Tiểu dẫn về Nguyễn Du kể việc gặp lại nữ nghệ sĩ sau nhiều biến cố và khi nhan sắc đã tàn. Đây là chi tiết có thể dùng để nối biến động thời cuộc với cảm thức về thân phận. Full chuyển sang các thể thơ, NaiveRAG dành nhiều chỗ cho Tô Thức.

- `VPO_01_doc_022` — «kịp đi thì nhuôm bệnh rồi từ-trần Bài này ông thuật lại chuyện một nữ nghệ-sĩ từng gặp thủa thiêu-thời, rồi trải - bao chính-biên, ông lại tái. ngộ vào mây chục năm sau, vào lúc ông đã luông tuổi, mà cô cẩm nhan-sắc cũng đã tàn-tạ Người đẹp Thăng-Long Họ»

| Hệ thống | Ngữ cảnh truy xuất (trích) | Câu trả lời (trích) |
|---|---|---|
| Full | [L3 ／ Mục tiêu] TỪ THƠ Loại hình thơ ca thời Lý–Trần là lĩnh vực tích hợp văn học, sử học và triết lý, bao gồm nhiều thể | chất phản ánh hiện thực, như thơ cuồng phong, thơ Từ, và thơ nhã ái. - Thể loại thơ cuồng phong được phát triển |
| NaiveRAG | [Đoạn 1 ／ VPO_02 ／ VPO_02_doc_004 ／ Phần một: Khái niệm, đặc điểm và thể loại từ tại Đông Á] thoát khỏi âm nhạc, thành một thể thơ | kỳ biến động chính trị - Tô Thức (thời Nam Tống): Tô Thức sống trong thời kỳ biến động chính trị lớn khi nhà Tống |

Kiểm toán đồ thị có cặp gộp đúng TRẦN THẢI TÔNG → TRẦN THÁI TÔNG và cặp nhầm NGUYỄN DỮ → NGUYỄN DU. Không thấy Nguyễn Dữ hoặc Nguyễn Du trong hai ngữ cảnh theo phép tìm tên có dấu, cho phép dấu nối. Chưa có đường dẫn từ cạnh gộp nhầm đến câu trả lời này. Chỉ kết luận thiếu ví dụ về Nguyễn Du, chưa quy lỗi cho OCR.

## Hướng kiểm chứng và cải tiến

- **Tên riêng và tác giả (q_080, q_075, q_007).** Lưu liên kết từ nhãn đến đoạn gốc. Đối chiếu tên với thời đại, tác phẩm và vai trò trước khi gộp hoặc sinh. Đo riêng tỷ lệ gán đúng tác giả trên tập kiểm tra thủ công.
- **Chi tiết bị bỏ sót (q_061, q_078).** Thử bổ sung đoạn nguồn cho từng nhãn dưới cùng giới hạn token. So sánh số quan hệ người–lời nói và tác giả–tác phẩm được khôi phục.
- **Đáp án mở (q_082).** Khi phát hiện ý ngoài danh sách, ghi riêng bằng chứng và mức chắc chắn. Giữ điểm Step 4 để so sánh với kết quả đã công bố trong repo.

Các đề xuất trên chưa qua thực nghiệm. Có thể tra lại bản ghi bằng qid trong [bộ câu hỏi](../../data/eval/questions.jsonl), [kết quả suy luận](../inference/) và [phiếu chấm](../evaluation/). Các cặp gộp tên lấy từ [kiểm toán đồ thị](../graph/graph_analysis_report.md).
