# LM40 — Đánh giá 24 câu nhóm B của bộ dữ liệu CV04

AI chấm ba phương pháp trên 24 câu. Một thành viên chấm thêm 6 câu. Hai bên trùng 65/75 nhãn dữ kiện và 5/6 lựa chọn tổng thể. [Xem phân tích](../../docs/HUMAN_EVALUATION.md) và [kết quả đối chiếu](../agreement.json).

## Kết quả

| Phương pháp | Đủ / 99 | Thiếu / 99 | Sai / 99 | Được AI chọn / 24 |
|---|---:|---:|---:|---:|
| NaiveRAG | 3 | 76 | 20 | 5 |
| Full | 0 | 69 | 30 | 2 |
| Hybrid | 8 | 71 | 20 | 8 |

Còn 9 câu hòa. Chỉ q_061, q_062, q_067 và q_068 có ít nhất một cụm đạt Đủ ở một trong ba phương pháp. Toàn bộ lượt Đủ tập trung ở hai tập VPO_01 và VPO_02. Chưa đủ căn cứ để suy rộng thứ hạng ra ngoài bộ này.

Ở q_082, nhắc tên sách và sứ thần khác không đáp ứng cụm về Mạc Đĩnh Chi đi sứ năm 1308. Ở q_074, nêu đúng 49 bài thơ và các năm khắc in vẫn chưa đủ nếu bỏ sót người khảo đính. Điểm khớp từ khóa và số cụm Đủ đo hai điều khác nhau. Một câu trả lời có thể chứa nhiều chi tiết đúng mà vẫn thiếu một phần của từng cụm.

## Cách đọc kết quả

- Đọc 72 câu trả lời đã lưu của ba phương pháp cho 24 câu CV04 Group B. Tên phương pháp được thay bằng A/B/C theo thứ tự thay đổi theo câu. AI đã biết một số kết quả trước đó và cách viết có thể gợi ý hệ thống.
- Đối chiếu với 99 key_facts trong data/eval/eval_questions.jsonl. Đủ khi bao quát ý chính và những chi tiết cần thiết của cả cụm, chấp nhận diễn đạt tương đương. Thiếu bao gồm cả đúng một phần lẫn không nhắc đến. Sai khi có mâu thuẫn về nội dung liên quan như nhầm người, niên đại hoặc sự kiện. Ưu tiên Sai nếu vừa thiếu vừa mâu thuẫn.
- Mỗi câu có một lựa chọn tổng thể dựa vào tính chính xác, mức độ đáp ứng và sự rõ ràng. Hòa nếu không phân biệt được một bản tốt nhất, kể cả khi cả ba đều kém. Lựa chọn tương đối không chứng nhận câu trả lời đúng.
- Mỗi đoạn trích dưới đây minh họa một phần nguồn được gắn với câu hỏi, giữ nguyên lỗi OCR, chuẩn hóa khoảng trắng. Không phải mọi chi tiết lịch sử đều đã được xác minh độc lập. Nhãn chỉ áp dụng cho các cụm tham chiếu, không đếm hết phát biểu sai ngoài danh sách.

[Dữ liệu chi tiết](ai_review.json) · [Câu hỏi và dữ kiện](../../data/eval/eval_questions.jsonl) · [Văn bản CV04](../../data/processed/corpus_docs.jsonl) · [Câu trả lời gốc](../../outputs/inference/)

## q_061 · VPO_01

Trong hai thiên truyện lấy từ Tả Khâu Minh ở đầu sách Hán Văn Tinh Túy (Tử Sản dặn con phép trị dân và Thiệu Công can vua cấm dị nghị), quan điểm dùng khoan hòa với uy vũ và ví von miệng dân như dòng sông được trình bày cụ thể ra sao?

A = Full · B = Hybrid · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trịnh Tử Sản dặn con là Thái Thúc rằng chỉ kẻ có đức mới dùng khoan hòa, còn lại phải dùng chính sách mạnh. | Thiếu | Đủ | Thiếu |
| Tử Sản ví chính sách mạnh như lửa làm dân sợ ít chết, còn khoan nhu như nước làm dân nhờn nên chết nhiều. | Thiếu | Đủ | Thiếu |
| Thái Thúc ban đầu dùng khoan hồng khiến trộm cướp nổi lên, sau phải đem quân tiễu trừ mới lập lại trật tự. | Thiếu | Thiếu | Thiếu |
| Khi Chu Lệ Vương sai thuật sĩ nước Vệ giết người dị nghị, dân không dám nói mà chỉ nhìn nhau bằng mắt. | Thiếu | Thiếu | Thiếu |
| Thiệu Công can rằng ngừa miệng dân khó và nguy hơn ngừa đê vỡ, cần khơi thông cho dân phát biểu; Lệ Vương không nghe nên ba năm sau bị lưu vong. | Thiếu | Thiếu | Thiếu |

**AI chọn Hybrid**. B nêu đúng điều kiện dùng khoan hòa và ví dụ lửa, nước nhưng thiếu diễn biến ban đầu của nạn cướp. C giải thích được đê vỡ, thiếu kết cục sau ba năm và tên Thái Thúc.

> VPO_01_doc_001 — …cho dân phục còn thì không gì bằng chính-sách mạnh như lửa cháy, dân trông là sợ, nên ít kẻ chết vì lửa Nước mềm yếu, dân ưa…

## q_062 · VPO_01

Câu chuyện người đàn bà khóc mộ bên núi Thái Sơn trong Lễ ký và truyện Bổ xà giả thuyết của Liễu Tông Nguyên đã chứng minh luận điểm gì về chính sách hà khắc và sưu thuế, đồng thời nêu những chi tiết tiêu biểu nào?

A = Full · B = NaiveRAG · C = Hybrid

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trong thiên trích Lễ ký, Khổng Tử qua núi Thái Sơn sai Tử Lộ hỏi người đàn bà khóc bên mộ. | Thiếu | Sai | Đủ |
| Cha chồng, chồng và con của người đàn bà đều chết vì cọp, nhưng bà vẫn ở lại vì nơi đó không có chính sách hà khắc. | Sai | Thiếu | Đủ |
| Trong Bổ xà giả thuyết, Liễu Tông Nguyên kể vùng Vĩnh Châu có thứ rắn đen văn trắng cực độc nhưng dùng làm thuốc chữa bệnh phong và nhọt. | Thiếu | Thiếu | Thiếu |
| Triều đình cho miễn thuế đối với người mỗi năm bắt nộp hai con rắn. | Thiếu | Thiếu | Thiếu |
| Họ Tưởng chấp nhận nghề bắt rắn nguy hiểm qua ba đời vì nỗi khổ thuế má còn nặng nề và độc hại hơn rắn độc. | Sai | Sai | Sai |

**AI chọn Hybrid**. C trích đủ đoạn hỏi đáp về cọp, nhưng phần diễn giải cho rằng cả ba đời đều chết, trái ngay với đoạn trích. B đổi họ Tưởng thành làng Tưởng.

> VPO_01_doc_006 — …Người đàn-bà liền trả lời rằng: «Đúng thế. Ngày trước cha chồng tôi chết vì cọp chồng tôi chết vì cọp, nay con tôi lại chết vì…

## q_063 · VPO_01

Hai tác gia đời Tống là Phạm Trọng Yêm (trong Nhạc Dương lâu ký) và Âu Dương Tu (trong Vi quân nan) có tiểu sử quan lộ và tư tưởng chính trị – nhân sinh nổi bật gì được ghi lại trong Hán Văn Tinh Túy?

A = Hybrid · B = NaiveRAG · C = Full

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Phạm Trọng Yêm (tự Hy Văn) từng giữ chức Khu mật viện phó sứ, Tham tri chính sự và khiến quân Tây Hạ kiêng sợ khi trấn thủ Diên An. | Thiếu | Thiếu | Sai |
| Trong Nhạc Dương lâu ký viết nhân dịp Đằng Tử Kinh sửa lầu Nhạc Dương, Phạm Trọng Yêm nêu châm ngôn lo trước cái lo và vui sau cái vui của thiên hạ. | Thiếu | Thiếu | Thiếu |
| Âu Dương Tu (1007–1072), tự Vĩnh Thúc, hiệu Lục nhất cư sĩ, làm đến Binh bộ thượng thư rồi rút lui vì bất đồng với Vương An Thạch. | Sai | Thiếu | Thiếu |
| Trong Vi quân nan, Âu Dương Tu khẳng định điều khó nhất của làm vua là thuật dùng người vừa tin cậy vừa hợp lòng dân. | Thiếu | Thiếu | Sai |
| Bài Vi quân nan dẫn chứng Triệu vương bỏ Liêm Pha, bất chấp can ngăn của Lạn Tương Như để dùng Triệu Quát dẫn đến bại vong. | Thiếu | Thiếu | Thiếu |

**AI chọn NaiveRAG**. B nêu hai chức vụ và châm ngôn lo trước vui sau, thiếu Diên An và việc sửa lầu. C hiểu sai Vi quân nan, cả ba bỏ chuyện Liêm Pha.

> VPO_01_doc_017 — …trọng-dụng, bỗ làm khu-mật-viện phó-sứ sau lên chức tham-tri chính-sự. Phạm khi còn là tú-tài thường có câu tỏ chí: u Kẻ…

## q_064 · VPO_01

Các thiên truyện ngụ ngôn và nghị luận Trung Hoa cổ điển như Thủ chu đãi thố, Tái ông thất mã, Bốc cư và Mại cam giả ngôn phản ánh những bài học triết lý gì?

A = Hybrid · B = Full · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trong Thủ chu đãi thố của Hàn Phi Tử, người cày ruộng nước Tống bỏ cày giữ gốc cây chờ thỏ đâm đầu chết nên bị thiên hạ chê cười. | Sai | Sai | Sai |
| Tái ông thất mã (sách Hoài Nam tử của Lưu An) minh họa lẽ họa phúc chuyển hóa qua chuyện mất ngựa, được ngựa tốt, con ngã gãy chân rồi thoát chết ngoài chiến trận. | Sai | Thiếu | Thiếu |
| Trong Bốc cư, quan bói Trịnh Chiêm Doãn từ chối gieo quẻ cho Khuất Nguyên và khuyên ông tự hành xử theo lương tâm liêm chính. | Thiếu | Sai | Sai |
| Trong Mại cam giả ngôn, Lưu Cơ dùng hình ảnh quả cam Hàng Châu vỏ vàng đẹp nhưng trong thối mốc để phúng dụ bọn quan lại hư danh bất tài. | Thiếu | Sai | Thiếu |

**AI chọn Hòa**. A và B biến cụm từ trong truyện thành tên người, C diễn giải chuyện chờ thỏ thành lòng yêu thương. Không bản nào trình bày trọn bốn truyện.

> VPO_01_doc_008 — …liêu chết xông ra giữ làng.. ### Tác phẩm: GIỮ GỐC CÂY ĐỢI THỎ (THỦ CHU ĐÃI THỐ) (Trang PDF 85–86) [Phiên âm Hán–Việt] Tống…

## q_065 · VPO_01

Hoàn cảnh sáng tác của các danh tác Đường văn trong Hán Văn Tinh Túy gồm Đằng Vương các tự (Vương Bột), Thạch Hào lại (Đỗ Phủ), Bài phú cung A-Phòng (Đỗ Mục) và Thư mừng Vương Tham Nguyên bị cháy nhà (Liễu Tông Nguyên) có gì đáng chú ý?

A = Full · B = NaiveRAG · C = Hybrid

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Vương Bột năm 19 tuổi nhân đường đi Giao Châu thăm cha đã dự tiệc ở gác Đằng Vương của đô đốc Diêm Bá Dư và viết bài tựa nổi tiếng ngay tại chỗ. | Thiếu | Sai | Thiếu |
| Đỗ Phủ (sinh năm 712) viết bài Thạch Hào lại sau khi chứng kiến nỗi thống khổ của dân gian trong loạn An Lộc Sơn. | Thiếu | Thiếu | Thiếu |
| Đỗ Mục nổi danh từ năm 18 tuổi với Bài phú cung A-Phòng trước khi đỗ tiến sĩ năm 26 tuổi đời Đường Văn Tông. | Thiếu | Thiếu | Thiếu |
| Liễu Tông Nguyên viết thư chúc mừng Vương Tham Nguyên cháy nhà vì cho rằng mất hết tài sản là cơ hội tôi luyện để làm nên sự nghiệp lớn. | Sai | Thiếu | Sai |

**AI chọn Hòa**. A và C gán tác phẩm cho Túc-Hạ. B đặt Vương Bột sau năm 907 và không nêu loạn An Lộc Sơn. Cả ba thiếu hai mốc tuổi của Đỗ Mục.

> VPO_01_doc_011 — …tuổi, một hôm vào ngày mồng 9 tháng 9 Vương tử An nhân đi Giao châu thăm cha làm thái-thú ở đó, tiện đường qua huyện Nam-xương, gặp…

## q_066 · VPO_01

Ba tác phẩm của các tác gia Việt Nam ở phần cuối Hán Văn Tinh Túy (Chuyện cô Cầm của Nguyễn Du, Thu dạ lữ hoài ngâm của Đinh Nhật Thận, Thu dạ hoài ngâm của Kỳ Đồng) ghi nhận những thông tin tiểu sử và đặc điểm nghệ thuật nào?

A = NaiveRAG · B = Full · C = Hybrid

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Nguyễn Du (sinh năm 1765) viết Cầm giả dẫn kể lại cuộc tái ngộ bi thương với người nữ nghệ sĩ đàn khúc Cung Phụng ở Thăng Long sau biến cố Tây Sơn. | Sai | Sai | Sai |
| Đinh Nhật Thận (sinh năm 1814) bị giam lỏng ở Huế do liên đới tình nghi với cuộc khởi nghĩa của Cao Bá Quát. | Thiếu | Sai | Thiếu |
| Thu dạ lữ hoài ngâm của Đinh Nhật Thận có đặc điểm dùng chữ Hán nhưng viết theo thể song thất lục bát. | Thiếu | Thiếu | Thiếu |
| Kỳ Đồng (Nguyễn Văn Cẩm) gửi gắm chí khí trung nghĩa và hoài bão khởi nghĩa cứu nước trong bài Thu dạ hoài ngâm. | Thiếu | Thiếu | Thiếu |

**AI chọn Hybrid**. C có năm sinh và việc đi sứ, nhưng gọi tác phẩm là truyện ngắn. A nhầm nội dung với bệnh cuối đời, B đổi Cầm thành Cám. Cả ba thiếu song thất lục bát.

> VPO_01_doc_024 — …Đặc-điểm bài này là viết bằng chữ Hán, mà theo thẻ song thất lục-bát là một thể riêng của quốc-âm. một thi-sĩ đời Đường có…

## q_067 · VPO_02

Thể loại từ có nguồn gốc, cơ chế sáng tác (từ yến nhạc đến từ phổ), đặc điểm ngôn ngữ và hệ thống sách tổng kết đời Thanh ra sao theo Phần một của sách Thể Loại Từ Việt Nam Thời Trung Đại?

A = Full · B = Hybrid · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Từ (khúc tử từ, thi dư, trường đoản cú) ban đầu sáng tác bằng cách điền lời vào bản yến nhạc có sẵn (ỷ thanh điền từ), sau khi nhạc thất truyền chuyển sang án phổ điền từ. | Sai | Đủ | Đủ |
| Về phong cách ngôn ngữ, từ đối lập với thơ qua các mệnh đề như thi cương từ nhu, thi trang từ mị và ưa phô diễn vẻ đẹp giàu sang (dĩ phú vi mĩ). | Thiếu | Thiếu | Thiếu |
| Thời Thanh có hai bộ sách cách luật lớn là Từ luật của Vạn Thụ (660 điệu, hơn 1180 thể) và Khâm định từ phổ (826 điệu, 2306 thể). | Thiếu | Thiếu | Thiếu |
| Bộ Từ lâm chính vận của Qua Tải khái quát hệ thống vần của từ thành 19 bộ vận để tránh nhầm với cách gieo vần của thơ. | Thiếu | Thiếu | Thiếu |

**AI chọn NaiveRAG**. C phân biệt ỷ thanh và án phổ, nêu đúng số điệu và thể của hai sách, nhưng thiếu Vạn Thụ và 19 bộ vận. B ngắt ngay sau số quyển.

> VPO_02_doc_002 — …điệu, 1180 thể. Khâm định từ phổ thống kê được 826 điệu, 2306 thể. Gần đây, trong cuốn Trung Hoa từ luật do Hồ Ánh Tiên biên soạn,…

## q_068 · VPO_02

Sách Thể Loại Từ Việt Nam Thời Trung Đại đề xuất những tiêu chí nhận dạng nào để phân biệt tác phẩm từ Việt Nam với thơ cổ phong hoặc các thể khác, và tập Nguyễn Hoàng Trung thi tạp tập phân loại từ như thế nào?

A = Hybrid · B = NaiveRAG · C = Full

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Tiêu chí cốt lõi để xác định bài từ là phải có tên từ điệu được ghi nhận trong từ phổ/từ luật, hoặc thuộc từ tập chuyên biệt đúng thể thức. | Đủ | Sai | Sai |
| Các bài có nhan đề chứa chữ như Cung từ, Xuân từ, Thu từ hoặc điệu Liễu chi, Trúc chi không tự động được coi là từ nếu sai cách luật. | Đủ | Đủ | Thiếu |
| Những tên gọi khác như trường đoản cú hay nhạc chương vẫn phải kiểm tra cách luật cụ thể trước khi xếp vào thể loại từ. | Đủ | Đủ | Thiếu |
| Phần Thi dư trong Nguyễn Hoàng Trung thi tạp tập gồm 22 bài từ phân thành 4 loại: Đơn điệu tiểu lệnh, Song điệu tiểu lệnh, Trung điệu và Trường điệu. | Sai | Thiếu | Sai |

**AI chọn Hybrid**. A giải thích cả ngoại lệ từ tập và yêu cầu kiểm tra cách luật, nhưng lấy nhầm ví dụ cho phần Thi dư. B loại quá rộng trường hợp thiếu tên điệu.

> VPO_02_doc_011 — …“phỏng theo thể từ thời Đường - Tống” phân làm 4 loại: Đơn điệu tiểu lệnh, Song điệu tiếu lệnh, Trung điệu và Trường điệu. Phần…

## q_069 · VPO_02

Tác phẩm từ sớm nhất hiện còn của Việt Nam là bài nào, do ai sáng tác trong hoàn cảnh nào, và sách đã khảo biện việc hiệu đính tên điệu của bài này qua các thư tịch ra sao?

A = NaiveRAG · B = Full · C = Hybrid

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Ngô Chân Lưu (933–1011, hiệu Khuông Việt đại sư, thế hệ thứ tư dòng thiền Quan Bích) sáng tác bài từ sớm nhất Việt Nam năm 987 để tiễn sứ Tống Lý Giác. | Sai | Sai | Sai |
| Tác phẩm được ghi trong Thiền uyển tập anh và Đại Việt sử ký toàn thư (không ghi tên điệu). | Thiếu | Thiếu | Thiếu |
| Bản Thiền uyển tập anh thời Lê chép là Ngọc lang quy, bản thời Nguyễn chép nhầm thành Vương lang quy (chữ Ngọc rụng một dấu chấm). | Thiếu | Thiếu | Sai |
| Do thời kỳ đầu chưa có từ đề riêng mà dùng tên từ điệu gắn với nội dung đưa tiễn theo tích Lưu Thần – Nguyễn Triệu, tác giả hiệu chỉnh tên điệu đúng là Nguyễn lang quy. | Thiếu | Sai | Sai |

**AI chọn NaiveRAG**. A nhận ra Ngô Chân Lưu, năm 987 và Nguyễn lang quy nhưng gán nhầm triều đại, thiếu việc tiễn Lý Giác. C coi dị bản là hai tác phẩm.

> VPO_02_doc_001 — …quy của Khuông Việt đại SƯ Ngô Chân LƯU, sáng tác năm 987 nhân dịp tiễn sứ giả nhà Tống là Lý Giác về nước. Từ đó, thể loại này…

## q_070 · VPO_02

Việc sử dụng thể loại từ trong văn xuôi truyền kỳ của Đoàn Thị Điểm khác gì so với Nguyễn Dữ và Cù Hựu, đồng thời Phạm Thái có đóng góp đặc biệt gì cho thể loại từ ở Việt Nam?

A = NaiveRAG · B = Full · C = Hybrid

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Cù Hựu dùng 16 bài từ trong Tiễn đăng tân thoại, nhưng Nguyễn Dữ không sử dụng bất kỳ bài từ nào trong Truyền kì mạn lục. | Sai | Sai | Sai |
| Đoàn Thị Điểm (1705–1748) sử dụng 6 bài từ trong Truyền kì tân phả: 5 bài trong Vân Cát thần nữ truyện và 1 bài từ Bích Câu kì ngộ kí. | Thiếu | Sai | Sai |
| Phạm Thái (1777–1813, tác giả Sơ kính tân trang) là tác giả hiếm hoi sáng tác từ hoàn toàn bằng chữ Nôm. | Thiếu | Thiếu | Thiếu |
| Các bài từ Nôm của Phạm Thái viết theo điệu Tây giang nguyệt và Nhất tiễn mai trong truyện thơ Sơ kính tân trang. | Thiếu | Thiếu | Thiếu |

**AI chọn Hòa**. A và C đều cho Nguyễn Dữ dùng từ. B nhầm từ với từ ngữ, sai thời Đoàn Thị Điểm. Không bản nào nêu hai điệu từ Nôm của Phạm Thái.

> VPO_02_doc_026 — …Phạm Thái là tác giả hiêm hoi sáng tác từ hoàn toàn băng chữ Nôm, và đồng thời cũng là những tác phẩm từ hết sức điêu luyện, giàu…

## q_071 · VPO_02

Những sáng tác từ gắn với hoạt động bang giao đi sứ nhà Thanh của cha con Phan Huy Ích, Phan Huy Chú và sáng tác ứng chế của Nguyễn Thuật dưới triều Nguyễn có đặc điểm gì?

A = Hybrid · B = Full · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Phan Huy Ích (1751–1822) còn 11 bài từ trong Dụ Am ngâm tập phục vụ ngoại giao Tây Sơn–Thanh, gồm 1 bài gửi Phúc Khang An và 10 bài chúc thọ Càn Long 80 tuổi. | Sai | Thiếu | Thiếu |
| Phan Huy Chú (1782–1840) sáng tác 8 bài từ kèm 8 bài thơ (16 bài) vịnh Tiêu Tương bát cảnh trong Hoa thiều ngâm lục khi đi sứ năm 1826. | Thiếu | Thiếu | Thiếu |
| Nguyễn Thuật (1842–1911) còn 1 bài từ điệu Niệm Nô kiều họa thơ ngự chế của vua Tự Đức. | Sai | Sai | Sai |
| Bài từ của Nguyễn Thuật còn lưu giữ lời châu phê của vua Tự Đức về phép phân câu mở đầu bảy chữ trong điệu Niệm Nô kiều. | Thiếu | Thiếu | Thiếu |

**AI chọn Hòa**. A giữ được mốc 1826 nhưng sai năm sinh hai tác giả. B có tám bài từ nhưng gán sử ký cho Nguyễn Thuật. C nhắc Tiêu Tương song bỏ lời châu phê như hai bản kia.

> VPO_02_doc_010 — …- 1840) sáng tác nhân dịp đi sứ sang nhà Thanh năm 1825 - 18261. Trong sách có 8 bài từ, vịnh tám cảnh đẹp vùng Tiêu Tương, Trung…

## q_072 · VPO_02

Hoạt động sáng tác, sưu tầm và lý luận từ học trong hoàng tộc nhà Nguyễn thế kỷ XIX với các nhân vật Miên Thẩm, Miên Trinh, Miên Khoan và vua Tự Đức được sách phục dựng như thế nào?

A = Full · B = Hybrid · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Miên Thẩm (1819–1870, Tùng Thiện vương) sáng tác tập Cổ duệ từ gồm 104 đề mục, 114 bài và từng được tạp chí Từ học quý san ở Trung Quốc in năm 1936. | Thiếu | Thiếu | Sai |
| Hoàng tử thứ 33 Nguyễn Miên Khoan (Tử Dụ) từng soạn Lật Viên điền từ và cuốn Từ thoại duy nhất được ghi nhận của người Việt nhưng nay đã thất truyền. | Thiếu | Thiếu | Sai |
| Miên Trinh trong Vi Dã hợp tập xác nhận vua Tự Đức từng sáng tác từ và có bài Từ tuyển bạt gửi nhà vua. | Thiếu | Thiếu | Thiếu |
| Phụ lục 1 giới thiệu hai tác phẩm lý luận của Miên Trinh là Thi từ hợp nhạc sớ và Dữ Trọng Cung luận điền từ thư. | Thiếu | Thiếu | Thiếu |

**AI chọn Hybrid**. B liên kết đúng Tử Dụ với hai tác phẩm và nêu lời bạt, thiếu tình trạng thất truyền của Từ thoại và hai bài trong phụ lục. C lẫn từ với từ điển.

> VPO_02_doc_012 — …trong cổ duệ từ của Miên Thẩm, ở đề mục thứ 6 có bài Đề Lật Viên điền từ quyển hậu “Điền từ” là thuật ngữ từ học, chỉ việc sáng…

## q_073 · VPO_03

Cuộc đời chính trị, bi kịch gia tộc và những đóng góp văn hóa – Thiền học của vua Trần Cảnh (Trần Thái Tông) được trình bày như thế nào trong Thơ Văn Lý – Trần Tập II?

A = NaiveRAG · B = Hybrid · C = Full

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trần Cảnh (1218–1277) nhận nhường ngôi từ Lý Chiêu Hoàng năm 1226 và là vị vua đầu tiên của triều Trần. | Sai | Thiếu | Thiếu |
| Bi kịch năm 1237 khi Trần Thủ Độ ép Trần Cảnh lấy vợ Trần Liễu để lại nỗi khắc khoải sâu sắc trong tác phẩm Khóa hư lục. | Sai | Thiếu | Thiếu |
| Trần Thái Tông đặt nền móng xây dựng chế độ thi cử và trực tiếp lãnh đạo thắng lợi cuộc kháng chiến chống quân Mông Cổ lần thứ nhất năm 1257. | Thiếu | Thiếu | Thiếu |
| Ông để lại nhiều trước tác Thiền học như Khóa hư lục, tựa kinh Kim cương tam muội và hình thức Niêm tụng kệ theo kết cấu Cử–Niêm–Tụng. | Thiếu | Thiếu | Thiếu |

**AI chọn Hybrid**. B nhận diện vị vua đầu triều và một số trước tác, thiếu năm nhận ngôi và bi kịch 1237. A có mốc 1257 và thi cử nhưng không nêu rõ thắng lợi, nhầm quan hệ gia đình. C gọi Trần Tung là con.

> VPO_03_doc_001 — …giữa bai người không được lâu dài: vì chậm có cou, năm 1237, Trần Thủ Độ ép Trần Cảnh giáng Chiêu Thiên Mỹ - Vợ Trần Liễu Pháp,…

## q_074 · VPO_03

Thân thế, vai trò quân sự – ngoại giao và cấu trúc bộ Thượng sĩ ngữ lục của Trần Tung (Tuệ Trung Thượng Sĩ) được khảo cứu ra sao?

A = Full · B = Hybrid · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trần Tung là con Trần Liễu, anh Hoàng hậu Nguyên Thánh Thiên Cảm, được Trần Thái Tông phong tước Hưng Ninh vương sau năm 1251. | Thiếu | Thiếu | Thiếu |
| Trong kháng chiến chống Nguyên–Mông, ông từng cùng Trần Quốc Tuấn đuổi Thoát Hoan năm 1285 và thực hiện mưu kế ngoại giao đánh lừa giặc ở lần thứ ba. | Sai | Thiếu | Thiếu |
| Bộ Thượng sĩ ngữ lục gồm ba phần (ngữ lục/công án do Pháp Loa ghi lại và Trần Nhân Tông khảo đính; 49 bài thơ; hành trạng và bài tán) được khắc in các năm 1683, 1763, 1903. | Sai | Thiếu | Thiếu |
| Mỗi công án của Trần Tung thường gồm ba phần Cử – Luận – Tụng để bác bỏ lô-gic thông thường và khơi mở trực giác Thiền. | Thiếu | Thiếu | Thiếu |

**AI chọn Hybrid**. B có 49 bài thơ và ba lần khắc in, thiếu vai trò khảo đính và kết cấu công án. A phủ nhận tham chiến, C không xác định được cha là Trần Liễu.

> VPO_03_doc_018 — …lại, Tràn Nhân Tòng - X. khảo đinh (ý), Phần thứ hai gồm 49 bài thơ đưới nhiều đề tài và nhiều thể loại, trong dỏ có một bài…

## q_075 · VPO_03

Vai trò lãnh đạo và đường lối kháng chiến chống Nguyên–Mông của Trần Quốc Tuấn và vua Trần Nhân Tông thể hiện qua những sự kiện và văn bản nào trong VPO_03?

A = NaiveRAG · B = Hybrid · C = Full

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trần Quốc Tuấn (sinh khoảng 1232, con Trần Liễu, thụ phong ở Vạn Kiếp) làm Tiết chế thống lĩnh quân đội thắng Nguyên–Mông năm 1285 và 1287–1288. | Sai | Thiếu | Sai |
| Đường lối quân sự của Hưng Đạo vương coi dân là nền tảng xã tắc và chủ động rút lui chiến lược khỏi Thăng Long để tạo thời cơ phản công. | Thiếu | Thiếu | Thiếu |
| Trong Đáp quốc vương tặc thế chi vấn, Trần Quốc Tuấn khẳng định quân ta đã quen chiến trận còn quân giặc ngại đường xa và mất tinh thần nên tất thắng. | Thiếu | Thiếu | Thiếu |
| Trần Nhân Tông (sinh 1258, lên ngôi 1279) tổ chức hội nghị Diên Hồng, thực hiện chính sách nới sức dân và sáng lập Thiền phái Trúc Lâm. | Thiếu | Thiếu | Sai |

**AI chọn Hybrid**. B nhắc Diên Hồng và chính sách trọng dân, thiếu rút khỏi Thăng Long và lý lẽ về thế giặc. A lẫn Hưng Ninh với Hưng Đạo, C đưa Đống Đa vào 1285.

> VPO_03_doc_033 — …khỏi chiến tranh, ông đã có sáng kiến triệu tập hội nghị Diên-hông "vợ, phát động tinh thần yêu nước, q sát Thát o của toàn dân,…

## q_076 · VPO_03

Hai vị tổ kế tục Thiền phái Trúc Lâm sau Trần Nhân Tông là Pháp Loa và Huyền Quang được ghi nhận những dữ kiện tiểu sử, giáo lý và văn nghiệp nào?

A = NaiveRAG · B = Full · C = Hybrid

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Pháp Loa tên thật Đồng Kiên Cương (sinh năm Giáp Thân tại Chí Linh), được Trần Nhân Tông nhận làm đệ tử Thiện Lai và năm 1308 trao y bát làm tổ thứ hai Trúc Lâm. | Sai | Thiếu | Sai |
| Pháp Loa trông coi xây dựng viện Quỳnh Lâm, chùa Thanh Mai và san dịch, in ấn nhiều kinh sách cùng ngữ lục của Trần Tung và Trần Nhân Tông. | Thiếu | Thiếu | Thiếu |
| Huyền Quang tên thật Lý Đạo Tái (mất năm 1334), từng đỗ đầu khoa thi hội, làm quan Viện nội hàn và tiếp sứ Bắc trước khi xuất gia theo Pháp Loa làm tổ thứ ba. | Sai | Thiếu | Thiếu |
| Huyền Quang hiện còn 24 bài thơ (trong đó có Yên Tử sơn am cư, Ngọ thụy), được Lê Quý Đôn ngợi khen ý tinh tế và phóng khoáng. | Thiếu | Thiếu | Thiếu |

**AI chọn Full**. B xếp đúng thứ tự hai vị tổ và nhận ra Lý Đạo Tái nhưng thiếu sự kiện 1308. A tự đảo thứ tự, C cho Pháp Loa mất trước khi nhận y bát.

> VPO_03_doc_050 — …sau Thiện Lai trở thành một học trò xuất sắc, và đến năm 1308 thì được Nhân Tông đổi tên, là Pháp Loa và trao y bát, trở thành vị…

## q_077 · VPO_03

Triều đại Trần Minh Tông và các trí thức văn thần thời Trung Trần gồm Đoàn Nhữ Hài, Phạm Ngộ, Mạc Đĩnh Chi có những điểm chuyển biến nào về tư tưởng trị nước, sự nghiệp và trước tác?

A = Hybrid · B = Full · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trần Minh Tông (1300–1357) làm vua 15 năm (1314–1329) và làm Thượng hoàng 28 năm, chủ trương đề cao Nho học, không xuất gia và đẩy mạnh nông nghiệp. | Sai | Sai | Thiếu |
| Đoàn Nhữ Hài được trọng dụng từ khi còn là sinh viên năm 1299, lập công ở Chiêm Thành, giữ chức Hành khiển và hy sinh trong trận đánh phía Tây. | Thiếu | Thiếu | Thiếu |
| Phạm Ngộ (hiệu Liêu Khê, gốc họ Chúc) nổi tiếng thanh liêm dưới triều Minh Tông và hiện còn 8 bài thơ giàu thi vị cô đọng. | Thiếu | Thiếu | Thiếu |
| Mạc Đĩnh Chi đỗ Trạng nguyên năm 1304 (Hưng Long thứ 12) và sang sứ nhà Nguyên năm 1308 nổi tiếng liêm khiết, ứng đối tài trí. | Thiếu | Thiếu | Thiếu |

**AI chọn Hòa**. A và B sai niên đại trị vì. C không nêu 1304 và 1308, lặp chuyện đi Chiêm Thành cho nhiều người. Không bản nào nêu tám bài thơ Phạm Ngộ.

> VPO_03_doc_060 — …(4-IX-1300), mất ngày 19 tháng Hai năm Đình dậu (10-III-1357). Thuở nhỏ, vua cha sợ ông khó nuôi như các hoàng tử khác nên Trần…

## q_078 · VPO_03

Các ghi chú khảo đính văn bản trong VPO_03 chỉ ra những vấn đề gì về bài trùng tác giả (như Thiên Trường hành cung, Tiết sơn, Tĩnh Bang cảnh vật) và các bộ thư tịch nền dùng để đối chiếu?

A = Hybrid · B = Full · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trong Thượng sĩ ngữ lục của Trần Tung có bài Tĩnh Bang cảnh vật trùng với Trần Quang Khải và bài Tứ sơn trùng với Trần Thái Tông. | Thiếu | Thiếu | Thiếu |
| Bài Chơi hành cung Thiên Trường từng bị Hoàng Việt thi tuyển gán cho Trần Nhân Tông, nhưng ĐVSKTT ghi do Thượng hoàng Trần Thánh Tông làm năm 1289. | Thiếu | Thiếu | Thiếu |
| Tác phẩm Thích thị bảo đỉnh hành trì quốc ngữ văn bia ghi tên Huyền Quang nhưng được nhóm biên soạn khảo chứng là ngụy tác. | Thiếu | Thiếu | Thiếu |
| Việc khảo đính VPO_03 dựa trên đối chiếu chéo nhiều thư tịch như ĐVSKTT, Việt âm thi tập, Toàn Việt thi lục và Thượng sĩ ngữ lục. | Thiếu | Thiếu | Thiếu |

**AI chọn Hòa**. A và C đi sang chuyện dịch bài ký tháp, B nêu hiện tượng chung. Cả ba thiếu cặp tác giả cụ thể, mốc 1289 và trường hợp ngụy tác.

> VPO_03_doc_034 — …thắng quản Nguyên lần thứ ba, vào tháng Năm năm: Kỷ sửu (1289), Thượng hoàng (Thánh Tông) về thăm Thiên-trường và làm bài này,…

## q_079 · CROSS

Các tác phẩm và trước tác văn học Phật giáo Việt Nam xuất hiện trong cả VPO_02 (Ngô Chân Lưu) và VPO_03 (Trần Thái Tông, Tuệ Trung Thượng Sĩ, Pháp Loa) nối tiếp nhau ra sao về dòng truyền thừa và gắn kết với triều đình?

A = Full · B = Hybrid · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trong VPO_02, Khuông Việt đại sư Ngô Chân Lưu thuộc thế hệ thứ tư dòng thiền Quan Bích, giữ chức Tăng thống thời Đinh và sáng tác bài từ ngoại giao Nguyễn lang quy năm 987. | Sai | Thiếu | Thiếu |
| Trong VPO_03, vua Trần Thái Tông (1218–1277) vừa trị quốc kháng chiến vừa soạn Khóa hư lục và Niêm tụng kệ. | Sai | Thiếu | Thiếu |
| Tuệ Trung Thượng Sĩ Trần Tung vừa lập công trong kháng chiến chống Nguyên–Mông vừa ảnh hưởng trực tiếp tới Thiền phái Trúc Lâm của Trần Nhân Tông. | Thiếu | Thiếu | Thiếu |
| Đệ nhị tổ Pháp Loa (nhận y bát năm 1308) kết nối di sản bằng việc ghi chép và khắc in tác phẩm của Trần Tung và Trần Nhân Tông. | Thiếu | Sai | Thiếu |

**AI chọn NaiveRAG**. C nêu dòng Quan Bích, chức Tăng thống và bài tiễn sứ nhưng thiếu năm 987. A gọi Trần Thái Tông là vua Lý, B nhầm dòng truyền thừa của Pháp Loa.

> VPO_02_doc_013 — …học, được vua Đinh Tiên Hoàng mời về Hoa Lư, phong làm Tăng thống, ban hiệu là Khuông Việt đại sư. Ồng được triều đình đặc biệt…

## q_080 · CROSS

So sánh tư tưởng trị quốc và vai trò của lòng dân giữa các tác phẩm cổ văn Trung Hoa trong VPO_01 (Tử Sản, Thiệu Công, Âu Dương Tu) với đường lối chính trị của triều Trần trong VPO_03 (Trần Quốc Tuấn, Trần Nhân Tông, Trần Minh Tông)?

A = Full · B = Hybrid · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trong VPO_01, Tử Sản đề xuất kết hợp khoan hòa và uy vũ, Thiệu Công ví cấm dân nói như ngăn sông và Âu Dương Tu nhấn mạnh không được bỏ mặc lòng dân khi dùng người. | Sai | Sai | Sai |
| Trong VPO_03, Trần Quốc Tuấn xác định dân là nền tảng của xã tắc làm cơ sở cho chiến lược kháng chiến chống Nguyên–Mông. | Thiếu | Sai | Thiếu |
| Vua Trần Nhân Tông hiện thực hóa tinh thần thân dân qua hội nghị Diên Hồng và chủ trương khoan hòa, nới sức dân. | Thiếu | Thiếu | Thiếu |
| Vua Trần Minh Tông tiếp tục bảo vệ dân qua việc giải quyết tranh chấp, đòi vương hầu trả ruộng lấn chiếm và đẩy mạnh Nho học. | Thiếu | Thiếu | Thiếu |

**AI chọn Full**. A còn liên hệ Hịch tướng sĩ với đoàn kết kháng chiến nhưng đồng nhất Thiệu Công với Tôn Tử. B lặp lời dặn con cho nhiều người, C diễn giải sai ví dụ lửa. Không bản nào nêu đủ cả ba tác giả.

> VPO_01_doc_001 — …luôn luôn phải trọng / Có đức thì hãy dụng khoan hòa, / Lòng dân mến-phục sâu-xa. Bằng không, uy-vũ vẫn là phép hay. «Như lửa đỏ,…

## q_081 · CROSS

Vấn đề chuyển hóa và Việt hóa các thể loại văn học gốc Trung Hoa (song thất lục bát, truyền kỳ, từ chữ Nôm, thơ Đường luật/Thiền) được phản ánh như thế nào qua các dẫn chứng cụ thể trong cả VPO_01, VPO_02 và VPO_03?

A = Full · B = NaiveRAG · C = Hybrid

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| VPO_01 ghi nhận Đinh Nhật Thận viết bài Thu dạ lữ hoài ngâm bằng chữ Hán nhưng theo thể thơ quốc âm song thất lục bát. | Thiếu | Thiếu | Thiếu |
| VPO_02 cho thấy quá trình Việt hóa thể từ từ chữ Hán (Ngô Chân Lưu, Đoàn Thị Điểm) đến sáng tác hoàn toàn bằng chữ Nôm của Phạm Thái trong Sơ kính tân trang. | Thiếu | Thiếu | Thiếu |
| Cũng trong VPO_02, từ chịu ảnh hưởng Tống từ và Tiễn đăng tân thoại (16 bài từ của Cù Hựu) được Đoàn Thị Điểm biến đổi vào Truyền kì tân phả. | Thiếu | Thiếu | Thiếu |
| VPO_03 thể hiện sự tiếp biến hình thức Niêm tụng kệ và thơ Thiền Trung Hoa thành tiếng nói tự chủ văn hóa của dòng Thiền Trúc Lâm và thi đàn nhà Trần. | Thiếu | Thiếu | Thiếu |

**AI chọn Hòa**. B và C tập trung vào từ tập Trung Hoa, A đi sang từ vựng. Cả ba không minh họa đúng các trường hợp Đinh Nhật Thận, Phạm Thái và Trúc Lâm.

> VPO_02_doc_026 — …Phạm Thái là tác giả hiêm hoi sáng tác từ hoàn toàn băng chữ Nôm, và đồng thời cũng là những tác phẩm từ hết sức điêu luyện, giàu…

## q_082 · CROSS

Các tác phẩm và câu chuyện về ngoại giao, đi sứ phương Bắc (nhà Tống, Nguyên, Thanh) hoặc tiếp đón sứ thần xuất hiện ở những tác gia nào qua VPO_02 và VPO_03, và gắn với sự kiện gì?

A = Hybrid · B = Full · C = NaiveRAG

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Ở VPO_02, Ngô Chân Lưu soạn Nguyễn lang quy năm 987 tiễn sứ Tống Lý Giác; Phan Huy Ích soạn 11 bài từ bang giao Tây Sơn–Thanh (1789–1790). | Thiếu | Thiếu | Thiếu |
| Cũng trong VPO_02, Phan Huy Chú soạn 8 bài từ Tiêu Tương bát cảnh khi đi sứ Thanh năm 1826, và Nguyễn Thuật từng làm Chánh sứ sang Thanh. | Thiếu | Thiếu | Thiếu |
| Ở VPO_03, Trạng nguyên Mạc Đĩnh Chi đi sứ nhà Nguyên năm 1308 ứng đối xuất sắc làm tăng quốc thể Đại Việt. | Thiếu | Thiếu | Thiếu |
| VPO_03 còn ghi nhận Huyền Quang từng làm ở Viện nội hàn giữ việc tiếp sứ Bắc và Trần Thái Tông từng giả dạng lái buôn sang đất Tống. | Thiếu | Thiếu | Thiếu |

**AI chọn Hòa**. A và C tập trung vào Lý Tề Hiền, Lê Quang Viện. B nói về Ngô Thì Hương. Không bản nào nêu sứ mệnh Mạc Đĩnh Chi năm 1308 hay đủ một cụm sự kiện tham chiếu.

> VPO_03_doc_066 — …liêm khiết, thắng thắn, làm quan nhưng vẫn nghèo. Năm 1308 đi sứ nguyên, nhiều lần bị thử tài nhưng đều ứng đối trôi chảy, tỏ…

## q_083 · CROSS

Các tác gia Đường–Tống nổi tiếng như Tô Thức (Tô Đông Pha), Âu Dương Tu, Phạm Trọng Yêm, Liễu Tông Nguyên xuất hiện với tư cách và góc nhìn khác nhau thế nào giữa VPO_01 (với tư cách tác giả văn tuyển) và VPO_02 (trong diễn ngôn phê bình từ học)?

A = NaiveRAG · B = Hybrid · C = Full

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| Trong VPO_01, Liễu Tông Nguyên, Phạm Trọng Yêm và Âu Dương Tu được tuyển trực tiếp tác phẩm tản văn, ký và nghị luận cùng tiểu sử chi tiết. | Sai | Thiếu | Sai |
| Âu Dương Tu trong VPO_01 được giới thiệu thuộc nhóm tám nhà giỏi cổ văn thời Đường–Tống. | Thiếu | Thiếu | Thiếu |
| Trong VPO_02, Tô Thức (phái Hào phóng) được đối chiếu cùng điệu Niệm Nô kiều nhưng bị Trần Ứng Hành và Trần Sư Đạo chê là lấy thơ làm từ. | Thiếu | Thiếu | Thiếu |
| Ở Phụ lục 1 của VPO_02, Miên Trinh nhắc đến Liễu, Âu, Tô, Hàn để bàn về mối quan hệ giữa văn cổ điển tải đạo và thể loại từ. | Thiếu | Thiếu | Thiếu |

**AI chọn Hòa**. A có cụm dĩ thi vi từ nhưng nhầm thời Liễu Tông Nguyên như C. B gần như chỉ nói về Tô Thức. Không bản nào nêu hai nhà phê bình hoặc ý Miên Trinh.

> VPO_02_doc_004 — …tác từ, việc này được các nhà luận từ gọi là thỉ vỉ từ (Lấy thơ làm từ). - Trần Sư Đạo 1053 1102: Hậu Sơn thi thoại. “Dĩ thi vi…

## q_084 · CROSS

So sánh phương pháp chú giải, khảo dị văn bản và kiểm chứng thư tịch giữa ba công trình VPO_01, VPO_02 và VPO_03 qua các ví dụ cụ thể trong corpus?

A = NaiveRAG · B = Hybrid · C = Full

| Dữ kiện tham chiếu | A | B | C |
|---|---|---|---|
| VPO_01 (Lãng Nhân) tổ chức văn bản gồm tiểu dẫn tác giả/sách, phiên âm đối chiếu dịch nghĩa từng đoạn, bản dịch thơ và chú thích điển cố. | Thiếu | Thiếu | Sai |
| VPO_02 (Phạm Văn Ánh) tập trung giám định tên điệu từ và sửa lỗi sao chép qua truyền bản như hiệu chỉnh Nguyễn lang quy hay đối chiếu châu phê Tự Đức. | Thiếu | Thiếu | Sai |
| VPO_03 (Nguyễn Huệ Chi chủ biên) tách riêng mục Khảo đính liệt kê dị bản từ nhiều bộ thư tịch cổ và loại trừ bài trùng hoặc ngụy tác. | Sai | Sai | Sai |
| Cả VPO_02 và VPO_03 đều lấy các bộ chính sử, thiền sử chung như Đại Việt sử ký toàn thư và Thiền uyển tập anh làm nguồn kiểm chứng gốc. | Thiếu | Thiếu | Thiếu |

**AI chọn NaiveRAG**. A chỉ ra việc so sánh cách luật và nhắc Thiền uyển tập anh, nhưng cũng như B đã lẫn cấu trúc công án với khảo dị. C phủ nhận việc phân tích dị bản ở VPO_03.

> VPO_02_doc_014 — …cưỡi bè sao. Dịch theo nguyên điệu: ### Tác phẩm: Điệu Nguyễn lang quy (Nguyễn lang quy) (Trang PDF 136–137) [Phiên âm…
