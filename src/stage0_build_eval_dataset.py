"""Build and validate the 84-question Vietnamese evaluation dataset (`data/eval/eval_questions.jsonl`).

Structure aligned with `docs/TagRAG_Research_Plan.md` and TagRAG Appendix C:
- Group A (`q_001`..`q_060`, 60 Global QA questions):
  5 user personas x 4 tasks x 3 questions each, spanning VPO_01 (12), VPO_02 (15),
  VPO_03 (15), and CROSS-book synthesis (18).
- Group B (`q_061`..`q_084`, 24 Grounded Multi-fact QA questions):
  6 VPO_01 + 6 VPO_02 + 6 VPO_03 + 6 CROSS, each equipped with a strictly
  corpus-grounded `reference_answer` (90-220 words) and 4-6 atomic `key_facts`
  for ROUGE-L, BERTScore, and Key-Fact Recall evaluation.

Usage:
    python3 src/stage0_build_eval_dataset.py --build --verify
    python3 src/stage0_build_eval_dataset.py --verify
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus_docs.jsonl"
DEFAULT_OUT_PATH = PROJECT_ROOT / "data" / "eval" / "eval_questions.jsonl"

PERSONAS = [
    "Nhà nghiên cứu văn học trung đại Việt Nam",
    "Giảng viên giảng dạy văn học Hán–Nôm bậc đại học",
    "Học giả nghiên cứu lịch sử tư tưởng Nho–Phật–Đạo Đông Á",
    "Biên tập viên chuyên khảo & dịch giả văn bản cổ",
    "Sinh viên cao học viết luận văn về thể loại và thi pháp cổ điển",
]

TASKS = [
    "Tổng hợp tư tưởng & chủ đề xuyên văn bản",
    "So sánh thể loại, thi pháp & bút pháp nghệ thuật",
    "Khái quát bối cảnh lịch sử–xã hội & chân dung tác giả",
    "Ứng dụng cho giảng dạy, khảo cứu văn bản & biên soạn chuyên khảo",
]

# Group A: 5 personas x 4 tasks x 3 questions = 60 questions
# Scope totals in Group A: VPO_01=12, VPO_02=15, VPO_03=15, CROSS=18.
GROUP_A_SPECS: list[dict[str, Any]] = [
    # --- Persona 1: Nhà nghiên cứu văn học trung đại Việt Nam ---
    # Task 1: Tổng hợp tư tưởng & chủ đề xuyên văn bản (VPO_02, VPO_03, CROSS)
    {
        "persona_idx": 0, "task_idx": 0, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_001", "VPO_02_doc_014", "VPO_02_doc_016", "VPO_02_doc_023", "VPO_02_doc_030"],
        "question": "Sự chuyển biến chủ đề trong sáng tác thể loại từ Việt Nam từ thế kỷ X đến thế kỷ XIX diễn ra như thế nào qua các tác giả tiêu biểu từ Ngô Chân Lưu đến thời Nguyễn?",
    },
    {
        "persona_idx": 0, "task_idx": 0, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_002", "VPO_03_doc_018", "VPO_03_doc_038", "VPO_03_doc_050", "VPO_03_doc_054"],
        "question": "Tư tưởng nhập thế và tinh thần tự cường dân tộc hòa quyện với triết lý Thiền tông ra sao trong thơ văn các vua, tướng lĩnh và thiền sư đời Trần?",
    },
    {
        "persona_idx": 0, "task_idx": 0, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_023", "VPO_02_doc_016", "VPO_02_doc_026", "VPO_03_doc_038"],
        "question": "Tinh thần nhân bản và ý thức về thân phận con người được phản ánh khác nhau ra sao giữa văn xuôi Hán văn cổ điển, sáng tác từ thời Lê–Nguyễn và thơ văn thời Trần?",
    },
    # Task 2: So sánh thể loại, thi pháp & bút pháp nghệ thuật (VPO_01, VPO_02, CROSS)
    {
        "persona_idx": 0, "task_idx": 1, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_001", "VPO_01_doc_013", "VPO_01_doc_017", "VPO_01_doc_024"],
        "question": "Bút pháp tự sự, nghị luận và trữ tình kết hợp với nhau như thế nào trong các thể tản văn, phú, ký và ngâm khúc Hán văn cổ điển?",
    },
    {
        "persona_idx": 0, "task_idx": 1, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_002", "VPO_02_doc_003", "VPO_02_doc_008", "VPO_02_doc_026"],
        "question": "Những đặc trưng thi pháp nào khu biệt thể loại từ với thơ cổ phong và thơ cận thể trong đời sống văn học trung đại Việt Nam và Đông Á?",
    },
    {
        "persona_idx": 0, "task_idx": 1, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_024", "VPO_02_doc_026", "VPO_03_doc_012"],
        "question": "Quá trình Việt hóa hình thức và ngôn ngữ diễn ra ra sao khi đặt cạnh nhau bài ngâm chữ Hán theo thể song thất lục bát, từ chữ Nôm và kệ tụng Thiền tông?",
    },
    # Task 3: Khái quát bối cảnh lịch sử–xã hội & chân dung tác giả (VPO_01, VPO_03, CROSS)
    {
        "persona_idx": 0, "task_idx": 2, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_015", "VPO_01_doc_017", "VPO_01_doc_023", "VPO_01_doc_025"],
        "question": "Biến cố chính trị và cảnh ngộ giáng trích hoặc thời loạn đã định hình tâm thế sáng tác của các văn nhân từ thời Đường–Tống đến Nguyễn Du, Đinh Nhật Thận, Kỳ Đồng như thế nào?",
    },
    {
        "persona_idx": 0, "task_idx": 2, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_002", "VPO_03_doc_032", "VPO_03_doc_038", "VPO_03_doc_061"],
        "question": "Bối cảnh ba lần kháng chiến chống Nguyên–Mông và những biến động nội bộ triều đình đã tác động thế nào tới chân dung tác gia hoàng tộc và võ tướng đời Trần?",
    },
    {
        "persona_idx": 0, "task_idx": 2, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_023", "VPO_02_doc_023", "VPO_02_doc_026", "VPO_03_doc_056", "VPO_03_doc_067"],
        "question": "Vai trò của giới trí thức và sứ thần trong hoạt động bang giao, giữ gìn quốc thể qua nhiều triều đại Việt Nam được thể hiện như thế nào qua các tư liệu khảo cứu?",
    },
    # Task 4: Ứng dụng cho giảng dạy, khảo cứu văn bản & biên soạn chuyên khảo (VPO_02, VPO_03, CROSS)
    {
        "persona_idx": 0, "task_idx": 3, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_008", "VPO_02_doc_011", "VPO_02_doc_012", "VPO_02_doc_014"],
        "question": "Nhà nghiên cứu cần thiết lập hệ tiêu chí định danh và khảo dị văn bản nào khi phân loại các bài từ Việt Nam bị chép lẫn trong các thi tập chữ Hán?",
    },
    {
        "persona_idx": 0, "task_idx": 3, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_018", "VPO_03_doc_035", "VPO_03_doc_054", "VPO_03_doc_067"],
        "question": "Những vấn đề tồn nghi về tác giả và dị bản trong tuyển tập thơ văn Lý–Trần đặt ra nguyên tắc xử lý văn bản học nào cho người biên soạn?",
    },
    {
        "persona_idx": 0, "task_idx": 3, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_006", "VPO_02_doc_001", "VPO_03_doc_018", "VPO_03_doc_035"],
        "question": "Khi biên soạn tổng tập văn học trung đại, các soạn giả đối chiếu thư tịch cổ sử và khắc bản truyền thế như thế nào để phục nguyên văn bản và niên đại?",
    },

    # --- Persona 2: Giảng viên giảng dạy văn học Hán–Nôm bậc đại học ---
    # Task 1: Tổng hợp tư tưởng & chủ đề xuyên văn bản (VPO_01, VPO_03, CROSS)
    {
        "persona_idx": 1, "task_idx": 0, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_001", "VPO_01_doc_002", "VPO_01_doc_006", "VPO_01_doc_015", "VPO_01_doc_018"],
        "question": "Hệ thống bài học về phép trị quốc, đạo làm vua và thái độ lắng nghe dân tình trong tuyển tập Hán văn cổ điển gồm những luận điểm cốt lõi nào?",
    },
    {
        "persona_idx": 1, "task_idx": 0, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_032", "VPO_03_doc_033", "VPO_03_doc_038", "VPO_03_doc_061"],
        "question": "Quan niệm lấy dân làm gốc, khoan sức dân và đoàn kết quân dân đời Trần triển khai qua những văn bản chính luận và thơ ca nào trong giáo trình?",
    },
    {
        "persona_idx": 1, "task_idx": 0, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_001", "VPO_01_doc_002", "VPO_01_doc_018", "VPO_03_doc_032", "VPO_03_doc_038"],
        "question": "Làm thế nào để giảng giải mối liên hệ kế thừa và sáng tạo giữa tư tưởng dân bản Nho gia Trung Hoa với đường lối thân dân của vương triều Trần?",
    },
    # Task 2: So sánh thể loại, thi pháp & bút pháp nghệ thuật (VPO_01, VPO_02, VPO_03)
    {
        "persona_idx": 1, "task_idx": 1, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_008", "VPO_01_doc_009", "VPO_01_doc_015", "VPO_01_doc_020"],
        "question": "Nghệ thuật dùng truyện ngụ ngôn, ẩn dụ và đối thoại trào phúng để phê phán thói hư tật xấu quan trường trong văn xuôi cổ điển vận hành ra sao?",
    },
    {
        "persona_idx": 1, "task_idx": 1, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_002", "VPO_02_doc_004", "VPO_02_doc_005", "VPO_02_doc_032"],
        "question": "Đặc điểm cấu trúc trường đoản cú, thanh luật và hai phong cách Uyển ước đối lập Hào phóng trong thể loại từ được minh họa giảng dạy qua những bài mẫu nào?",
    },
    {
        "persona_idx": 1, "task_idx": 1, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_011", "VPO_03_doc_012", "VPO_03_doc_026"],
        "question": "Đặc trưng kết cấu công án, niêm tụng kệ và cách sử dụng nghịch lý phi duy lý trong văn học Thiền tông đời Trần khác biệt gì so với thơ trữ tình thông thường?",
    },
    # Task 3: Khái quát bối cảnh lịch sử–xã hội & chân dung tác giả (VPO_02, VPO_03, CROSS)
    {
        "persona_idx": 1, "task_idx": 2, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_016", "VPO_02_doc_023", "VPO_02_doc_028", "VPO_02_doc_030"],
        "question": "Vị thế và đóng góp của các tác giả nữ, danh nho đi sứ và hoàng thân triều Nguyễn trong bức tranh lịch sử từ học Việt Nam có gì nổi bật?",
    },
    {
        "persona_idx": 1, "task_idx": 2, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_018", "VPO_03_doc_050", "VPO_03_doc_051", "VPO_03_doc_061"],
        "question": "Quá trình hình thành, truyền thừa qua ba vị tổ phái Trúc Lâm cùng sự chuyển dịch từ sùng Phật sang đề cao Nho học cuối thời Trần diễn ra ra sao?",
    },
    {
        "persona_idx": 1, "task_idx": 2, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_010", "VPO_01_doc_011", "VPO_02_doc_004", "VPO_02_doc_005", "VPO_03_doc_002"],
        "question": "Các giai đoạn lịch sử Đường, Tống của văn học Trung Hoa gắn kết trực tiếp với những mốc tiếp biến thể loại và thi liệu nào trong văn học Việt Nam trung đại?",
    },
    # Task 4: Ứng dụng cho giảng dạy, khảo cứu văn bản & biên soạn chuyên khảo (VPO_01, VPO_02, CROSS)
    {
        "persona_idx": 1, "task_idx": 3, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_001", "VPO_01_doc_011", "VPO_01_doc_017", "VPO_01_doc_023"],
        "question": "Khi thiết kế bài giảng song ngữ Hán–Việt từ nguồn văn tuyển có cả phiên âm, dịch nghĩa và dịch thơ, giảng viên cần lưu ý khai thác giá trị của từng lớp văn bản như thế nào?",
    },
    {
        "persona_idx": 1, "task_idx": 3, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_006", "VPO_02_doc_008", "VPO_02_doc_030", "VPO_02_doc_035"],
        "question": "Sinh viên ngành Hán–Nôm cần dựa vào những bộ từ phổ, từ vận và khái niệm âm nhạc cổ nào để đọc hiểu đúng cách luật một bài từ cổ?",
    },
    {
        "persona_idx": 1, "task_idx": 3, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_017", "VPO_01_doc_023", "VPO_02_doc_014", "VPO_03_doc_026"],
        "question": "Hệ thống điển cố, chú giải xuất xứ và tiểu sử tác gia trong các bộ hợp tuyển nên được tích hợp vào giáo trình đại học theo phương pháp sư phạm nào?",
    },

    # --- Persona 3: Học giả nghiên cứu lịch sử tư tưởng Nho–Phật–Đạo Đông Á ---
    # Task 1: Tổng hợp tư tưởng & chủ đề xuyên văn bản (VPO_01, VPO_03, CROSS)
    {
        "persona_idx": 2, "task_idx": 0, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_007", "VPO_01_doc_008", "VPO_01_doc_009", "VPO_01_doc_016", "VPO_01_doc_017"],
        "question": "Biện chứng giữa họa và phúc, quy luật biến dịch và triết lý xử thế trước thời cuộc của Nho gia, Pháp gia, Đạo gia biểu hiện thế nào trong các thiên cổ văn?",
    },
    {
        "persona_idx": 2, "task_idx": 0, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_002", "VPO_03_doc_026", "VPO_03_doc_051"],
        "question": "Các phạm trù bản thể luận Thiền học như chân tâm, vô thường, phàm thánh bất nhị và hữu hữu được luận giải hệ thống ra sao trong trước tác Lý–Trần?",
    },
    {
        "persona_idx": 2, "task_idx": 0, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_017", "VPO_02_doc_014", "VPO_02_doc_036", "VPO_03_doc_002", "VPO_03_doc_018"],
        "question": "Mối quan hệ dung hợp hay đối thoại giữa lý tưởng hành đạo nhập thế của Nho giáo với tinh thần giải thoát, tự tại của Phật giáo thể hiện như thế nào qua ba bộ sách?",
    },
    # Task 2: So sánh thể loại, thi pháp & bút pháp nghệ thuật (VPO_02, VPO_03, CROSS)
    {
        "persona_idx": 2, "task_idx": 1, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_003", "VPO_02_doc_030", "VPO_02_doc_035", "VPO_02_doc_036"],
        "question": "Mâu thuẫn thẩm mỹ giữa quan niệm Nho gia truyền thống coi văn để tải đạo với nhu cầu biểu đạt tình cảm riêng tư của thể loại từ được các nhà từ luận lý giải ra sao?",
    },
    {
        "persona_idx": 2, "task_idx": 1, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_002", "VPO_03_doc_012", "VPO_03_doc_018", "VPO_03_doc_051"],
        "question": "Ngôn ngữ thuyết pháp trong kinh tự, phổ thuyết, kệ tụng và ngữ lục thời Trần có sự khác biệt gì về phương thức truyền đạt chân lý giác ngộ?",
    },
    {
        "persona_idx": 2, "task_idx": 1, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_009", "VPO_01_doc_020", "VPO_02_doc_035", "VPO_03_doc_026"],
        "question": "Vai trò của lối diễn đạt ẩn dụ, nghịch ngôn và hoạt kê trong việc chuyển tải triết lý nhân sinh ở văn xuôi cổ điển, từ luận và ngữ lục Thiền học có gì tương đồng và khác biệt?",
    },
    # Task 3: Khái quát bối cảnh lịch sử–xã hội & chân dung tác giả (VPO_01, VPO_02, VPO_03)
    {
        "persona_idx": 2, "task_idx": 2, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_004", "VPO_01_doc_007", "VPO_01_doc_008", "VPO_01_doc_018"],
        "question": "Hình tượng kẻ sĩ giữ khí tiết độc lập trước quyền uy quân vương thời Chiến Quốc đến Đường–Tống–Minh được khắc họa qua những nhân vật lịch sử nào?",
    },
    {
        "persona_idx": 2, "task_idx": 2, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_014", "VPO_02_doc_023", "VPO_02_doc_026", "VPO_02_doc_030"],
        "question": "Sự chuyển dịch tầng lớp tác giả viết từ ở Việt Nam từ cao tăng thế kỷ X đến văn thần Tây Sơn–Nguyễn và hoàng thân thế kỷ XIX gắn với bối cảnh tư tưởng thời đại nào?",
    },
    {
        "persona_idx": 2, "task_idx": 2, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_002", "VPO_03_doc_018", "VPO_03_doc_038", "VPO_03_doc_061"],
        "question": "Chuyển biến cán cân quyền lực tư tưởng từ Phật giáo Trúc Lâm sang Nho học quan phương từ triều Trần Thái Tông đến triều Trần Minh Tông diễn ra như thế nào?",
    },
    # Task 4: Ứng dụng cho giảng dạy, khảo cứu văn bản & biên soạn chuyên khảo (VPO_01, VPO_03, CROSS)
    {
        "persona_idx": 2, "task_idx": 3, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_006", "VPO_01_doc_008", "VPO_01_doc_009", "VPO_01_doc_018"],
        "question": "Phần tiểu dẫn nguồn gốc thư tịch và tiểu sử tác giả trong bộ Hán văn cổ tuyển giúp định vị bối cảnh học phái như thế nào khi nghiên cứu lịch sử tư tưởng?",
    },
    {
        "persona_idx": 2, "task_idx": 3, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_006", "VPO_03_doc_026", "VPO_03_doc_051"],
        "question": "Các chú giải thuật ngữ Phật học như tam muội, bát thức, tứ niệm xứ, hữu hữu đóng vai trò gì trong việc hệ thống hóa từ điển triết học Thiền Việt Nam?",
    },
    {
        "persona_idx": 2, "task_idx": 3, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_017", "VPO_02_doc_014", "VPO_02_doc_035", "VPO_03_doc_050"],
        "question": "Xây dựng chuyên khảo về Tam giáo đồng nguyên ở Việt Nam có thể trích xuất và đối chiếu những lớp tư liệu gốc nào từ ba công trình trên?",
    },

    # --- Persona 4: Biên tập viên chuyên khảo & dịch giả văn bản cổ ---
    # Task 1: Tổng hợp tư tưởng & chủ đề xuyên văn bản (VPO_01, VPO_02, CROSS)
    {
        "persona_idx": 3, "task_idx": 0, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_010", "VPO_01_doc_015", "VPO_01_doc_023", "VPO_01_doc_025"],
        "question": "Sợi dây chủ đề xuyên suốt gắn kết bi kịch dân sinh, nỗi niềm hoài cố hương và chí khí ưu thời mẫn thế trong các bài văn thơ Hán–Việt cổ điển là gì?",
    },
    {
        "persona_idx": 3, "task_idx": 0, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_014", "VPO_02_doc_023", "VPO_02_doc_028", "VPO_02_doc_032"],
        "question": "Các chức năng xã hội đa dạng của sáng tác từ Việt Nam từ ngoại giao bang giao, ngự chế cung đình đến du lãm phong cảnh và ghi chép tâm tình được thể hiện ra sao?",
    },
    {
        "persona_idx": 3, "task_idx": 0, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_011", "VPO_01_doc_017", "VPO_02_doc_028", "VPO_03_doc_035", "VPO_03_doc_064"],
        "question": "Cảm hứng trước thiên nhiên sông núi và lầu đài mang ý nghĩa ký thác hoài bão chính trị hay tâm cảnh siêu thoát như thế nào qua các tác phẩm Việt Nam và Trung Hoa?",
    },
    # Task 2: So sánh thể loại, thi pháp & bút pháp nghệ thuật (VPO_01, VPO_02, CROSS)
    {
        "persona_idx": 3, "task_idx": 1, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_001", "VPO_01_doc_013", "VPO_01_doc_015", "VPO_01_doc_023"],
        "question": "Kỹ thuật chuyển dịch cùng một nguyên tác chữ Hán sang nhiều thể thơ Việt như lục bát, song thất lục bát hay thất ngôn tạo ra hiệu ứng thẩm mỹ khác biệt ra sao?",
    },
    {
        "persona_idx": 3, "task_idx": 1, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_016", "VPO_02_doc_026", "VPO_02_doc_030", "VPO_02_doc_032"],
        "question": "Khó khăn của việc dịch theo nguyên điệu một bài từ chữ Hán sang tiếng Việt so với dịch nghĩa tự do là gì xét trên thanh điệu, cú thức và gieo vần?",
    },
    {
        "persona_idx": 3, "task_idx": 1, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_024", "VPO_02_doc_016", "VPO_03_doc_035", "VPO_03_doc_054"],
        "question": "So sánh cấu trúc đối xứng, nhịp điệu và phương pháp giữ thần thái nguyên tác giữa các bản dịch thơ từ nguồn cổ văn, từ điệu và thơ Thiền Lý–Trần?",
    },
    # Task 3: Khái quát bối cảnh lịch sử–xã hội & chân dung tác giả (VPO_02, VPO_03, CROSS)
    {
        "persona_idx": 3, "task_idx": 2, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_012", "VPO_02_doc_030", "VPO_02_doc_035", "VPO_02_doc_036"],
        "question": "Mạng lưới giao lưu xướng họa, phê bình và sưu tập từ học giữa các hoàng thân triều Nguyễn như Miên Thẩm, Miên Trinh, Miên Khoan và vua Tự Đức diễn ra thế nào?",
    },
    {
        "persona_idx": 3, "task_idx": 2, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_056", "VPO_03_doc_061", "VPO_03_doc_064", "VPO_03_doc_067"],
        "question": "Chân dung thế hệ trí thức khoa bảng và văn thần thời Trần Anh Tông – Trần Minh Tông như Đoàn Nhữ Hài, Phạm Ngộ, Mạc Đĩnh Chi nổi bật ở những phẩm chất nào?",
    },
    {
        "persona_idx": 3, "task_idx": 2, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_023", "VPO_02_doc_023", "VPO_02_doc_028", "VPO_03_doc_002", "VPO_03_doc_067"],
        "question": "Dấu ấn văn hóa Trung Hoa trong nhận thức và bút pháp của các trí thức Việt Nam khi trực tiếp đi sứ hoặc giao lưu văn học qua các thời kỳ được phản ánh ra sao?",
    },
    # Task 4: Ứng dụng cho giảng dạy, khảo cứu văn bản & biên soạn chuyên khảo (VPO_01, VPO_02, VPO_03)
    {
        "persona_idx": 3, "task_idx": 3, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_010", "VPO_01_doc_017", "VPO_01_doc_023", "VPO_01_doc_024"],
        "question": "Quy cách trình bày song song nguyên âm Hán–Việt, dịch xuôi sát nghĩa, dịch thơ và chú thích điển tích tạo nên giá trị chuẩn mực nào cho ấn bản phổ cập?",
    },
    {
        "persona_idx": 3, "task_idx": 3, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_001", "VPO_02_doc_008", "VPO_02_doc_014", "VPO_02_doc_032"],
        "question": "Kinh nghiệm hiệu đính sai sót tự dạng chữ Hán và ngắt cú thức qua truyền bản, như trường hợp Ngọc lang quy hay châu phê của Tự Đức, gợi ý điều gì cho biên tập văn bản?",
    },
    {
        "persona_idx": 3, "task_idx": 3, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_012", "VPO_03_doc_018", "VPO_03_doc_035", "VPO_03_doc_054"],
        "question": "Quy trình khảo đính các dị bản từ nhiều bộ sử và thi tuyển như ĐVSKTT, Thiền uyển tập anh, Thượng sĩ ngữ lục giúp khắc phục những hạn chế văn bản nào?",
    },

    # --- Persona 5: Sinh viên cao học viết luận văn về thể loại và thi pháp cổ điển ---
    # Task 1: Tổng hợp tư tưởng & chủ đề xuyên văn bản (VPO_02, VPO_03, CROSS)
    {
        "persona_idx": 4, "task_idx": 0, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_001", "VPO_02_doc_004", "VPO_02_doc_005", "VPO_02_doc_030"],
        "question": "Lịch sử phát triển và mở rộng đề tài của thể loại từ từ âm nhạc dân gian ngõ xóm đến đỉnh cao văn học thời đại ở Trung Quốc và sự tiếp nhận ở Việt Nam diễn biến ra sao?",
    },
    {
        "persona_idx": 4, "task_idx": 0, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_002", "VPO_03_doc_018", "VPO_03_doc_038", "VPO_03_doc_050", "VPO_03_doc_054"],
        "question": "Ý thức xây dựng nền văn hóa và tư tưởng độc lập Đại Việt thời Lý–Trần biểu hiện tập trung qua những luận thuyết và sáng tác tiêu biểu nào?",
    },
    {
        "persona_idx": 4, "task_idx": 0, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_024", "VPO_01_doc_025", "VPO_02_doc_005", "VPO_02_doc_026", "VPO_03_doc_054"],
        "question": "Mối quan hệ giữa cái tôi trữ tình cá nhân và trách nhiệm thời cuộc phát triển qua các thể tài ngâm khúc, từ điệu và thơ Thiền như thế nào?",
    },
    # Task 2: So sánh thể loại, thi pháp & bút pháp nghệ thuật (VPO_02, VPO_03, CROSS)
    {
        "persona_idx": 4, "task_idx": 1, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_002", "VPO_02_doc_003", "VPO_02_doc_011", "VPO_02_doc_016"],
        "question": "Phân tích bốn đặc trưng ngôn ngữ của thể từ và sự phân chia quy mô đơn điệu tiểu lệnh, song điệu tiểu lệnh, trung điệu, trường điệu trong sáng tác Việt Nam?",
    },
    {
        "persona_idx": 4, "task_idx": 1, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_026", "VPO_03_doc_035", "VPO_03_doc_054", "VPO_03_doc_064"],
        "question": "Phong cách thơ thiên nhiên đời Trần kết hợp giữa vẻ đẹp bình dị, cô đọng với mỹ cảm Thiền học được xây dựng bằng những thủ pháp nghệ thuật nào?",
    },
    {
        "persona_idx": 4, "task_idx": 1, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_011", "VPO_01_doc_013", "VPO_02_doc_003", "VPO_02_doc_016", "VPO_03_doc_018"],
        "question": "Kỹ thuật dùng điển cố, biền ngẫu và cấu trúc tiểu dẫn–chính văn trong văn xuôi cổ tuyển khác gì với sự đan xen văn xuôi truyền kỳ và điệu từ hay ngữ lục?",
    },
    # Task 3: Khái quát bối cảnh lịch sử–xã hội & chân dung tác giả (VPO_01, VPO_02, CROSS)
    {
        "persona_idx": 4, "task_idx": 2, "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_010", "VPO_01_doc_011", "VPO_01_doc_015", "VPO_01_doc_018", "VPO_01_doc_020"],
        "question": "Vị trí của Đường Tống bát đại gia và các danh sĩ Đường–Tống–Nguyên–Minh trong tuyển tập Hán văn tinh túy phản ánh tiêu chuẩn thẩm mỹ văn xuôi cổ điển ra sao?",
    },
    {
        "persona_idx": 4, "task_idx": 2, "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_016", "VPO_02_doc_023", "VPO_02_doc_024", "VPO_02_doc_026", "VPO_02_doc_032"],
        "question": "So sánh bối cảnh sáng tác từ ở Việt Nam giữa dòng từ trong truyện truyền kỳ Nôm–Hán với dòng từ nghi lễ cung đình và từ xướng họa triều Nguyễn?",
    },
    {
        "persona_idx": 4, "task_idx": 2, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_023", "VPO_02_doc_014", "VPO_02_doc_030", "VPO_03_doc_038", "VPO_03_doc_050"],
        "question": "Vai trò của các dòng họ khoa bảng, thiền phái và cung đình trong việc bảo lưu, truyền bá di sản chữ viết Hán–Nôm tại Việt Nam diễn ra thế nào?",
    },
    # Task 4: Ứng dụng cho giảng dạy, khảo cứu văn bản & biên soạn chuyên khảo (CROSS, VPO_03, CROSS)
    {
        "persona_idx": 4, "task_idx": 3, "scope": "CROSS",
        "source_doc_ids": ["VPO_02_doc_006", "VPO_02_doc_008", "VPO_02_doc_035", "VPO_03_doc_018", "VPO_03_doc_026"],
        "question": "Xây dựng khung lý thuyết cho luận văn về thể loại học cổ điển Việt Nam cần kết hợp những hệ tiêu chí từ luận, từ phổ với lý thuyết kết cấu công án, kệ tụng Thiền học nào?",
    },
    {
        "persona_idx": 4, "task_idx": 3, "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_002", "VPO_03_doc_018", "VPO_03_doc_033", "VPO_03_doc_051"],
        "question": "Khi phân tích thơ văn Lý–Trần trong luận văn, việc đối chiếu giữa phần tiểu sử tác giả, nguyên tác chữ Hán, dịch nghĩa, khảo đính và chú thích đem lại lợi thế gì?",
    },
    {
        "persona_idx": 4, "task_idx": 3, "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_023", "VPO_02_doc_016", "VPO_02_doc_026", "VPO_03_doc_012", "VPO_03_doc_026"],
        "question": "Định hướng đề tài nghiên cứu liên văn bản giữa sáng tác Hán–Nôm Việt Nam và nguồn điển phạm Trung Hoa có thể triển khai theo những trục thể loại nào từ ba bộ tư liệu?",
    },
]

# Group B: 24 Grounded Multi-fact QA questions (6 per scope: VPO_01, VPO_02, VPO_03, CROSS)
# Every fact is verified against data/processed/corpus_docs.jsonl.
GROUP_B_SPECS: list[dict[str, Any]] = [
    # --- VPO_01 (6 questions: q_061..q_066) ---
    {
        "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_001", "VPO_01_doc_002"],
        "question": "Trong hai thiên truyện lấy từ Tả Khâu Minh ở đầu sách Hán Văn Tinh Túy (Tử Sản dặn con phép trị dân và Thiệu Công can vua cấm dị nghị), quan điểm dùng khoan hòa với uy vũ và ví von miệng dân như dòng sông được trình bày cụ thể ra sao?",
        "reference_answer": (
            "Theo thiên Tử Sản thụ chính Thái Thúc, Trịnh Tử Sản trước khi mất dặn con là Thái Thúc rằng chỉ người có đức mới dùng được chính sách khoan hòa để dân phục, còn không thì phải dùng chính sách mạnh vì lửa dữ khiến dân sợ nên ít chết, còn nước mềm yếu khiến dân nhờn nên chết nhiều. Sau khi Thái Thúc bỏ lời dặn mà dùng khoan hồng khiến trộm cướp nổi lên khắp nơi, ông phải hối hận đem binh tiêu trừ hết mới yên, minh họa nguyên tắc khoan và mạnh bổ trợ lẫn nhau. Ở thiên Thiệu Công gián giám báng, khi Chu Lệ Vương bạo ngược sai thuật sĩ nước Vệ dò xét và chém kẻ dị nghị khiến dân ngoài đường chỉ dám nhìn nhau bằng mắt, Thiệu Công can rằng ngăn miệng dân còn nguy hơn ngăn sông, bởi sông vỡ đê thì hại lớn nên phải khơi dòng, trị dân cũng phải cho dân tự do bày tỏ, vua và quan lại qua các bậc công khanh, nhạc sư, sử quan cùng xem xét sửa mình. Lệ Vương không nghe nên ba năm sau phải lưu vong."
        ),
        "key_facts": [
            "Trịnh Tử Sản dặn con là Thái Thúc rằng chỉ kẻ có đức mới dùng khoan hòa, còn lại phải dùng chính sách mạnh.",
            "Tử Sản ví chính sách mạnh như lửa làm dân sợ ít chết, còn khoan nhu như nước làm dân nhờn nên chết nhiều.",
            "Thái Thúc ban đầu dùng khoan hồng khiến trộm cướp nổi lên, sau phải đem quân tiễu trừ mới lập lại trật tự.",
            "Khi Chu Lệ Vương sai thuật sĩ nước Vệ giết người dị nghị, dân không dám nói mà chỉ nhìn nhau bằng mắt.",
            "Thiệu Công can rằng ngừa miệng dân khó và nguy hơn ngừa đê vỡ, cần khơi thông cho dân phát biểu; Lệ Vương không nghe nên ba năm sau bị lưu vong.",
        ],
    },
    {
        "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_006", "VPO_01_doc_015"],
        "question": "Câu chuyện người đàn bà khóc mộ bên núi Thái Sơn trong Lễ ký và truyện Bổ xà giả thuyết của Liễu Tông Nguyên đã chứng minh luận điểm gì về chính sách hà khắc và sưu thuế, đồng thời nêu những chi tiết tiêu biểu nào?",
        "reference_answer": (
            "Cả hai thiên văn cùng chứng minh luận điểm của Khổng Tử rằng chính sách hà khắc tàn bạo còn đáng sợ hơn cả hùm beo hay rắn độc. Trong thiên Hà chính mãnh ư hổ trích Lễ ký, khi Khổng Tử qua núi Thái Sơn thấy một người đàn bà khóc thảm thiết bên mộ và sai Tử Lộ hỏi thăm, bà kể rằng cha chồng, chồng và nay đến con trai đều chết vì cọp ăn, nhưng bà vẫn không bỏ đi nơi khác vì ở đây không có chính sách hà khắc. Đến thời Đường, Liễu Tông Nguyên viết bài Bổ xà giả thuyết thuật chuyện đất Vĩnh Châu có loài rắn mun văn trắng cực độc, chạm vào cỏ cây thì chết hết và cắn người không chữa được, nhưng có thể ướp thịt hoặc nấu cao chữa bệnh phong, nhọt. Triều đình cho phép ai mỗi năm bắt nộp hai con rắn sẽ được miễn thuế, khiến họ Tưởng ở đó chấp nhận làm nghề bắt rắn truyền ba đời dù ông và cha đều chết vì rắn, bởi họ sợ gánh nặng thuế má còn khốc hại hơn cái chết vì rắn độc."
        ),
        "key_facts": [
            "Trong thiên trích Lễ ký, Khổng Tử qua núi Thái Sơn sai Tử Lộ hỏi người đàn bà khóc bên mộ.",
            "Cha chồng, chồng và con của người đàn bà đều chết vì cọp, nhưng bà vẫn ở lại vì nơi đó không có chính sách hà khắc.",
            "Trong Bổ xà giả thuyết, Liễu Tông Nguyên kể vùng Vĩnh Châu có thứ rắn đen văn trắng cực độc nhưng dùng làm thuốc chữa bệnh phong và nhọt.",
            "Triều đình cho miễn thuế đối với người mỗi năm bắt nộp hai con rắn.",
            "Họ Tưởng chấp nhận nghề bắt rắn nguy hiểm qua ba đời vì nỗi khổ thuế má còn nặng nề và độc hại hơn rắn độc.",
        ],
    },
    {
        "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_017", "VPO_01_doc_018"],
        "question": "Hai tác gia đời Tống là Phạm Trọng Yêm (trong Nhạc Dương lâu ký) và Âu Dương Tu (trong Vi quân nan) có tiểu sử quan lộ và tư tưởng chính trị – nhân sinh nổi bật gì được ghi lại trong Hán Văn Tinh Túy?",
        "reference_answer": (
            "Phạm Trọng Yêm tự Hy Văn, đỗ tiến sĩ đời Tống, cùng Hàn Kỳ dẹp giặc Tây Hạ và giữ chức Khu mật viện phó sứ rồi Tham tri chính sự; khi trấn thủ Diên An, quân Tây Hạ kiêng sợ nói trong bụng ông chứa hàng vạn giáp binh. Nhân việc Đằng Tử Kinh làm thái thú Ba Lăng năm Khánh Lịch thứ tư rồi trùng tu lầu Nhạc Dương, ông viết Nhạc Dương lâu ký nêu lý tưởng bậc nhân nhân không vì cảnh vật mà mừng hay vì thân mình mà buồn, ở triều miếu lo dân, ở giang hồ lo vua, lo trước cái lo của thiên hạ và vui sau cái vui của thiên hạ. Âu Dương Tu (1007–1072), tự Vĩnh Thúc, hiệu Lục nhất cư sĩ, từng giữ chức Cơ mật phó sứ, Tham tri chính sự và Binh bộ thượng thư nhưng sau bất đồng chính kiến với Vương An Thạch nên lui về. Trong Vi quân nan, ông bàn điều khó nhất của làm vua là thuật dùng người: phải trao quyền và tin cậy, nhưng nếu hỏng việc vẫn cố chấp chuyên dùng bất chấp lòng dân và quần thần thì tất bại vong, như Triệu vương bỏ Liêm Pha dùng Triệu Quát dù Lạn Tương Như can ngăn."
        ),
        "key_facts": [
            "Phạm Trọng Yêm (tự Hy Văn) từng giữ chức Khu mật viện phó sứ, Tham tri chính sự và khiến quân Tây Hạ kiêng sợ khi trấn thủ Diên An.",
            "Trong Nhạc Dương lâu ký viết nhân dịp Đằng Tử Kinh sửa lầu Nhạc Dương, Phạm Trọng Yêm nêu châm ngôn lo trước cái lo và vui sau cái vui của thiên hạ.",
            "Âu Dương Tu (1007–1072), tự Vĩnh Thúc, hiệu Lục nhất cư sĩ, làm đến Binh bộ thượng thư rồi rút lui vì bất đồng với Vương An Thạch.",
            "Trong Vi quân nan, Âu Dương Tu khẳng định điều khó nhất của làm vua là thuật dùng người vừa tin cậy vừa hợp lòng dân.",
            "Bài Vi quân nan dẫn chứng Triệu vương bỏ Liêm Pha, bất chấp can ngăn của Lạn Tương Như để dùng Triệu Quát dẫn đến bại vong.",
        ],
    },
    {
        "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_007", "VPO_01_doc_008", "VPO_01_doc_009", "VPO_01_doc_020"],
        "question": "Các thiên truyện ngụ ngôn và nghị luận Trung Hoa cổ điển như Thủ chu đãi thố, Tái ông thất mã, Bốc cư và Mại cam giả ngôn phản ánh những bài học triết lý gì?",
        "reference_answer": (
            "Mỗi thiên nêu một bài học nhận thức và phê phán xã hội rõ nét. Trong Thủ chu đãi thố của Pháp gia Hàn Phi Tử, người nông dân nước Tống thấy thỏ chạy vấp gốc cây gãy cổ chết bèn bỏ việc cày để giữ gốc cây chờ thỏ, cuối cùng chẳng bắt được mà bị cả nước chê cười, phê phán thói thủ cựu trông chờ may rủi. Trong Tái ông thất mã trích Hoài Nam tử của Lưu An, ông lão vùng ải biên trải qua mất ngựa, ngựa dẫn thêm ngựa Hồ tốt về, con trai cưỡi ngựa té gãy đùi, rồi nhờ què chân mà thoát chết khi tráng đinh ra đánh giặc Hồ, qua đó nêu lẽ may rủi chuyển hóa khôn lường. Ở thiên Bốc cư, Khuất Nguyên hỏi quan bói Trịnh Chiêm Doãn nên giữ đức liêm trinh hay a dua theo đời, nhưng quan bói thu quẻ thừa nhận bói toán không thể thay thế quyết định lương tâm con người. Còn Lưu Cơ trong Mại cam giả ngôn mượn chuyện cam Hàng Châu vỏ đẹp vàng ngọc nhưng ruột thối mốc để châm biếm bọn quan lại võ tướng bề ngoài đường bệ mà bên trong bất tài."
        ),
        "key_facts": [
            "Trong Thủ chu đãi thố của Hàn Phi Tử, người cày ruộng nước Tống bỏ cày giữ gốc cây chờ thỏ đâm đầu chết nên bị thiên hạ chê cười.",
            "Tái ông thất mã (sách Hoài Nam tử của Lưu An) minh họa lẽ họa phúc chuyển hóa qua chuyện mất ngựa, được ngựa tốt, con ngã gãy chân rồi thoát chết ngoài chiến trận.",
            "Trong Bốc cư, quan bói Trịnh Chiêm Doãn từ chối gieo quẻ cho Khuất Nguyên và khuyên ông tự hành xử theo lương tâm liêm chính.",
            "Trong Mại cam giả ngôn, Lưu Cơ dùng hình ảnh quả cam Hàng Châu vỏ vàng đẹp nhưng trong thối mốc để phúng dụ bọn quan lại hư danh bất tài.",
        ],
    },
    {
        "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_010", "VPO_01_doc_011", "VPO_01_doc_013", "VPO_01_doc_016"],
        "question": "Hoàn cảnh sáng tác của các danh tác Đường văn trong Hán Văn Tinh Túy gồm Đằng Vương các tự (Vương Bột), Thạch Hào lại (Đỗ Phủ), Bài phú cung A-Phòng (Đỗ Mục) và Thư mừng Vương Tham Nguyên bị cháy nhà (Liễu Tông Nguyên) có gì đáng chú ý?",
        "reference_answer": (
            "Tiểu dẫn Hán Văn Tinh Túy ghi rõ bối cảnh từng danh tác Đường văn. Vương Bột tự Tử An, năm 19 tuổi trên đường sang Giao Châu thăm cha là thái thú, ghé dự tiệc của đô đốc Hồng Châu Diêm Bá Dư tại gác Đằng Vương và phóng bút viết bài tựa với câu Lạc hà dữ cô vụ tề phi, thu thủy cộng trường thiên nhất sắc khiến Diêm công kinh ngạc bái phục, làm con rể Ngô Tử Chương không dám đưa bài mình ra. Đỗ Phủ (tự Tử Mỹ, sinh năm 712) khi loạn An Lộc Sơn nổ ra đã chứng kiến cảnh lính lệ bắt người thời chiến nên viết bài Thạch Hào lại. Đỗ Mục (tự Mục Chi, hiệu Phàn Xuyên) năm 18 tuổi du ngoạn kinh đô đã nổi tiếng với Bài phú cung A-Phòng trước khi đỗ tiến sĩ năm 26 tuổi đời Đường Văn Tông. Còn Liễu Tông Nguyên khi nghe Dương Bát báo Vương Tham Nguyên cháy rụi nhà cửa đã chuyển từ lo sợ sang chúc mừng vì cho rằng tai ách trắng tay là thử thách để bậc tài đức lập nghiệp lớn."
        ),
        "key_facts": [
            "Vương Bột năm 19 tuổi nhân đường đi Giao Châu thăm cha đã dự tiệc ở gác Đằng Vương của đô đốc Diêm Bá Dư và viết bài tựa nổi tiếng ngay tại chỗ.",
            "Đỗ Phủ (sinh năm 712) viết bài Thạch Hào lại sau khi chứng kiến nỗi thống khổ của dân gian trong loạn An Lộc Sơn.",
            "Đỗ Mục nổi danh từ năm 18 tuổi với Bài phú cung A-Phòng trước khi đỗ tiến sĩ năm 26 tuổi đời Đường Văn Tông.",
            "Liễu Tông Nguyên viết thư chúc mừng Vương Tham Nguyên cháy nhà vì cho rằng mất hết tài sản là cơ hội tôi luyện để làm nên sự nghiệp lớn.",
        ],
    },
    {
        "scope": "VPO_01",
        "source_doc_ids": ["VPO_01_doc_023", "VPO_01_doc_024", "VPO_01_doc_025"],
        "question": "Ba tác phẩm của các tác gia Việt Nam ở phần cuối Hán Văn Tinh Túy (Chuyện cô Cầm của Nguyễn Du, Thu dạ lữ hoài ngâm của Đinh Nhật Thận, Thu dạ hoài ngâm của Kỳ Đồng) ghi nhận những thông tin tiểu sử và đặc điểm nghệ thuật nào?",
        "reference_answer": (
            "Phần cuối Hán Văn Tinh Túy giới thiệu ba tác phẩm giàu tâm sự thời cuộc của các tác giả Việt Nam thế kỷ XVIII–XIX. Nguyễn Du (sinh năm 1765 tại Tiên Điền, Nghi Xuân, Hà Tĩnh), đỗ tú tài năm 1783 và ra làm quan triều Gia Long năm 1802, qua Cầm giả dẫn kể chuyện tái ngộ nữ nghệ sĩ đàn khúc Cung Phụng ở Thăng Long sau mấy chục năm biến thiên, đối chiếu tuổi 21 tài hoa bên Hồ Giám với cảnh già nua tàn tạ sau khi cơ nghiệp Tây Sơn tan rã. Đinh Nhật Thận (sinh năm 1814 tại Thanh Chương, Nghệ An), đỗ cử nhân 1837 và tiến sĩ năm sau, giao du với Cao Bá Quát và Nguyễn Hàm Ninh nên bị ngờ vực giam lỏng ở Huế khi họ Cao khởi nghĩa; bài Thu dạ lữ hoài ngâm của ông viết bằng chữ Hán nhưng theo thể song thất lục bát của quốc âm. Còn Kỳ Đồng (Nguyễn Văn Cẩm) viết Thu dạ hoài ngâm trong đêm trung thu gửi gắm chí khí trung nghĩa, nỗi xót xa trước cảnh cố quốc rơi vào tay giặc và khát vọng khởi nghĩa."
        ),
        "key_facts": [
            "Nguyễn Du (sinh năm 1765) viết Cầm giả dẫn kể lại cuộc tái ngộ bi thương với người nữ nghệ sĩ đàn khúc Cung Phụng ở Thăng Long sau biến cố Tây Sơn.",
            "Đinh Nhật Thận (sinh năm 1814) bị giam lỏng ở Huế do liên đới tình nghi với cuộc khởi nghĩa của Cao Bá Quát.",
            "Thu dạ lữ hoài ngâm của Đinh Nhật Thận có đặc điểm dùng chữ Hán nhưng viết theo thể song thất lục bát.",
            "Kỳ Đồng (Nguyễn Văn Cẩm) gửi gắm chí khí trung nghĩa và hoài bão khởi nghĩa cứu nước trong bài Thu dạ hoài ngâm.",
        ],
    },

    # --- VPO_02 (6 questions: q_067..q_072) ---
    {
        "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_001", "VPO_02_doc_002", "VPO_02_doc_003", "VPO_02_doc_006"],
        "question": "Thể loại từ có nguồn gốc, cơ chế sáng tác (từ yến nhạc đến từ phổ), đặc điểm ngôn ngữ và hệ thống sách tổng kết đời Thanh ra sao theo Phần một của sách Thể Loại Từ Việt Nam Thời Trung Đại?",
        "reference_answer": (
            "Theo Phạm Văn Ánh, từ (tên đầy đủ là khúc tử từ, còn gọi là thi dư, trường đoản cú, nhạc phủ) bắt nguồn từ Trung Quốc, ban đầu là phần lời bài hát điền theo bản yến nhạc có sẵn theo nguyên tắc tiên nhạc hậu từ hay ỷ thanh điền từ. Khi âm nhạc của từ thất truyền, người đời khái quát thành khung cách luật gọi là từ phổ, chuyển sang phương thức án phổ điền từ; đời Tống từ đạt đỉnh cao được Vương Quốc Duy gọi là văn học của một thời đại. Về ngôn ngữ và phong cách, từ khởi từ dân gian nên đan xen nhã–tục, lấy diễm ngữ tả diễm tình, thiên về mềm mại uyển chuyển và khoa trương sự giàu sang (dĩ phú vi mĩ), khác với chất trang nghiêm cứng cỏi của thơ (thi cương từ nhu, thi trang từ mị). Thời Thanh xuất hiện hai bộ sách tập đại thành về cách luật là Từ luật của Vạn Thụ (660 điệu, hơn 1180 thể) và Khâm định từ phổ (40 quyển, 826 điệu với 2306 thể), cùng bộ Từ lâm chính vận của Qua Tải tổng kết 19 bộ vận riêng cho từ."
        ),
        "key_facts": [
            "Từ (khúc tử từ, thi dư, trường đoản cú) ban đầu sáng tác bằng cách điền lời vào bản yến nhạc có sẵn (ỷ thanh điền từ), sau khi nhạc thất truyền chuyển sang án phổ điền từ.",
            "Về phong cách ngôn ngữ, từ đối lập với thơ qua các mệnh đề như thi cương từ nhu, thi trang từ mị và ưa phô diễn vẻ đẹp giàu sang (dĩ phú vi mĩ).",
            "Thời Thanh có hai bộ sách cách luật lớn là Từ luật của Vạn Thụ (660 điệu, hơn 1180 thể) và Khâm định từ phổ (826 điệu, 2306 thể).",
            "Bộ Từ lâm chính vận của Qua Tải khái quát hệ thống vần của từ thành 19 bộ vận để tránh nhầm với cách gieo vần của thơ.",
        ],
    },
    {
        "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_008", "VPO_02_doc_011"],
        "question": "Sách Thể Loại Từ Việt Nam Thời Trung Đại đề xuất những tiêu chí nhận dạng nào để phân biệt tác phẩm từ Việt Nam với thơ cổ phong hoặc các thể khác, và tập Nguyễn Hoàng Trung thi tạp tập phân loại từ như thế nào?",
        "reference_answer": (
            "Do từ có hàng nghìn điệu thức và dễ nhầm với thơ cổ phong hay cung từ, Phạm Văn Ánh đặt ra năm tiêu chí nhận dạng tác phẩm từ Việt Nam trung đại: thứ nhất, bài phải có tên từ điệu (hoặc xác minh được trong từ phổ, từ luật), nếu không phải nằm trong từ tập chuyên biệt đúng thể thức; thứ hai, nếu ngoài hai diện trên thì phải được chính tác giả hay thư tịch ghi rõ là từ; thứ ba, các bài mang tên trường đoản cú, nhạc chương vẫn phải kiểm tra kỹ cách luật; thứ tư, các bài có chữ từ ở nhan đề như Yến tử từ, Cung từ, Xuân từ, Thu từ nếu thiếu tên điệu và thể thức từ thì chỉ là thơ cung từ hoặc cổ phong; thứ năm, các điệu Liễu chi, Trúc chi chỉ tính là từ nếu thuộc từ tập hoặc khớp từ luật. Minh họa cụ thể, phần Thi dư trong Nguyễn Hoàng Trung thi tạp tập (1864) phân 22 bài từ (19 điệu, 20 thể) thành bốn loại: Đơn điệu tiểu lệnh, Song điệu tiểu lệnh, Trung điệu và Trường điệu."
        ),
        "key_facts": [
            "Tiêu chí cốt lõi để xác định bài từ là phải có tên từ điệu được ghi nhận trong từ phổ/từ luật, hoặc thuộc từ tập chuyên biệt đúng thể thức.",
            "Các bài có nhan đề chứa chữ như Cung từ, Xuân từ, Thu từ hoặc điệu Liễu chi, Trúc chi không tự động được coi là từ nếu sai cách luật.",
            "Những tên gọi khác như trường đoản cú hay nhạc chương vẫn phải kiểm tra cách luật cụ thể trước khi xếp vào thể loại từ.",
            "Phần Thi dư trong Nguyễn Hoàng Trung thi tạp tập gồm 22 bài từ phân thành 4 loại: Đơn điệu tiểu lệnh, Song điệu tiểu lệnh, Trung điệu và Trường điệu.",
        ],
    },
    {
        "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_001", "VPO_02_doc_013", "VPO_02_doc_014"],
        "question": "Tác phẩm từ sớm nhất hiện còn của Việt Nam là bài nào, do ai sáng tác trong hoàn cảnh nào, và sách đã khảo biện việc hiệu đính tên điệu của bài này qua các thư tịch ra sao?",
        "reference_answer": (
            "Theo tư liệu hiện còn được trình bày trong sách, bài từ đầu tiên của Việt Nam là sáng tác điệu Nguyễn lang quy của Khuông Việt đại sư Ngô Chân Lưu (933–1011), viết năm 987 nhân dịp tiễn sứ giả nhà Tống là Lý Giác về nước. Ngô Chân Lưu thuở nhỏ học Nho, sau theo thiền sư Vân Phong tại chùa Khai Quốc, trở thành thế hệ thứ tư dòng thiền Quan Bích và được vua Đinh Tiên Hoàng mời về Hoa Lư phong làm Tăng thống. Bài từ này được chép trong Thiền uyển tập anh và Đại Việt sử ký toàn thư. Về văn bản học, bản Thiền uyển tập anh thời Lê ghi nhan đề là Ngọc lang quy, bản thời Nguyễn ghi là Vương lang quy, còn Đại Việt sử ký toàn thư không ghi tên bài hay tên điệu. Phạm Văn Ánh lập luận rằng ở thế kỷ X, sáng tác từ chưa tách riêng từ đề mà dùng thẳng tên từ điệu, mặt khác tự dạng chữ Ngọc chỉ rụng một dấu chấm thành chữ Vương và chữ Nguyễn đã bị sao chép nhầm qua truyền bản; căn cứ nội dung đưa tiễn gắn với tích Lưu Thần – Nguyễn Triệu, người dịch hiệu chỉnh lại tên điệu là Nguyễn lang quy."
        ),
        "key_facts": [
            "Ngô Chân Lưu (933–1011, hiệu Khuông Việt đại sư, thế hệ thứ tư dòng thiền Quan Bích) sáng tác bài từ sớm nhất Việt Nam năm 987 để tiễn sứ Tống Lý Giác.",
            "Tác phẩm được ghi trong Thiền uyển tập anh và Đại Việt sử ký toàn thư (không ghi tên điệu).",
            "Bản Thiền uyển tập anh thời Lê chép là Ngọc lang quy, bản thời Nguyễn chép nhầm thành Vương lang quy (chữ Ngọc rụng một dấu chấm).",
            "Do thời kỳ đầu chưa có từ đề riêng mà dùng tên từ điệu gắn với nội dung đưa tiễn theo tích Lưu Thần – Nguyễn Triệu, tác giả hiệu chỉnh tên điệu đúng là Nguyễn lang quy.",
        ],
    },
    {
        "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_015", "VPO_02_doc_016", "VPO_02_doc_026"],
        "question": "Việc sử dụng thể loại từ trong văn xuôi truyền kỳ của Đoàn Thị Điểm khác gì so với Nguyễn Dữ và Cù Hựu, đồng thời Phạm Thái có đóng góp đặc biệt gì cho thể loại từ ở Việt Nam?",
        "reference_answer": (
            "Đoàn Thị Điểm (1705–1748, hiệu Hồng Hà nữ sĩ) nổi danh với bộ Truyền kì tân phả, viết nối mạch truyền kỳ của Nguyễn Dữ. Mặc dù Truyền kì mạn lục của Nguyễn Dữ chịu ảnh hưởng trực tiếp từ bộ Tiễn đăng tân thoại của Cù Hựu thời Minh vốn có 16 bài từ xen trong truyện, Nguyễn Dữ hoàn toàn không dùng một điệu từ nào, trong khi Đoàn Thị Điểm đã đưa tất cả 6 bài từ vào Truyền kì tân phả gồm 5 bài trong Vân Cát thần nữ truyện (như điệu Xuân quang hảo, Cách phố liên) và 1 bài trích từ Bích Câu kì ngộ kí. Đến cuối thế kỷ XVIII đầu XIX, Phạm Thái (1777–1813, tự xưng Chiêu Lì, cựu thần nhà Lê, sau có lúc xuất gia hiệu Phổ Chiêu thiền sư, tác giả Sơ kính tân trang và Chiến tụng Tây Hồ) giữ vị trí đặc biệt vì là tác giả hiếm hoi sáng tác từ hoàn toàn bằng chữ Nôm với các bài theo điệu Tây giang nguyệt và Nhất tiễn mai làm lời xướng họa cho nhân vật trong Sơ kính tân trang."
        ),
        "key_facts": [
            "Cù Hựu dùng 16 bài từ trong Tiễn đăng tân thoại, nhưng Nguyễn Dữ không sử dụng bất kỳ bài từ nào trong Truyền kì mạn lục.",
            "Đoàn Thị Điểm (1705–1748) sử dụng 6 bài từ trong Truyền kì tân phả: 5 bài trong Vân Cát thần nữ truyện và 1 bài từ Bích Câu kì ngộ kí.",
            "Phạm Thái (1777–1813, tác giả Sơ kính tân trang) là tác giả hiếm hoi sáng tác từ hoàn toàn bằng chữ Nôm.",
            "Các bài từ Nôm của Phạm Thái viết theo điệu Tây giang nguyệt và Nhất tiễn mai trong truyện thơ Sơ kính tân trang.",
        ],
    },
    {
        "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_010", "VPO_02_doc_022", "VPO_02_doc_023", "VPO_02_doc_028", "VPO_02_doc_031", "VPO_02_doc_032"],
        "question": "Những sáng tác từ gắn với hoạt động bang giao đi sứ nhà Thanh của cha con Phan Huy Ích, Phan Huy Chú và sáng tác ứng chế của Nguyễn Thuật dưới triều Nguyễn có đặc điểm gì?",
        "reference_answer": (
            "Sáng tác từ của ba văn thần này cho thấy chức năng chính trị–ngoại giao và cung đình của thể loại từ ở Việt Nam. Phan Huy Ích (1751–1822, hiệu Dụ Am, trò và em rể Ngô Thì Sĩ, từng phụng sự triều Tây Sơn cùng Ngô Thì Nhậm lo việc bang giao sau chiến thắng quân Thanh năm 1789) còn lại 11 bài từ chép trong Dụ Am ngâm tập: 1 bài năm 1789 gửi Tổng đốc Phúc Khang An và 10 bài chúc thọ vua Càn Long 80 tuổi khi đi sứ năm 1790, đều soạn thay cho Nguyễn Huệ. Con trai ông là Phan Huy Chú (1782–1840, tác giả Lịch triều hiến chương loại chí) nhân dịp đi sứ nhà Thanh năm Bính Tuất (1826) đã viết 8 bài từ song hành cùng 8 bài thơ vịnh tám cảnh đẹp vùng Tiêu Tương (tổng 16 bài) trong Hoa thiều ngâm lục. Sau đó, Nguyễn Thuật (1842–1911, hiệu Hà Đình) còn 1 bài từ điệu Niệm Nô kiều họa bài Hạnh Thúy Vân của vua Tự Đức trong Hà Đình ứng chế thi sao, kèm lời châu phê của Tự Đức chỉnh cách ngắt câu mở đầu thành bảy chữ thay vì ba–bốn chữ."
        ),
        "key_facts": [
            "Phan Huy Ích (1751–1822) còn 11 bài từ trong Dụ Am ngâm tập phục vụ ngoại giao Tây Sơn–Thanh, gồm 1 bài gửi Phúc Khang An và 10 bài chúc thọ Càn Long 80 tuổi.",
            "Phan Huy Chú (1782–1840) sáng tác 8 bài từ kèm 8 bài thơ (16 bài) vịnh Tiêu Tương bát cảnh trong Hoa thiều ngâm lục khi đi sứ năm 1826.",
            "Nguyễn Thuật (1842–1911) còn 1 bài từ điệu Niệm Nô kiều họa thơ ngự chế của vua Tự Đức.",
            "Bài từ của Nguyễn Thuật còn lưu giữ lời châu phê của vua Tự Đức về phép phân câu mở đầu bảy chữ trong điệu Niệm Nô kiều.",
        ],
    },
    {
        "scope": "VPO_02",
        "source_doc_ids": ["VPO_02_doc_011", "VPO_02_doc_012", "VPO_02_doc_030", "VPO_02_doc_035", "VPO_02_doc_036"],
        "question": "Hoạt động sáng tác, sưu tầm và lý luận từ học trong hoàng tộc nhà Nguyễn thế kỷ XIX với các nhân vật Miên Thẩm, Miên Trinh, Miên Khoan và vua Tự Đức được sách phục dựng như thế nào?",
        "reference_answer": (
            "Vào thế kỷ XIX, các hoàng thân triều Nguyễn hợp thành trung tâm sáng tác và phê bình từ học tiêu biểu nhất Việt Nam trung đại. Nguyễn Phúc Miên Thẩm (1819–1870, Tùng Thiện vương, con thứ 10 của Minh Mạng) để lại tập Cổ duệ từ gồm 104 đề mục với 114 bài, truyền sang Trung Quốc và in trên tạp chí Từ học quý san năm 1936; trong lời tựa ông tự ý thức về trở ngại thanh luật của người phương Nam khi điền từ. Em ông là Tuy Lý vương Miên Trinh trong Vi Dã hợp tập ghi nhận hoàng tử thứ 33 Miên Khoan (tự Tử Dụ) từng soạn Lật Viên điền từ và Từ thoại — cuốn từ thoại lý luận duy nhất của người Việt nhưng nay đã thất truyền. Miên Trinh cũng viết lời bạt Từ tuyển bạt cho bộ sưu tuyển của vua Tự Đức, đồng thời để lại hai văn bản từ luận: Thi từ hợp nhạc sớ (tách biệt chế từ với hợp nhạc cung thương) và Dữ Trọng Cung luận điền từ thư (biện luận giữa quan điểm văn tải đạo với phép làm từ)."
        ),
        "key_facts": [
            "Miên Thẩm (1819–1870, Tùng Thiện vương) sáng tác tập Cổ duệ từ gồm 104 đề mục, 114 bài và từng được tạp chí Từ học quý san ở Trung Quốc in năm 1936.",
            "Hoàng tử thứ 33 Nguyễn Miên Khoan (Tử Dụ) từng soạn Lật Viên điền từ và cuốn Từ thoại duy nhất được ghi nhận của người Việt nhưng nay đã thất truyền.",
            "Miên Trinh trong Vi Dã hợp tập xác nhận vua Tự Đức từng sáng tác từ và có bài Từ tuyển bạt gửi nhà vua.",
            "Phụ lục 1 giới thiệu hai tác phẩm lý luận của Miên Trinh là Thi từ hợp nhạc sớ và Dữ Trọng Cung luận điền từ thư.",
        ],
    },

    # --- VPO_03 (6 questions: q_073..q_078) ---
    {
        "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_001", "VPO_03_doc_002", "VPO_03_doc_011", "VPO_03_doc_012"],
        "question": "Cuộc đời chính trị, bi kịch gia tộc và những đóng góp văn hóa – Thiền học của vua Trần Cảnh (Trần Thái Tông) được trình bày như thế nào trong Thơ Văn Lý – Trần Tập II?",
        "reference_answer": (
            "Trần Cảnh (1218–1277), tức Trần Thái Tông, sinh ngày 16 tháng Sáu năm Mậu Dần ở hương Tức Mặc, phủ Thiên Trường, nhận ngôi từ Lý Chiêu Hoàng năm Ất Dậu (1226) dưới sự sắp đặt của Trần Thủ Độ. Năm 1237, vì chậm có con, Trần Thủ Độ ép ông giáng Chiêu Hoàng và lấy vợ của anh ruột Trần Liễu đã mang thai ba tháng làm hoàng hậu để giữ ngôi báu họ Trần, gây ra bi kịch gia đình khiến ông từng bỏ ngai lên núi Yên Tử và thấm đượm tâm tư khắc khoải vào tác phẩm Khóa hư lục. Ở cương vị vị vua đầu triều Trần, ông ổn định xã hội sau loạn cuối Lý, xây dựng chế độ thi cử và trực tiếp lãnh đạo thắng lợi cuộc kháng chiến chống Mông Cổ lần thứ nhất năm 1257. Về Thiền học và văn học, ông nghiên cứu cả Nho lẫn Phật, soạn các bài tựa quan trọng như Thiền tông chỉ nam tự, Kim cương tam muội kinh tự, và là một trong hai tác gia duy nhất thời Lý–Trần (cùng Trần Tung) để lại hình thức Niêm tụng kệ gồm Nêu/Cử, Niêm và Tụng."
        ),
        "key_facts": [
            "Trần Cảnh (1218–1277) nhận nhường ngôi từ Lý Chiêu Hoàng năm 1226 và là vị vua đầu tiên của triều Trần.",
            "Bi kịch năm 1237 khi Trần Thủ Độ ép Trần Cảnh lấy vợ Trần Liễu để lại nỗi khắc khoải sâu sắc trong tác phẩm Khóa hư lục.",
            "Trần Thái Tông đặt nền móng xây dựng chế độ thi cử và trực tiếp lãnh đạo thắng lợi cuộc kháng chiến chống quân Mông Cổ lần thứ nhất năm 1257.",
            "Ông để lại nhiều trước tác Thiền học như Khóa hư lục, tựa kinh Kim cương tam muội và hình thức Niêm tụng kệ theo kết cấu Cử–Niêm–Tụng.",
        ],
    },
    {
        "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_018", "VPO_03_doc_026"],
        "question": "Thân thế, vai trò quân sự – ngoại giao và cấu trúc bộ Thượng sĩ ngữ lục của Trần Tung (Tuệ Trung Thượng Sĩ) được khảo cứu ra sao?",
        "reference_answer": (
            "Trần Tung (Tuệ Trung Thượng Sĩ) là anh ruột Hoàng hậu Nguyên Thánh Thiên Cảm (vợ Trần Thánh Tông), sau khi cha là Trần Liễu mất năm 1251 được Thượng hoàng Trần Thái Tông phong tước Hưng Ninh vương. Ông trực tiếp tham gia ba cuộc kháng chiến chống Nguyên–Mông: năm 1285 cùng Hưng Đạo vương đem hơn hai vạn quân đuổi Thoát Hoan đến sông Như Nguyệt, và trong lần thứ ba đảm nhiệm việc ngoại giao vờ ước hàng đánh lạc hướng rồi tập kích trại giặc; sau kháng chiến giữ Tiết độ sứ Thái Bình rồi lui về ấp Tĩnh Bang. Trước tác của ông tập hợp trong bộ Thượng sĩ ngữ lục và Kệ gồm ba phần: phần một là ngữ lục và tụng cổ (công án) do Pháp Loa ghi lại và Trần Nhân Tông khảo đính; phần hai gồm 49 bài thơ; phần ba gồm bài Thượng sĩ hành trạng của Trần Nhân Tông, tám bài tán và bài bạt của Đỗ Khắc Chung, được khắc in năm 1683, 1763 và 1903. Riêng các công án trong phần Tụng cổ thường cấu trúc ba phần Cử – Luận – Tụng nhằm phá bỏ suy luận lý trí để hướng tới trực ngộ."
        ),
        "key_facts": [
            "Trần Tung là con Trần Liễu, anh Hoàng hậu Nguyên Thánh Thiên Cảm, được Trần Thái Tông phong tước Hưng Ninh vương sau năm 1251.",
            "Trong kháng chiến chống Nguyên–Mông, ông từng cùng Trần Quốc Tuấn đuổi Thoát Hoan năm 1285 và thực hiện mưu kế ngoại giao đánh lừa giặc ở lần thứ ba.",
            "Bộ Thượng sĩ ngữ lục gồm ba phần (ngữ lục/công án do Pháp Loa ghi lại và Trần Nhân Tông khảo đính; 49 bài thơ; hành trạng và bài tán) được khắc in các năm 1683, 1763, 1903.",
            "Mỗi công án của Trần Tung thường gồm ba phần Cử – Luận – Tụng để bác bỏ lô-gic thông thường và khơi mở trực giác Thiền.",
        ],
    },
    {
        "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_031", "VPO_03_doc_032", "VPO_03_doc_033", "VPO_03_doc_037", "VPO_03_doc_038"],
        "question": "Vai trò lãnh đạo và đường lối kháng chiến chống Nguyên–Mông của Trần Quốc Tuấn và vua Trần Nhân Tông thể hiện qua những sự kiện và văn bản nào trong VPO_03?",
        "reference_answer": (
            "Trần Quốc Tuấn (sinh khoảng 1232, con An Sinh vương Trần Liễu, cháu gọi Trần Thái Tông bằng chú, được phong ấp Vạn Kiếp và tước Hưng Đạo vương) cầm quân giữ biên thùy từ năm 1257 và làm Tiết chế thống lĩnh toàn quân giành thắng lợi trong hai cuộc kháng chiến chống Nguyên–Mông năm 1285 và 1287–1288. Đường lối quân sự của ông coi dân là nền tảng xã tắc, quân là lông cánh và chủ động thực hiện hai cuộc rút lui chiến lược khỏi Thăng Long để bảo toàn lực lượng rồi phản công; trong văn bản Đáp quốc vương tặc thế chi vấn (trả lời vua Trần Nhân Tông khi giặc chuẩn bị sang lần ba), ông phân tích quân ta đã quen chiến trận còn quân giặc sợ đi xa và đã khiếp vía trước thất bại trước đó nên đánh thắng là điều cầm chắc. Về phía vua Trần Nhân Tông (Trần Khâm, 1258–1308, lên ngôi 1279), ông cùng vua cha lãnh đạo thắng 50 vạn quân giặc năm 1285 và 1288, triệu tập hội nghị Diên Hồng tỏ quyết tâm chống giặc, thực hành chính sách khoan hòa nới sức dân và sáng lập dòng Thiền Trúc Lâm nhằm xây dựng nền văn hóa độc lập của Đại Việt."
        ),
        "key_facts": [
            "Trần Quốc Tuấn (sinh khoảng 1232, con Trần Liễu, thụ phong ở Vạn Kiếp) làm Tiết chế thống lĩnh quân đội thắng Nguyên–Mông năm 1285 và 1287–1288.",
            "Đường lối quân sự của Hưng Đạo vương coi dân là nền tảng xã tắc và chủ động rút lui chiến lược khỏi Thăng Long để tạo thời cơ phản công.",
            "Trong Đáp quốc vương tặc thế chi vấn, Trần Quốc Tuấn khẳng định quân ta đã quen chiến trận còn quân giặc ngại đường xa và mất tinh thần nên tất thắng.",
            "Trần Nhân Tông (sinh 1258, lên ngôi 1279) tổ chức hội nghị Diên Hồng, thực hiện chính sách nới sức dân và sáng lập Thiền phái Trúc Lâm.",
        ],
    },
    {
        "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_050", "VPO_03_doc_051", "VPO_03_doc_053", "VPO_03_doc_054"],
        "question": "Hai vị tổ kế tục Thiền phái Trúc Lâm sau Trần Nhân Tông là Pháp Loa và Huyền Quang được ghi nhận những dữ kiện tiểu sử, giáo lý và văn nghiệp nào?",
        "reference_answer": (
            "Sau Trần Nhân Tông, hai vị tổ kế tiếp dòng Thiền Trúc Lâm là Pháp Loa và Huyền Quang. Pháp Loa tên thật là Đồng Kiên Cương, sinh ngày 7 tháng Năm năm Giáp Thân ở huyện Chí Linh, châu Nam Sách; khi gặp Trần Nhân Tông được đặt tên Thiện Lai rồi năm 1308 được đổi tên là Pháp Loa và trao y bát làm Đệ nhị tổ Trúc Lâm. Ông vừa uyên thâm Thiền lý (như luận khái niệm hữu hữu trong bài giảng) vừa có tài tổ chức, tu sửa viện Quỳnh Lâm, chùa Thanh Mai, san dịch in ấn Đại tuệ ngữ lục của Trần Tung và Thiền lâm thiết chùy của Trần Nhân Tông, được Trần Anh Tông tự xưng đệ tử. Đệ tam tổ Huyền Quang tên thật là Lý Đạo Tái (sinh năm Giáp Dần, mất 27-2-1334), từng đỗ đầu khoa thi hội, làm ở Viện nội hàn và tiếp sứ Bắc trước khi xuất gia theo học Pháp Loa. Ông hiện còn 24 bài thơ trữ tình như Ngọ thụy, Yên Tử sơn am cư, được Lê Quý Đôn khen ý tinh tế, lời bay bướm phóng khoáng."
        ),
        "key_facts": [
            "Pháp Loa tên thật Đồng Kiên Cương (sinh năm Giáp Thân tại Chí Linh), được Trần Nhân Tông nhận làm đệ tử Thiện Lai và năm 1308 trao y bát làm tổ thứ hai Trúc Lâm.",
            "Pháp Loa trông coi xây dựng viện Quỳnh Lâm, chùa Thanh Mai và san dịch, in ấn nhiều kinh sách cùng ngữ lục của Trần Tung và Trần Nhân Tông.",
            "Huyền Quang tên thật Lý Đạo Tái (mất năm 1334), từng đỗ đầu khoa thi hội, làm quan Viện nội hàn và tiếp sứ Bắc trước khi xuất gia theo Pháp Loa làm tổ thứ ba.",
            "Huyền Quang hiện còn 24 bài thơ (trong đó có Yên Tử sơn am cư, Ngọ thụy), được Lê Quý Đôn ngợi khen ý tinh tế và phóng khoáng.",
        ],
    },
    {
        "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_056", "VPO_03_doc_060", "VPO_03_doc_061", "VPO_03_doc_064", "VPO_03_doc_066", "VPO_03_doc_067"],
        "question": "Triều đại Trần Minh Tông và các trí thức văn thần thời Trung Trần gồm Đoàn Nhữ Hài, Phạm Ngộ, Mạc Đĩnh Chi có những điểm chuyển biến nào về tư tưởng trị nước, sự nghiệp và trước tác?",
        "reference_answer": (
            "Trần Minh Tông (Trần Mạnh, 1300–1357) là hoàng đế thứ năm triều Trần, cầm quyền 15 năm làm vua (1314–1329) và 28 năm làm Thượng hoàng (1329–1357). Khác các tiên đế, ông không xuất gia mà giữ thái độ cứng rắn bảo vệ biên giới Tây–Nam, mềm dẻo nhưng kiên quyết với nhà Nguyên, khuyến khích nông nghiệp, thu hồi ruộng lấn chiếm và đề cao Nho học khiến uy thế Phật giáo giảm dần; dù thu hút nhiều sĩ phu hai thế hệ, cuối đời ông bị cuốn vào mâu thuẫn phe phái trong triều và khi lâm chung sai đốt bớt thơ văn nhưng vẫn còn tác phẩm truyền lại. Trong số các văn thần cùng thời, Đoàn Nhữ Hài nổi tiếng từ khi còn là sinh viên dâng biểu năm 1299, từng đi sứ Chiêm Thành và thăng đến Hành khiển, Kinh lược đại sứ Nghệ An rồi tử trận chết đuối khi chỉ huy đánh phía Tây; Phạm Ngộ hiệu Liêu Khê (vốn họ Chúc) làm quan thanh liêm đến Trị chính sự và còn lại 8 bài thơ cô đọng; còn Mạc Đĩnh Chi (sinh 1284) đỗ Trạng nguyên năm Hưng Long thứ 12 (1304), đi sứ Nguyên năm 1308 ứng đối xuất sắc làm quan lại Trung Quốc kính nể."
        ),
        "key_facts": [
            "Trần Minh Tông (1300–1357) làm vua 15 năm (1314–1329) và làm Thượng hoàng 28 năm, chủ trương đề cao Nho học, không xuất gia và đẩy mạnh nông nghiệp.",
            "Đoàn Nhữ Hài được trọng dụng từ khi còn là sinh viên năm 1299, lập công ở Chiêm Thành, giữ chức Hành khiển và hy sinh trong trận đánh phía Tây.",
            "Phạm Ngộ (hiệu Liêu Khê, gốc họ Chúc) nổi tiếng thanh liêm dưới triều Minh Tông và hiện còn 8 bài thơ giàu thi vị cô đọng.",
            "Mạc Đĩnh Chi đỗ Trạng nguyên năm 1304 (Hưng Long thứ 12) và sang sứ nhà Nguyên năm 1308 nổi tiếng liêm khiết, ứng đối tài trí.",
        ],
    },
    {
        "scope": "VPO_03",
        "source_doc_ids": ["VPO_03_doc_012", "VPO_03_doc_018", "VPO_03_doc_034", "VPO_03_doc_035", "VPO_03_doc_054"],
        "question": "Các ghi chú khảo đính văn bản trong VPO_03 chỉ ra những vấn đề gì về bài trùng tác giả (như Thiên Trường hành cung, Tiết sơn, Tĩnh Bang cảnh vật) và các bộ thư tịch nền dùng để đối chiếu?",
        "reference_answer": (
            "Công tác khảo đính trong VPO_03 phát hiện nhiều trường hợp trùng lặp tác phẩm giữa các tác giả Lý–Trần và đưa ra hướng xử lý văn bản học. Trong Thượng sĩ ngữ lục của Trần Tung có hai bài bị chép trùng: bài Tĩnh Bang cảnh vật trùng với Đề dã thự của Trần Quang Khải, và bài Tứ sơn trùng với thơ Trần Thái Tông, nên ban biên soạn tạm loại bỏ khi sắp xếp văn bản. Tương tự, bài Chơi hành cung Thiên Trường từng được Hoàng Việt thi tuyển chép cho Trần Nhân Tông, nhưng Đại Việt sử ký toàn thư ghi rõ Thượng hoàng Trần Thánh Tông làm vào tháng Năm năm Kỷ Sửu (1289) sau kháng chiến chống Nguyên lần ba, còn Toàn Trần thi tập không chép cho Nhân Tông nên ban biên soạn xếp về Trần Thánh Tông. Ngoài ra, ở phần Huyền Quang, sách Thích thị bảo đỉnh hành trì quốc ngữ văn bia dù ghi tên ông nhưng qua khảo chứng bị loại vì không phải tác phẩm đích thực của ông, cho thấy tầm quan trọng của đối chiếu đa thư tịch như ĐVSKTT, Thiền uyển tập anh và Việt âm thi tập."
        ),
        "key_facts": [
            "Trong Thượng sĩ ngữ lục của Trần Tung có bài Tĩnh Bang cảnh vật trùng với Trần Quang Khải và bài Tứ sơn trùng với Trần Thái Tông.",
            "Bài Chơi hành cung Thiên Trường từng bị Hoàng Việt thi tuyển gán cho Trần Nhân Tông, nhưng ĐVSKTT ghi do Thượng hoàng Trần Thánh Tông làm năm 1289.",
            "Tác phẩm Thích thị bảo đỉnh hành trì quốc ngữ văn bia ghi tên Huyền Quang nhưng được nhóm biên soạn khảo chứng là ngụy tác.",
            "Việc khảo đính VPO_03 dựa trên đối chiếu chéo nhiều thư tịch như ĐVSKTT, Việt âm thi tập, Toàn Việt thi lục và Thượng sĩ ngữ lục.",
        ],
    },

    # --- CROSS (6 questions: q_079..q_084) ---
    {
        "scope": "CROSS",
        "source_doc_ids": ["VPO_02_doc_001", "VPO_02_doc_013", "VPO_02_doc_014", "VPO_03_doc_001", "VPO_03_doc_002", "VPO_03_doc_018", "VPO_03_doc_050"],
        "question": "Các tác phẩm và trước tác văn học Phật giáo Việt Nam xuất hiện trong cả VPO_02 (Ngô Chân Lưu) và VPO_03 (Trần Thái Tông, Tuệ Trung Thượng Sĩ, Pháp Loa) nối tiếp nhau ra sao về dòng truyền thừa và gắn kết với triều đình?",
        "reference_answer": (
            "Đối chiếu VPO_02 và VPO_03 cho thấy dòng mạch Phật giáo nhập thế gắn bó mật thiết với quyền lực chính trị từ thế kỷ X sang thế kỷ XIII–XIV. Mở đầu ở VPO_02, Ngô Chân Lưu (933–1011) trở thành thế hệ thứ tư dòng thiền Quan Bích, được vua Đinh Tiên Hoàng phong làm Tăng thống Khuông Việt đại sư và trực tiếp soạn bài từ Nguyễn lang quy năm 987 để thực hiện nhiệm vụ bang giao tiễn sứ giả Lý Giác của nhà Tống. Kế tiếp ở VPO_03 sang thời Trần, Phật giáo không chỉ là ngoại giao mà trở thành tư tưởng chủ đạo ngay từ bậc đế vương và hoàng tộc: Trần Thái Tông nghiên cứu cả Nho–Phật, viết Khóa hư lục và Niêm tụng kệ; cư sĩ hoàng tộc Tuệ Trung Thượng Sĩ Trần Tung vừa tham gia đánh thắng giặc Nguyên–Mông năm 1285, 1288 vừa là bậc thầy khai tâm cho Trần Nhân Tông sáng lập dòng Thiền Trúc Lâm thống nhất; sau đó Pháp Loa nhận y bát năm 1308 và trực tiếp ghi chép, san khắc lại ngữ lục của cả Trần Tung lẫn Trần Nhân Tông dưới sự hộ trì của vua Trần Anh Tông."
        ),
        "key_facts": [
            "Trong VPO_02, Khuông Việt đại sư Ngô Chân Lưu thuộc thế hệ thứ tư dòng thiền Quan Bích, giữ chức Tăng thống thời Đinh và sáng tác bài từ ngoại giao Nguyễn lang quy năm 987.",
            "Trong VPO_03, vua Trần Thái Tông (1218–1277) vừa trị quốc kháng chiến vừa soạn Khóa hư lục và Niêm tụng kệ.",
            "Tuệ Trung Thượng Sĩ Trần Tung vừa lập công trong kháng chiến chống Nguyên–Mông vừa ảnh hưởng trực tiếp tới Thiền phái Trúc Lâm của Trần Nhân Tông.",
            "Đệ nhị tổ Pháp Loa (nhận y bát năm 1308) kết nối di sản bằng việc ghi chép và khắc in tác phẩm của Trần Tung và Trần Nhân Tông.",
        ],
    },
    {
        "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_001", "VPO_01_doc_002", "VPO_01_doc_018", "VPO_03_doc_032", "VPO_03_doc_038", "VPO_03_doc_061"],
        "question": "So sánh tư tưởng trị quốc và vai trò của lòng dân giữa các tác phẩm cổ văn Trung Hoa trong VPO_01 (Tử Sản, Thiệu Công, Âu Dương Tu) với đường lối chính trị của triều Trần trong VPO_03 (Trần Quốc Tuấn, Trần Nhân Tông, Trần Minh Tông)?",
        "reference_answer": (
            "Cả VPO_01 và VPO_03 đều coi lòng dân là gốc rễ tồn vong của quốc gia nhưng triển khai theo hai ngữ cảnh khác nhau. Trong VPO_01, các thiên chính luận Trung Hoa nhấn mạnh nguyên lý cân bằng quyền lực và tiếp nhận phản biện từ bên dưới: Tử Sản chỉ ra phải kết hợp khoan hòa và nghiêm khắc để dân vừa phục vừa không nhờn; Thiệu Công cảnh báo Chu Lệ Vương rằng bịt miệng dân nguy hơn vỡ đê; Âu Dương Tu khẳng định vị vua biết dùng người nhưng bỏ ngoài tai ý dân tất dẫn đến bại vong như Triệu vương dùng Triệu Quát. Sang VPO_03, triều Trần chuyển hóa nguyên lý trọng dân thành đường lối giữ nước cụ thể trước ngoại xâm và nội trị: Trần Quốc Tuấn coi dân là nền tảng xã tắc và quân là lông cánh trong chiến lược toàn dân kháng Nguyên; Trần Nhân Tông triệu tập hội nghị Diên Hồng hỏi ý bô lão cả nước và chủ trương nới sức dân; đến Trần Minh Tông tiếp tục thu hồi ruộng đất vương hầu lấn chiếm để bảo vệ dân sản xuất dù giảm dần vai trò Phật giáo để đề cao Nho học."
        ),
        "key_facts": [
            "Trong VPO_01, Tử Sản đề xuất kết hợp khoan hòa và uy vũ, Thiệu Công ví cấm dân nói như ngăn sông và Âu Dương Tu nhấn mạnh không được bỏ mặc lòng dân khi dùng người.",
            "Trong VPO_03, Trần Quốc Tuấn xác định dân là nền tảng của xã tắc làm cơ sở cho chiến lược kháng chiến chống Nguyên–Mông.",
            "Vua Trần Nhân Tông hiện thực hóa tinh thần thân dân qua hội nghị Diên Hồng và chủ trương khoan hòa, nới sức dân.",
            "Vua Trần Minh Tông tiếp tục bảo vệ dân qua việc giải quyết tranh chấp, đòi vương hầu trả ruộng lấn chiếm và đẩy mạnh Nho học.",
        ],
    },
    {
        "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_023", "VPO_02_doc_016", "VPO_02_doc_026", "VPO_03_doc_054", "VPO_03_doc_067"],
        "question": "Vấn đề chuyển hóa và Việt hóa các thể loại văn học gốc Trung Hoa (song thất lục bát, truyền kỳ, từ chữ Nôm, thơ Đường luật/Thiền) được phản ánh như thế nào qua các dẫn chứng cụ thể trong cả VPO_01, VPO_02 và VPO_03?",
        "reference_answer": (
            "Ba bộ sách phản ánh ba phương diện tiếp biến và Việt hóa sáng tạo thể loại văn học Đông Á. Ở VPO_01, bên cạnh tản văn và phú cổ điển Trung Hoa, các tác gia Việt Nam sáng tạo giao thoa hình thức độc đáo như Đinh Nhật Thận viết chữ Hán nhưng theo thể song thất lục bát vốn là thể riêng của quốc âm trong Thu dạ lữ hoài ngâm, hay bản dịch Cầm giả dẫn của Nguyễn Du chuyển sang song thất lục bát. Ở VPO_02, quá trình Việt hóa thể loại từ gốc Tống diễn ra từ tiếp nhận âm luật Hán tự (Ngô Chân Lưu), đưa vào văn xuôi truyền kỳ (Đoàn Thị Điểm đưa 6 bài từ vào Truyền kì tân phả trong khi Nguyễn Dữ bỏ qua), đến đỉnh cao Phạm Thái sáng tác từ hoàn toàn bằng chữ Nôm trong Sơ kính tân trang. Còn ở VPO_03, các thiền sư và văn thần Lý–Trần vừa kế thừa Niêm tụng kệ, công án (Trần Cảnh, Trần Tung) vừa đưa mỹ cảm bình dị và tinh thần tự chủ Đại Việt vào thơ chữ Hán thời Trần."
        ),
        "key_facts": [
            "VPO_01 ghi nhận Đinh Nhật Thận viết bài Thu dạ lữ hoài ngâm bằng chữ Hán nhưng theo thể thơ quốc âm song thất lục bát.",
            "VPO_02 cho thấy quá trình Việt hóa thể từ từ chữ Hán (Ngô Chân Lưu, Đoàn Thị Điểm) đến sáng tác hoàn toàn bằng chữ Nôm của Phạm Thái trong Sơ kính tân trang.",
            "Cũng trong VPO_02, từ chịu ảnh hưởng Tống từ và Tiễn đăng tân thoại (16 bài từ của Cù Hựu) được Đoàn Thị Điểm biến đổi vào Truyền kì tân phả.",
            "VPO_03 thể hiện sự tiếp biến hình thức Niêm tụng kệ và thơ Thiền Trung Hoa thành tiếng nói tự chủ văn hóa của dòng Thiền Trúc Lâm và thi đàn nhà Trần.",
        ],
    },
    {
        "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_011", "VPO_02_doc_001", "VPO_02_doc_010", "VPO_02_doc_014", "VPO_02_doc_023", "VPO_02_doc_028", "VPO_03_doc_056", "VPO_03_doc_066", "VPO_03_doc_067"],
        "question": "Các tác phẩm và câu chuyện về ngoại giao, đi sứ phương Bắc (nhà Tống, Nguyên, Thanh) hoặc tiếp đón sứ thần xuất hiện ở những tác gia nào qua VPO_02 và VPO_03, và gắn với sự kiện gì?",
        "reference_answer": (
            "Hoạt động ngoại giao bang giao phương Bắc là bối cảnh sản sinh nhiều tác phẩm giá trị được ghi trong VPO_02 và VPO_03. Trong VPO_02, cột mốc sớm nhất là năm 987 khi Thiền sư Ngô Chân Lưu soạn bài từ Nguyễn lang quy tiễn sứ giả nhà Tống Lý Giác; đến cuối thế kỷ XVIII, Phan Huy Ích cùng Ngô Thì Nhậm phụ trách bang giao cho vua Quang Trung sau chiến thắng năm 1789, sáng tác bài từ gửi Tổng đốc Phúc Khang An và 10 bài chúc thọ Càn Long 80 tuổi khi đi sứ năm 1790; sang thời Nguyễn, Phan Huy Chú hai lần đi sứ nhà Thanh và soạn 8 bài từ vịnh Tiêu Tương bát cảnh nhân chuyến đi năm 1826, còn Nguyễn Thuật cũng từng làm Chánh sứ sang nhà Thanh. Ở VPO_03, truyền thống ngoại giao cứng cỏi thời Trần nổi bật với Trạng nguyên Mạc Đĩnh Chi đi sứ nhà Nguyên năm 1308 ứng đối trôi chảy khiến quan lại Trung Quốc kính nể; bên cạnh đó Huyền Quang trước khi đi tu từng công tác tại Viện nội hàn và giữ nhiệm vụ tiếp sứ Bắc, còn Trần Cảnh thời trẻ từng đóng giả lái buôn sang đất Tống thăm dò tình hình láng giềng."
        ),
        "key_facts": [
            "Ở VPO_02, Ngô Chân Lưu soạn Nguyễn lang quy năm 987 tiễn sứ Tống Lý Giác; Phan Huy Ích soạn 11 bài từ bang giao Tây Sơn–Thanh (1789–1790).",
            "Cũng trong VPO_02, Phan Huy Chú soạn 8 bài từ Tiêu Tương bát cảnh khi đi sứ Thanh năm 1826, và Nguyễn Thuật từng làm Chánh sứ sang Thanh.",
            "Ở VPO_03, Trạng nguyên Mạc Đĩnh Chi đi sứ nhà Nguyên năm 1308 ứng đối xuất sắc làm tăng quốc thể Đại Việt.",
            "VPO_03 còn ghi nhận Huyền Quang từng làm ở Viện nội hàn giữ việc tiếp sứ Bắc và Trần Thái Tông từng giả dạng lái buôn sang đất Tống.",
        ],
    },
    {
        "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_017", "VPO_02_doc_004", "VPO_02_doc_030", "VPO_02_doc_036", "VPO_03_doc_026"],
        "question": "Các tác gia Đường–Tống nổi tiếng như Tô Thức (Tô Đông Pha), Âu Dương Tu, Phạm Trọng Yêm, Liễu Tông Nguyên xuất hiện với tư cách và góc nhìn khác nhau thế nào giữa VPO_01 (với tư cách tác giả văn tuyển) và VPO_02 (trong diễn ngôn phê bình từ học)?",
        "reference_answer": (
            "Sự xuất hiện của các danh gia Đường–Tống cho thấy hai góc độ tiếp nhận khác nhau giữa VPO_01 và VPO_02. Trong VPO_01, Liễu Tông Nguyên, Phạm Trọng Yêm và Âu Dương Tu hiện diện trực tiếp với tư cách tác giả của các thiên văn xuôi kiệt tác: Liễu Tông Nguyên với Bổ xà giả thuyết và thư chúc mừng Vương Tham Nguyên, Phạm Trọng Yêm với Nhạc Dương lâu ký, còn Âu Dương Tu với thiên chính luận Vi quân nan (trong tiểu dẫn được giới thiệu là một trong Đường Tống bát đại gia). Ngược lại, trong VPO_02, các danh nho Tống–Đường trở thành đối tượng tham chiếu trong lịch sử lý luận và phong cách thể loại từ: Tô Thức (Tô Tử Chiêm, đại diện phái Hào phóng) được dẫn qua bài Xích Bích hoài cổ điệu Niệm Nô kiều nhưng bị Trần Ứng Hành và Trần Sư Đạo phê bình là lấy thơ làm từ, đánh mất vẻ uyển ước mềm mại vốn có; còn trong thư Dữ Trọng Cung luận điền từ của Miên Trinh ở Phụ lục 1, nhóm cổ văn gia gồm Âu Dương Tu, Tô Thức, Liễu Tông Nguyên cùng Hàn Dũ được dẫn để đối chiếu quan niệm văn dĩ tải đạo của Phương Vọng Khê."
        ),
        "key_facts": [
            "Trong VPO_01, Liễu Tông Nguyên, Phạm Trọng Yêm và Âu Dương Tu được tuyển trực tiếp tác phẩm tản văn, ký và nghị luận cùng tiểu sử chi tiết.",
            "Âu Dương Tu trong VPO_01 được giới thiệu thuộc nhóm tám nhà giỏi cổ văn thời Đường–Tống.",
            "Trong VPO_02, Tô Thức (phái Hào phóng) được đối chiếu cùng điệu Niệm Nô kiều nhưng bị Trần Ứng Hành và Trần Sư Đạo chê là lấy thơ làm từ.",
            "Ở Phụ lục 1 của VPO_02, Miên Trinh nhắc đến Liễu, Âu, Tô, Hàn để bàn về mối quan hệ giữa văn cổ điển tải đạo và thể loại từ.",
        ],
    },
    {
        "scope": "CROSS",
        "source_doc_ids": ["VPO_01_doc_002", "VPO_01_doc_015", "VPO_02_doc_014", "VPO_03_doc_035", "VPO_03_doc_051"],
        "question": "So sánh phương pháp chú giải, khảo dị văn bản và kiểm chứng thư tịch giữa ba công trình VPO_01, VPO_02 và VPO_03 qua các ví dụ cụ thể trong corpus?",
        "reference_answer": (
            "Mỗi bộ sách có phương thức xử lý văn bản phục vụ độc giả riêng nhưng đều dựa trên chú thích điển cố và đối chiếu thư tịch. VPO_01 (Hán Văn Tinh Túy của Lãng Nhân) tổ chức theo trình tự: tiểu dẫn thân thế tác giả và xuất xứ sách (như giải thích Lễ ký từ 131 xuống 49 thiên), phần phiên âm kèm dịch xuôi, rồi bản dịch thơ song song kèm chú thích điển tích (bia Tiên Phúc, tích Trang Tích). VPO_02 (Phạm Văn Ánh) chú trọng giám định thể loại và phục nguyên tên điệu bị sao chép sai: đối chiếu Thiền uyển tập anh thời Lê–Nguyễn với Đại Việt sử ký toàn thư để hiệu chỉnh Ngọc lang quy/Vương lang quy thành Nguyễn lang quy, hoặc dẫn châu phê của Tự Đức chỉnh cú thức bài của Nguyễn Thuật. Còn VPO_03 (Thơ Văn Lý – Trần do Nguyễn Huệ Chi chủ biên) áp dụng quy chuẩn khảo cứu nghiêm ngặt với mục Khảo đính liệt kê dị bản từ ĐVSKTT, Việt âm thi tập, Toàn Việt thi lục, chỉ rõ các bài trùng hoặc ngụy tác như trường hợp Thích thị bảo đỉnh hành trì quốc ngữ văn bia."
        ),
        "key_facts": [
            "VPO_01 (Lãng Nhân) tổ chức văn bản gồm tiểu dẫn tác giả/sách, phiên âm đối chiếu dịch nghĩa từng đoạn, bản dịch thơ và chú thích điển cố.",
            "VPO_02 (Phạm Văn Ánh) tập trung giám định tên điệu từ và sửa lỗi sao chép qua truyền bản như hiệu chỉnh Nguyễn lang quy hay đối chiếu châu phê Tự Đức.",
            "VPO_03 (Nguyễn Huệ Chi chủ biên) tách riêng mục Khảo đính liệt kê dị bản từ nhiều bộ thư tịch cổ và loại trừ bài trùng hoặc ngụy tác.",
            "Cả VPO_02 và VPO_03 đều lấy các bộ chính sử, thiền sử chung như Đại Việt sử ký toàn thư và Thiền uyển tập anh làm nguồn kiểm chứng gốc.",
        ],
    },
]


def load_corpus_docs(docs_path: Path) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    with open(docs_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            docs[d["doc_id"]] = d
    return docs


def build_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # Sort Group A deterministically: by persona_idx, task_idx, preserving order (3 per cell)
    if len(GROUP_A_SPECS) != 60:
        raise ValueError(f"Expected 60 Group A items, got {len(GROUP_A_SPECS)}")
    if len(GROUP_B_SPECS) != 24:
        raise ValueError(f"Expected 24 Group B items, got {len(GROUP_B_SPECS)}")

    qid_num = 1
    for item in GROUP_A_SPECS:
        records.append({
            "qid": f"q_{qid_num:03d}",
            "group": "A",
            "scope": item["scope"],
            "user_persona": PERSONAS[item["persona_idx"]],
            "task": TASKS[item["task_idx"]],
            "question": item["question"].strip(),
            "reference_answer": "",
            "key_facts": [],
            "source_doc_ids": item["source_doc_ids"],
        })
        qid_num += 1

    for item in GROUP_B_SPECS:
        records.append({
            "qid": f"q_{qid_num:03d}",
            "group": "B",
            "scope": item["scope"],
            "user_persona": "Đánh giá đa dữ kiện có đối chứng văn bản (Grounded Multi-fact QA)",
            "task": "Tổng hợp dữ kiện kiểm chứng từ văn bản gốc",
            "question": item["question"].strip(),
            "reference_answer": item["reference_answer"].strip(),
            "key_facts": [kf.strip() for kf in item["key_facts"]],
            "source_doc_ids": item["source_doc_ids"],
        })
        qid_num += 1

    return records


def _strip_accents_lower(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", text).lower()


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE))


def verify_dataset(records: list[dict[str, Any]], docs: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    if len(records) != 84:
        errors.append(f"Expected 84 records, got {len(records)}")

    expected_qids = [f"q_{i:03d}" for i in range(1, 85)]
    actual_qids = [r["qid"] for r in records]
    if actual_qids != expected_qids:
        errors.append("qids are not sequential q_001..q_084")

    group_counts = Counter(r["group"] for r in records)
    if group_counts != Counter({"A": 60, "B": 24}):
        errors.append(f"Unexpected group counts: {dict(group_counts)}")

    scope_counts = Counter(r["scope"] for r in records)
    expected_scopes = Counter({"VPO_01": 18, "VPO_02": 21, "VPO_03": 21, "CROSS": 24})
    if scope_counts != expected_scopes:
        errors.append(f"Unexpected total scope counts: {dict(scope_counts)} != {dict(expected_scopes)}")

    # Group A 5 x 4 x 3 matrix + scope counts
    group_a = [r for r in records if r["group"] == "A"]
    ga_scopes = Counter(r["scope"] for r in group_a)
    if ga_scopes != Counter({"VPO_01": 12, "VPO_02": 15, "VPO_03": 15, "CROSS": 18}):
        errors.append(f"Unexpected Group A scope counts: {dict(ga_scopes)}")

    matrix = Counter((r["user_persona"], r["task"]) for r in group_a)
    if len(matrix) != 20 or any(v != 3 for v in matrix.values()):
        errors.append(f"Group A persona x task matrix is not strictly 5x4x3: {dict(matrix)}")

    # Group B checks
    group_b = [r for r in records if r["group"] == "B"]
    gb_scopes = Counter(r["scope"] for r in group_b)
    if gb_scopes != Counter({"VPO_01": 6, "VPO_02": 6, "VPO_03": 6, "CROSS": 6}):
        errors.append(f"Unexpected Group B scope counts: {dict(gb_scopes)}")

    ref_word_counts: list[int] = []
    kf_counts: list[int] = []
    ungrounded_facts: list[tuple[str, int, str]] = []

    for r in records:
        if not r["source_doc_ids"]:
            errors.append(f"{r['qid']} has empty source_doc_ids")
        missing = [did for did in r["source_doc_ids"] if did not in docs]
        if missing:
            errors.append(f"{r['qid']} references unknown doc_ids: {missing}")
        else:
            books = {docs[did]["book_id"] for did in r["source_doc_ids"]}
            if r["scope"] == "CROSS" and len(books) < 2:
                errors.append(f"{r['qid']} is CROSS but spans only {books}")
            elif r["scope"] in {"VPO_01", "VPO_02", "VPO_03"} and books != {r["scope"]}:
                errors.append(f"{r['qid']} scope={r['scope']} mismatch source books={books}")

        # Ensure no TagRAG jargon leaks into questions
        q_low = r["question"].lower()
        for banned in ["domain tag", "object tag", "dag", "knowledge fusion", "tagrag"]:
            if banned in q_low:
                errors.append(f"{r['qid']} leaks TagRAG term {banned!r}")

    # Lexical grounding check on Group B
    for r in group_b:
        wc = len(r["reference_answer"].split())
        ref_word_counts.append(wc)
        if wc < 60:
            errors.append(f"{r['qid']} reference_answer too short ({wc} words < 60)")
        kfs = r["key_facts"]
        kf_counts.append(len(kfs))
        if not (4 <= len(kfs) <= 6):
            errors.append(f"{r['qid']} key_facts count {len(kfs)} outside [4, 6]")

        combined_src = _strip_accents_lower(
            " ".join(docs[did]["text"] for did in r["source_doc_ids"] if did in docs)
        )
        ref_nums = re.findall(r"\b\d{3,4}\b", r["reference_answer"])
        missing_ref_nums = [n for n in ref_nums if n not in combined_src]
        if missing_ref_nums:
            ungrounded_facts.append((r["qid"], -1, f"missing_ref_nums={missing_ref_nums}"))
        for idx, kf in enumerate(kfs):
            # Extract multi-digit years/numbers (4-digit or specific numbers) & capitalized anchors
            nums = re.findall(r"\b\d{3,4}\b", kf)
            missing_nums = [n for n in nums if n not in combined_src]
            # Check content words overlap
            kf_words = [w for w in _word_tokens(_strip_accents_lower(kf)) if len(w) >= 3]
            matched_words = sum(1 for w in kf_words if w in combined_src)
            ratio = matched_words / max(1, len(kf_words))
            if missing_nums:
                ungrounded_facts.append((r["qid"], idx, f"missing_nums={missing_nums}: {kf}"))
            elif ratio < 0.65:
                warnings.append(f"{r['qid']} kf[{idx}] low lexical overlap ({ratio:.2f}): {kf}")

    # Pairwise Jaccard similarity check (< 0.55)
    toks = [_word_tokens(r["question"]) for r in records]
    max_jacc = 0.0
    max_pair: tuple[str, str] | None = None
    high_pairs: list[tuple[str, str, float]] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            inter = len(toks[i] & toks[j])
            union = len(toks[i] | toks[j])
            jacc = inter / max(1, union)
            if jacc > max_jacc:
                max_jacc = jacc
                max_pair = (records[i]["qid"], records[j]["qid"])
            if jacc >= 0.55:
                high_pairs.append((records[i]["qid"], records[j]["qid"], round(jacc, 4)))

    if high_pairs:
        errors.append(f"Pairwise Jaccard >= 0.55 found: {high_pairs}")
    if ungrounded_facts:
        errors.append(f"Ungrounded numbers in Group B key_facts: {ungrounded_facts}")

    report = {
        "total_questions": len(records),
        "group_counts": dict(group_counts),
        "scope_counts_total": dict(scope_counts),
        "scope_counts_group_a": dict(ga_scopes),
        "scope_counts_group_b": dict(gb_scopes),
        "group_a_persona_task_cells": len(matrix),
        "max_pairwise_jaccard": round(max_jacc, 4),
        "max_jaccard_pair": max_pair,
        "group_b_ref_words_min": min(ref_word_counts) if ref_word_counts else 0,
        "group_b_ref_words_avg": round(sum(ref_word_counts) / max(1, len(ref_word_counts)), 1),
        "group_b_ref_words_max": max(ref_word_counts) if ref_word_counts else 0,
        "group_b_key_facts_total": sum(kf_counts),
        "group_b_key_facts_min": min(kf_counts) if kf_counts else 0,
        "group_b_key_facts_max": max(kf_counts) if kf_counts else 0,
        "warnings": warnings,
        "errors": errors,
    }
    return len(errors) == 0, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and validate data/eval/eval_questions.jsonl")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_PATH, help="Path to corpus_docs.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output path for eval_questions.jsonl")
    parser.add_argument("--build", action="store_true", help="Write eval_questions.jsonl from curated specs")
    parser.add_argument("--verify", action="store_true", help="Verify generated/existing eval_questions.jsonl")
    args = parser.parse_args()

    if not args.build and not args.verify:
        args.build = True
        args.verify = True

    docs = load_corpus_docs(args.docs)

    if args.build:
        records = build_records()
        ok, report = verify_dataset(records, docs)
        if not ok:
            print(json.dumps(report, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} questions to {args.out}")

    if args.verify:
        with open(args.out, "r", encoding="utf-8") as f:
            loaded = [json.loads(line) for line in f if line.strip()]
        ok, report = verify_dataset(loaded, docs)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not ok:
            print("VERIFICATION FAILED", file=sys.stderr)
            return 1
        print("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
