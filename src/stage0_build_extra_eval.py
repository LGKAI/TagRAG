#!/usr/bin/env python3
"""Build and strictly verify Stage 6 Extra Evaluation Benchmark (`data/extra/extra_questions.jsonl`):
  - 8 questions on VPO_04 (Truyền kỳ mạn lục — Nguyễn Dữ): 4 Group A (Global) + 4 Group B (Multi-fact)
  - 8 questions on EXT_01 (Vi-AI-NLP Wikipedia corpus): 4 Group A (Global) + 4 Group B (Multi-fact)

Verifies:
  - 100% source_doc_ids exist in extra_vpo04_docs.jsonl / extra_ext01_docs.jsonl
  - 100% Group B key_facts lexically match the union of their source documents
  - Max pairwise question Jaccard < 0.45
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stage4_evaluate import score_key_fact_lexical  # noqa: E402

EXTRA_QUESTIONS: list[dict[str, Any]] = [
    # --- VPO_04: Group A (Global Synthesis) ---
    {
        "qid": "qx_001",
        "group": "A",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Tư tưởng nhân đạo, tinh thần phê phán cường quyền và quan niệm Nho–Phật–Đạo của Nguyễn Dữ được thể hiện xuyên suốt qua những truyện tiêu biểu nào trong Truyền kỳ mạn lục?",
        "source_doc_ids": ["VPO_04_doc_001", "VPO_04_doc_009", "VPO_04_doc_013", "VPO_04_doc_017"],
    },
    {
        "qid": "qx_002",
        "group": "A",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Hình tượng người phụ nữ đức hạnh và bi kịch thân phận trong xã hội phong kiến được Nguyễn Dữ khắc họa như thế nào qua các thiên truyện về người nghĩa phụ Khoái Châu, nàng Túy Tiêu, Lệ Nương và người con gái Nam Xương?",
        "source_doc_ids": ["VPO_04_doc_003", "VPO_04_doc_015", "VPO_04_doc_017", "VPO_04_doc_019"],
    },
    {
        "qid": "qx_003",
        "group": "A",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Yếu tố kỳ ảo (cõi tiên, thủy phủ, âm ti và hồn ma) trong Truyền kỳ mạn lục đóng vai trò nghệ thuật gì trong việc phản ánh hiện thực lịch sử thời Trần–Hồ–Lê?",
        "source_doc_ids": ["VPO_04_doc_007", "VPO_04_doc_009", "VPO_04_doc_010", "VPO_04_doc_011"],
    },
    {
        "qid": "qx_004",
        "group": "A",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Hình tượng kẻ sĩ cương trực, ẩn dật và thái độ đối thoại với thời cuộc được thể hiện ra sao qua các nhân vật như Ngô Tử Văn, người tiều phu núi Na và cuộc nói chuyện thơ ở Kim Hoa?",
        "source_doc_ids": ["VPO_04_doc_009", "VPO_04_doc_013", "VPO_04_doc_020"],
    },
    # --- VPO_04: Group B (Grounded Multi-fact) ---
    {
        "qid": "qx_005",
        "group": "B",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Trong Chuyện chức phán sự ở đền Tản Viên, nhân vật Ngô Tử Văn đã thực hiện hành động nào đối với ngôi đền tà, phải đối chất với ai dưới Minh Ti và nhận kết cục ra sao?",
        "reference_answer": "Ngô Tử Văn tên là Soạn, người huyện Yên Dũng, đất Lạng Giang, vốn tính khảng khái nóng nảy. Thấy ngôi đền bị hồn tên tướng giặc nhà Minh (họ Thôi) chiếm giữ tác yêu tác quái, Tử Văn đốt đền trừ hại. Sau đó chàng lên cơn sốt, được Thổ công căn dặn sự thật rồi bị dẫn xuống Minh Ti đối chất trước Diêm Vương. Nhờ bản lĩnh cứng cỏi và chứng cứ tại đền Tản Viên, tên tướng giặc bị trừng trị, còn Tử Văn được sống lại và sau được tiến cử giữ chức phán sự ở đền Tản Viên.",
        "key_facts": [
            "Ngô Tử Văn đốt đền của tên tướng giặc để trừ hại cho dân",
            "Thổ công báo mộng kể rõ sự tình và chỉ dẫn Tử Văn trước khi xuống Minh Ti",
            "Tử Văn đối chất trực tiếp với hồn tướng giặc trước Diêm Vương",
            "Tử Văn được tiến cử giữ chức phán sự ở đền Tản Viên",
        ],
        "source_doc_ids": ["VPO_04_doc_009"],
    },
    {
        "qid": "qx_006",
        "group": "B",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Trong Chuyện người con gái Nam Xương, nỗi oan khuất của Vũ Thị Thiết bắt nguồn từ chi tiết nào, được minh oan nhờ điều gì và kết thúc ra sao?",
        "reference_answer": "Vũ Thị Thiết (Vũ Nương) người Nam Xương, lấy Trương Sinh. Khi chồng đi lính, nàng thường chỉ bóng mình trên vách bảo con là cha Đản. Lúc Trương Sinh trở về, nghe lời ngây thơ của con nên nghi vợ thất tiết, mắng nhiếc đuổi đi khiến nàng gieo mình xuống sông Hoàng Giang tự vẫn. Đêm nọ, khi thắp đèn thấy bóng mình trên vách, bé Đản chỉ vào gọi cha thì Trương Sinh mới hiểu nỗi oan. Sau nhờ Phan Lang truyền tin từ thủy cung, Trương Sinh lập đàn giải oan bên sông; Vũ Nương hiện về nói lời tạ từ rồi biến mất.",
        "key_facts": [
            "Vũ Thị Thiết kết hôn với Trương Sinh ở Nam Xương",
            "Nàng chỉ bóng mình trên vách bảo con là cha khiến Trương Sinh hiểu lầm",
            "Vũ Nương gieo mình xuống sông Hoàng Giang tự vẫn",
            "Phan Lang gặp Vũ Nương và truyền tin giúp Trương Sinh lập đàn giải oan",
        ],
        "source_doc_ids": ["VPO_04_doc_017"],
    },
    {
        "qid": "qx_007",
        "group": "B",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Trong Chuyện Từ Thức lấy vợ tiên, Từ Thức làm quan ở đâu, cứu giúp ai trong hội xem hoa và điều gì xảy ra khi chàng trở về trần gian?",
        "reference_answer": "Từ Thức người Hóa Châu, từng làm tri huyện Tiên Du. Trong hội xem hoa mẫu đơn ở chùa, chàng cởi áo cừu chuộc lỗi cho một cô gái làm gãy cành hoa, rồi sau đó từ quan đi ngoạn cảnh. Khi lạc vào động tiên, chàng gặp lại nàng Giáng Hương và kết duyên vợ chồng. Ở cõi tiên một năm nhưng nhớ quê xin về thăm, lúc trở lại trần thế thì đã trải qua tám mươi năm, vật đổi sao dời, xe mây hóa thành chim loan bay mất.",
        "key_facts": [
            "Từ Thức từng làm tri huyện Tiên Du rồi từ quan đi ngoạn cảnh",
            "Từ Thức cởi áo chuộc lỗi cho cô gái làm gãy cành hoa mẫu đơn",
            "Từ Thức kết duyên cùng tiên nữ Giáng Hương trong động tiên",
            "Khi Từ Thức trở về trần gian thì đã qua nhiều chục năm và vật đổi sao dời",
        ],
        "source_doc_ids": ["VPO_04_doc_010"],
    },
    {
        "qid": "qx_008",
        "group": "B",
        "scope": "VPO_04",
        "domain": "han_viet",
        "question": "Bài giới thiệu mở đầu về Truyền kỳ mạn lục nêu rõ tác giả Nguyễn Dữ sống vào thời đại nào, quê ở đâu và giá trị văn học cốt lõi của tác phẩm là gì?",
        "reference_answer": "Truyền kỳ mạn lục do Nguyễn Dữ sáng tác vào khoảng thế kỷ XVI, người huyện Trường Tân (Hải Dương), học trò của Trạng Trình Nguyễn Bỉnh Khiêm. Tác phẩm viết bằng chữ Hán gồm 20 truyện, được Vũ Khâm Lân ca ngợi là thiên cổ kỳ bút, kết hợp yếu tố kỳ ảo với hiện thực xã hội và lời bình giàu tinh thần nhân đạo, phê phán thói hư tật xấu của giai cấp thống trị.",
        "key_facts": [
            "Nguyễn Dữ sáng tác Truyền kỳ mạn lục bằng chữ Hán gồm hai mươi truyện",
            "Nguyễn Dữ là học trò của Nguyễn Bỉnh Khiêm",
            "Tác phẩm kết hợp yếu tố kỳ ảo với phản ánh hiện thực xã hội",
            "Vũ Khâm Lân ca ngợi tác phẩm là thiên cổ kỳ bút",
        ],
        "source_doc_ids": ["VPO_04_doc_001"],
    },
    # --- EXT_01: Group A (Cross-Domain Global Synthesis) ---
    {
        "qid": "qx_009",
        "group": "A",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "Mối quan hệ phân tầng giữa Trí tuệ nhân tạo, Học máy, Mạng thần kinh nhân tạo và Học sâu được định nghĩa và phát triển như thế nào?",
        "source_doc_ids": ["EXT_01_doc_001", "EXT_01_doc_002", "EXT_01_doc_003", "EXT_01_doc_006"],
    },
    {
        "qid": "qx_010",
        "group": "A",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "Kiến trúc Transformer và cơ chế chú ý (attention) đã tạo ra bước ngoặt như thế nào đối với Xử lý ngôn ngữ tự nhiên và Mô hình ngôn ngữ lớn?",
        "source_doc_ids": ["EXT_01_doc_004", "EXT_01_doc_005", "EXT_01_doc_007"],
    },
    {
        "qid": "qx_011",
        "group": "A",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "Sơ đồ tri thức (Knowledge Graph) và Truy hồi thông tin (Information Retrieval) phối hợp bổ trợ cho nhau như thế nào trong các hệ thống tìm kiếm và khai phá dữ liệu hiện đại?",
        "source_doc_ids": ["EXT_01_doc_008", "EXT_01_doc_009", "EXT_01_doc_010"],
    },
    {
        "qid": "qx_012",
        "group": "A",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "So sánh nguyên lý học và phạm vi ứng dụng giữa Học máy truyền thống, Học sâu, Học tăng cường và Thị giác máy tính.",
        "source_doc_ids": ["EXT_01_doc_002", "EXT_01_doc_003", "EXT_01_doc_011", "EXT_01_doc_012"],
    },
    # --- EXT_01: Group B (Cross-Domain Grounded Multi-fact) ---
    {
        "qid": "qx_013",
        "group": "B",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "Kiến trúc Transformer được giới thiệu vào năm nào, bởi nhóm nghiên cứu nào và sử dụng cơ chế cốt lõi gì thay cho mạng hồi quy tuần tự?",
        "reference_answer": "Kiến trúc Transformer được giới thiệu vào năm 2017 bởi các nhà nghiên cứu tại Google trong bài báo Attention Is All You Need. Khác với mạng nơ-ron hồi quy (RNN) xử lý tuần tự, Transformer sử dụng cơ chế tự chú ý (self-attention) cho phép xử lý song song toàn bộ chuỗi đầu vào, trở thành nền tảng cho các mô hình ngôn ngữ lớn hiện đại như GPT và BERT.",
        "key_facts": [
            "Transformer được giới thiệu vào năm 2017 bởi các nhà nghiên cứu Google",
            "Transformer dựa trên cơ chế chú ý (attention) cho phép xử lý song song",
            "Transformer là nền tảng của các mô hình ngôn ngữ lớn hiện đại",
        ],
        "source_doc_ids": ["EXT_01_doc_007", "EXT_01_doc_005"],
    },
    {
        "qid": "qx_014",
        "group": "B",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "Mô hình ngôn ngữ lớn (LLM) được huấn luyện theo cơ chế nền tảng nào, có những năng lực nổi bật gì và đối mặt với hạn chế nào?",
        "reference_answer": "Mô hình ngôn ngữ lớn là mô hình ngôn ngữ dựa trên kiến trúc mạng nơ-ron (chủ yếu là Transformer) với hàng tỷ tham số, được tiền huấn luyện tự giám sát trên kho văn bản khổng lồ để dự đoán token tiếp theo. LLM có khả năng sinh văn bản, tóm tắt, dịch thuật và trả lời câu hỏi, đồng thời thường được tinh chỉnh bằng học tăng cường từ phản hồi con người (RLHF), nhưng vẫn đối mặt với vấn đề ảo giác (hallucination) và thiên lệch dữ liệu.",
        "key_facts": [
            "Mô hình ngôn ngữ lớn sử dụng kiến trúc Transformer với số lượng tham số lớn",
            "Huấn luyện trên tập dữ liệu văn bản lớn để dự đoán từ hoặc token tiếp theo",
            "Mô hình ngôn ngữ lớn có thể gặp hiện tượng ảo giác hoặc thông tin sai lệch",
        ],
        "source_doc_ids": ["EXT_01_doc_005"],
    },
    {
        "qid": "qx_015",
        "group": "B",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "Sơ đồ tri thức (Knowledge Graph) biểu diễn thông tin theo cấu trúc nào và được ứng dụng vào những bài toán cụ thể nào?",
        "reference_answer": "Sơ đồ tri thức biểu diễn tri thức dưới dạng đồ thị gồm các nút (thực thể, khái niệm) và các cạnh (mối quan hệ ngữ nghĩa giữa chúng), thường gắn với ontology hoặc bộ ba chủ thể–vị ngữ–tân ngữ. Sơ đồ tri thức được ứng dụng rộng rãi trong công cụ tìm kiếm (như Google Knowledge Graph), hỏi đáp, hệ thống gợi ý và tích hợp dữ liệu.",
        "key_facts": [
            "Sơ đồ tri thức biểu diễn các thực thể và mối quan hệ dưới dạng đồ thị",
            "Google giới thiệu Knowledge Graph cho công cụ tìm kiếm",
            "Sơ đồ tri thức hỗ trợ tích hợp dữ liệu và truy vấn ngữ nghĩa",
        ],
        "source_doc_ids": ["EXT_01_doc_008"],
    },
    {
        "qid": "qx_016",
        "group": "B",
        "scope": "EXT_01",
        "domain": "ai_nlp",
        "question": "Học tăng cường (Reinforcement Learning) khác gì với học có giám sát về cơ chế tương tác với môi trường và mục tiêu tối ưu hóa?",
        "reference_answer": "Học tăng cường là một nhánh của học máy trong đó tác tử (agent) tương tác với môi trường thông qua các hành động để tối đa hóa tổng phần thưởng tích lũy theo thời gian. Khác với học có giám sát cần tập dữ liệu có nhãn đầu vào–đầu ra sẵn, học tăng cường học qua thử và sai, thường được mô hình hóa bằng quá trình quyết định Markov (MDP) và cân bằng giữa khám phá và khai thác.",
        "key_facts": [
            "Học tăng cường cho phép tác tử tương tác với môi trường để tối đa hóa phần thưởng",
            "Khác với học có giám sát vì không yêu cầu cặp dữ liệu đầu vào đầu ra có nhãn sẵn",
            "Học tăng cường thường được mô hình hóa bằng quá trình quyết định Markov",
        ],
        "source_doc_ids": ["EXT_01_doc_012"],
    },
]


def verify_extra_questions(extra_dir: Path, questions: list[dict[str, Any]]) -> dict[str, Any]:
    docs: dict[str, dict[str, Any]] = {}
    for fn in ("extra_vpo04_docs.jsonl", "extra_ext01_docs.jsonl"):
        for l in (extra_dir / fn).read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                docs[d["doc_id"]] = d

    errors: list[str] = []
    total_facts = 0
    matched_facts = 0

    # Check source_doc_ids and Group B key_facts against source docs
    for q in questions:
        missing = [did for did in q.get("source_doc_ids", []) if did not in docs]
        if missing:
            errors.append(f"{q['qid']}: missing source_doc_ids {missing}")
            continue
        union_text = "\n".join(docs[did]["text"] for did in q["source_doc_ids"])
        if q.get("group") == "B":
            for fact in q.get("key_facts", []):
                total_facts += 1
                res = score_key_fact_lexical(fact, union_text)
                if res["matched"]:
                    matched_facts += 1
                else:
                    errors.append(f"{q['qid']}: key_fact not grounded in source docs -> {fact!r}")

    # Pairwise question Jaccard
    q_sets = [set(re.findall(r"[0-9a-zà-ỹ]{2,}", q["question"].lower())) for q in questions]
    max_jacc = 0.0
    for i in range(len(q_sets)):
        for j in range(i + 1, len(q_sets)):
            u = len(q_sets[i] | q_sets[j])
            if u:
                max_jacc = max(max_jacc, len(q_sets[i] & q_sets[j]) / u)
    if max_jacc > 0.45:
        errors.append(f"max question Jaccard too high: {max_jacc:.4f}")

    return {
        "status": "PASS" if not errors else "FAIL",
        "num_questions": len(questions),
        "vpo04_questions": sum(1 for q in questions if q["scope"] == "VPO_04"),
        "ext01_questions": sum(1 for q in questions if q["scope"] == "EXT_01"),
        "group_a": sum(1 for q in questions if q["group"] == "A"),
        "group_b": sum(1 for q in questions if q["group"] == "B"),
        "total_key_facts": total_facts,
        "grounded_key_facts": matched_facts,
        "max_question_jaccard": round(max_jacc, 4),
        "errors": errors,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build and verify data/extra/extra_questions.jsonl.")
    p.add_argument("--extra-dir", type=Path, default=Path("data/extra"))
    args = p.parse_args()

    out_path = args.extra_dir / "extra_questions.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in EXTRA_QUESTIONS) + "\n",
        encoding="utf-8",
    )
    report = verify_extra_questions(args.extra_dir, EXTRA_QUESTIONS)
    (args.extra_dir / "extra_eval_verify.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
