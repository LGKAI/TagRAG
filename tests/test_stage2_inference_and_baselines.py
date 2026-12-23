"""Offline unit tests for Stage 2 TagRAG Inference, Ablations, and NaiveRAG/Zero-shot Baselines."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import stage2_baseline_naiverag as naive  # noqa: E402
import stage2_tagrag_infer as infer  # noqa: E402
from llm_client import MockLLMClient  # noqa: E402


class TestStage2InferenceAndBaselines(unittest.TestCase):
    def test_token_estimation_and_truncation(self) -> None:
        text = "Trần Thái Tông soạn Khóa hư lục và Niêm tụng kệ. " * 100
        self.assertGreater(infer.est_tokens(text), 300)
        truncated = infer.truncate_text_to_tokens(text, max_tokens=120)
        self.assertLessEqual(infer.est_tokens(truncated), 130)

    def test_build_context_full_vs_wo_chain_and_budget(self) -> None:
        graph = {
            "Vd": {
                "ROOT": {"level": 0, "descriptions": ["Miền gốc"]},
                "THIỀN TÔNG": {"level": 1, "descriptions": ["Tư tưởng Thiền"]},
                "KHÓA HƯ LỤC": {"level": 2, "descriptions": ["Tác phẩm Trần Thái Tông"]},
                "NIÊM TỤNG KỆ": {"level": 3, "descriptions": ["Tập kệ thiền"]},
            },
            "Ed_parents": {
                "KHÓA HƯ LỤC": ["THIỀN TÔNG"],
                "THIỀN TÔNG": ["ROOT"],
                "NIÊM TỤNG KỆ": ["KHÓA HƯ LỤC"],
            },
            "Ed_children": {
                "ROOT": ["THIỀN TÔNG"],
                "THIỀN TÔNG": ["KHÓA HƯ LỤC"],
                "KHÓA HƯ LỤC": ["NIÊM TỤNG KỆ"],
            },
        }
        summaries = {
            "ROOT": "Tổng quan văn học Hán–Việt trung đại.",
            "THIỀN TÔNG": "Dòng chảy Thiền học thời Lý–Trần.",
            "KHÓA HƯ LỤC": "Trần Thái Tông bàn về giới luật và tu hành.",
            "NIÊM TỤNG KỆ": "Gồm 43 bài niêm tụng công án Thiền.",
        }

        ctx_full, doms_full = infer.build_context(
            [("KHÓA HƯ LỤC", 0.92)], graph, summaries, use_chain=True, max_context_tokens=1000
        )
        ctx_no_chain, doms_no_chain = infer.build_context(
            [("KHÓA HƯ LỤC", 0.92)], graph, summaries, use_chain=False, max_context_tokens=1000
        )

        # Full TagRAG traverses ancestors & children; w/o Chain keeps only target domain
        self.assertEqual(doms_no_chain, ["KHÓA HƯ LỤC"])
        self.assertIn("THIỀN TÔNG", doms_full)
        self.assertIn("ROOT", doms_full)
        self.assertIn("NIÊM TỤNG KỆ", doms_full)
        self.assertIn("[L1 | Chuỗi cha]", ctx_full)
        self.assertNotIn("[L1 | Chuỗi cha]", ctx_no_chain)

    def test_run_single_variant_and_naiverag_context_budget(self) -> None:
        qs = [
            {"qid": "q_001", "group": "A", "scope": "VPO_03", "question": "Trần Thái Tông viết gì?"},
            {"qid": "q_061", "group": "B", "scope": "VPO_01", "question": "Tử Sản dặn Thái Thúc điều gì?"},
        ]
        per_q = [
            ([("KHÓA HƯ LỤC", 0.91)], "[L2 | Mục tiêu] KHÓA HƯ LỤC\nTrần Thái Tông viết Khóa hư lục.", ["KHÓA HƯ LỤC"]),
            ([("TRỊ QUỐC", 0.88)], "[L2 | Mục tiêu] TRỊ QUỐC\nTử Sản dặn Thái Thúc khoan hòa và nghiêm minh.", ["TRỊ QUỐC"]),
        ]
        rows, stats = infer.run_single_variant(
            "tagrag_full", qs, per_q, MockLLMClient(), max_tokens=256, is_mock=True
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(stats["num_questions"], 2)
        self.assertTrue(all(r["answer"].strip() for r in rows))

        # NaiveRAG chunk context assembly strictly respects token budget
        fake_chunks = [
            (
                {
                    "chunk_id": f"VPO_01_doc_001_chunk_{i:03d}",
                    "doc_id": "VPO_01_doc_001",
                    "book_id": "VPO_01",
                    "section": "Tử Sản dặn con phép trị dân",
                    "text": ("Tử Sản bàn về phép trị dân khoan và mãnh. " * 40),
                },
                0.9 - i * 0.05,
            )
            for i in range(1, 7)
        ]
        ctx, meta = naive.assemble_chunk_context(fake_chunks, max_context_tokens=900)
        self.assertGreaterEqual(len(meta), 1)
        self.assertLessEqual(infer.est_tokens(ctx), 1000)


if __name__ == "__main__":
    unittest.main()
