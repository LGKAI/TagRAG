"""Offline unit tests for Proposal #1 (TagRAG-Hybrid) and Proposal #2 (OCR-Merge Audit)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import stage5_audit_ocr_merges as ocr_audit  # noqa: E402
import stage4_evaluate as ev  # noqa: E402
import stage5_extra_experiments as extra_exp  # noqa: E402
import stage5_tagrag_hybrid as hybrid  # noqa: E402
from llm_client import MockLLMClient, load_config  # noqa: E402
import stage1_tagrag_builder as s1  # noqa: E402


class FakeHybridClient:
    def __init__(self) -> None:
        self.model = "Qwen/Qwen3-4B"
        self.calls = 0

    def complete(self, prompt: str, max_tokens: int | None = None) -> str:
        self.calls += 1
        return "Câu trả lời tổng hợp dựa trên nhãn miền và đoạn trích nguồn (1308, Mạc Đĩnh Chi)."

    def get_stats(self) -> dict[str, Any]:
        return {"total_calls": self.calls, "failed_calls": 0}


class TestImprovementsOffline(unittest.TestCase):
    def test_context_gated_ocr_decisions(self) -> None:
        # 1. Distinct authors in clean VPO_02 -> BLOCK
        dec_block = ocr_audit.context_gated_decision(
            "NGUYỄN DỮ",
            "NGUYỄN DU",
            {"total_hits": 5, "clean_vpo02_hits": 5, "doc_ids": {"VPO_02_doc_014"}, "books": {"VPO_02"}},
            {"total_hits": 11, "clean_vpo02_hits": 10, "doc_ids": {"VPO_02_doc_022"}, "books": {"VPO_02"}},
        )
        self.assertEqual(dec_block["action"], "BLOCK_MERGE")

        # 2. Inverted direction (clean -> OCR typo) -> ALLOW + flip canonical to clean
        dec_flip = ocr_audit.context_gated_decision(
            "TRẦN TUNG",
            "TRÀN TUNG",
            {"total_hits": 47, "clean_vpo02_hits": 0, "doc_ids": {"VPO_03_doc_010"}, "books": {"VPO_03"}},
            {"total_hits": 9, "clean_vpo02_hits": 0, "doc_ids": {"VPO_03_doc_010"}, "books": {"VPO_03"}},
        )
        self.assertEqual(dec_flip["action"], "ALLOW_MERGE")
        self.assertTrue(dec_flip["direction_corrected"])
        self.assertEqual(dec_flip["canonical"], "TRẦN TUNG")

        # 3. Valid OCR fix in right direction -> ALLOW + keep dst
        dec_ok = ocr_audit.context_gated_decision(
            "TRẦN THẢI TÔNG",
            "TRẦN THÁI TÔNG",
            {"total_hits": 5, "clean_vpo02_hits": 0, "doc_ids": {"VPO_03_doc_001"}, "books": {"VPO_03"}},
            {"total_hits": 19, "clean_vpo02_hits": 0, "doc_ids": {"VPO_03_doc_001", "VPO_03_doc_002"}, "books": {"VPO_03"}},
        )
        self.assertEqual(dec_ok["action"], "ALLOW_MERGE")
        self.assertFalse(dec_ok["direction_corrected"])
        self.assertEqual(dec_ok["canonical"], "TRẦN THÁI TÔNG")

    def test_hybrid_context_budget_and_resume(self) -> None:
        tag_ctx = (
            "[L2 | Mục tiêu] NGOẠI GIAO TRIỀU TRẦN\n" + ("Tóm tắt tổng hợp ngoại giao. " * 60)
            + "\n\n[L1 | Chuỗi cha] VĂN HỌC TRUNG ĐẠI\n" + ("Bối cảnh chung. " * 60)
        )
        naive_ctx = (
            "[Đoạn 1 | VPO_03 | VPO_03_doc_044 | Mạc Đĩnh Chi]\nNăm 1308 Mạc Đĩnh Chi đi sứ nhà Nguyên.\n\n"
            "[Đoạn 2 | VPO_03 | VPO_03_doc_042 | Tát Chỉ Ngõa]\nNăm 1331 Tát Chỉ Ngõa báo tin Văn Tông lên ngôi."
        )
        res = hybrid.build_hybrid_context(tag_ctx, naive_ctx, max_context_tokens=3200, summary_budget=1200, chunk_budget=2000)
        self.assertLessEqual(res["context_est_tokens"], 3300)
        self.assertEqual(res["num_target_domains"], 1)
        self.assertEqual(res["num_source_chunks"], 2)
        self.assertIn("1308", res["context_text"])
        self.assertIn("NGOẠI GIAO TRIỀU TRẦN", res["context_text"])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            inf_dir = tmp / "inference"
            inf_dir.mkdir()
            qs = [{"qid": "q_082", "group": "B", "scope": "CROSS", "question": "Ai đi sứ?"}]
            t_rows = {"q_082": {"qid": "q_082", "retrieved_context": tag_ctx}}
            n_rows = {"q_082": {"qid": "q_082", "retrieved_context": naive_ctx}}
            client = FakeHybridClient()

            out_jsonl = inf_dir / "tagrag_hybrid.jsonl"
            stats_json = inf_dir / "tagrag_hybrid_stats.json"
            hybrid.run_hybrid_inference(
                qs, t_rows, n_rows, client, out_jsonl=out_jsonl, stats_json=stats_json, concurrency=1
            )
            self.assertEqual(client.calls, 1)

            # Re-run should resume cleanly with 0 extra LLM calls
            hybrid.run_hybrid_inference(
                qs, t_rows, n_rows, client, out_jsonl=out_jsonl, stats_json=stats_json, concurrency=1
            )
            self.assertEqual(client.calls, 1)

            # evaluate.discover_method_outputs should recognize tagrag_hybrid
            discovered = ev.discover_method_outputs(tmp)
            self.assertIn("tagrag_hybrid", discovered)
            self.assertIn("q_082", discovered["tagrag_hybrid"])

    def test_extra_experiments_v3_to_v4_restore_and_end_to_end_mock(self) -> None:
        cfg = load_config(_ROOT / "config.json")
        base_chunks = extra_exp.load_jsonl(_ROOT / "data/processed/corpus_chunks.jsonl")[:2]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # 1. Build a mini v3 snapshot first
            v3_dir = tmp / "tagrag_v3"
            b_v3 = s1.TagRAGGraphBuilder(cfg, MockLLMClient(), checkpoint_dir=tmp / "ckpt_v3")
            b_v3.process_round("v3_mini", base_chunks, v3_dir, skip_embed=True)

            # 2. Run Stage 5 extra pipeline end-to-end in mock mode (both VPO_04 incremental & EXT_01 cross-domain)
            out_dir = tmp / "outputs_extra"
            art_dir = tmp / "artifacts_extra"
            extra_exp.main([
                "--stage", "all_offline",
                "--v3-snapshot", str(v3_dir),
                "--artifacts-dir", str(art_dir),
                "--outputs-dir", str(out_dir),
                "--limit-chunks", "2",
                "--mock",
                "--skip-embed",
            ])

            bm = json.loads((out_dir / "extra_build_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(bm["VPO_04"]["mode"], "incremental_v3_to_v4")
            self.assertIn("reuse_rate_pct", bm["VPO_04"])
            self.assertGreaterEqual(bm["VPO_04"]["reuse_rate_pct"], 0.0)
            self.assertEqual(bm["EXT_01"]["mode"], "cross_domain_standalone")
            self.assertEqual(bm["EXT_01"]["root_domain"], extra_exp.EXT01_ROOT_NAME)
            self.assertTrue((out_dir / "extra_eval_report.md").is_file())
            self.assertTrue((out_dir / "vpo04_tagrag_hybrid.jsonl").is_file())
            self.assertTrue((out_dir / "ext01_tagrag_full.jsonl").is_file())

            # 3. Also test Layer 2 Judge aggregation with a deterministic fake judge
            class _FakeJudge:
                model = "fake-judge"

                def complete(self, prompt: str, **kwargs: Any) -> str:
                    return json.dumps({
                        "Comprehensiveness": {"Winner": "Answer 1", "Explanation": "ok"},
                        "Diversity": {"Winner": "Answer 1", "Explanation": "ok"},
                        "Empowerment": {"Winner": "Answer 1", "Explanation": "ok"},
                        "Overall Winner": {"Winner": "Answer 1", "Explanation": "ok"},
                    })

            qs = extra_exp.load_jsonl(_ROOT / "data/extra/extra_questions.jsonl")
            all_methods = {
                m: {
                    r["qid"]: r
                    for pref in ("vpo04", "ext01")
                    for r in extra_exp.load_jsonl(out_dir / f"{pref}_{m}.jsonl")
                }
                for m in ("zeroshot", "naiverag", "tagrag_full", "tagrag_hybrid")
            }
            summary = extra_exp.evaluate_extra_outputs(
                qs, all_methods, out_dir, skip_gpu_metrics=True, judge_client=_FakeJudge(), judge_tag="qwen14b"
            )
            self.assertEqual(len(summary["judge_pairwise"]), 4)
            # Always-Answer-1 judge yields exact 50.0% after A/B swap
            self.assertEqual(summary["judge_pairwise"]["tagrag_full_vs_naiverag"]["results"]["ALL"]["a_win_pct"], 50.0)
            self.assertEqual(summary["judge_pairwise"]["tagrag_full_vs_naiverag"]["results"]["VPO_04"]["n"], 8)
            self.assertEqual(summary["judge_pairwise"]["tagrag_full_vs_naiverag"]["results"]["EXT_01"]["n"], 8)

            # 4. Verify decode_vdb_domains 3-tuple unpacking works cleanly with real NanoVectorDB format
            import array, base64
            import stage2_tagrag_infer as s2t
            vdb_file = tmp / "mini_vdb.json"
            arr = array.array("f", [1.0, 0.0, 0.0, 1.0])
            vdb_file.write_text(
                json.dumps({
                    "embedding_dim": 2,
                    "data": [{"__id__": "D1", "domain_name": "D1"}, {"__id__": "D2", "domain_name": "D2"}],
                    "matrix": base64.b64encode(arr.tobytes()).decode("ascii"),
                }),
                encoding="utf-8",
            )
            d_names, raw_vecs, dim = s2t.decode_vdb_domains(vdb_file)
            self.assertEqual((d_names, dim, len(raw_vecs)), (["D1", "D2"], 2, 2))


if __name__ == "__main__":
    unittest.main()
