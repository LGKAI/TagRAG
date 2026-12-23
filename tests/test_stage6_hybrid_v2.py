#!/usr/bin/env python3
"""Offline unit tests for Stage 6 extensions:
  - Verified extra datasets (VPO_04 & EXT_01) and 16 extra eval questions
  - TagRAG-Hybrid v2: Query-Adaptive Router, Vietnamese BM25+RRF, strict 3200-token cap,
    and checkpoint-resumable mock inference.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import stage0_build_extra_eval as bee  # noqa: E402
import stage0_fetch_extra_data as fved  # noqa: E402
import stage6_tagrag_hybrid_v2 as hv2  # noqa: E402
from llm_client import MockLLMClient  # noqa: E402


class TestStage6Offline(unittest.TestCase):
    def test_extra_datasets_verify_pass(self) -> None:
        extra_dir = ROOT / "data" / "extra"
        for name, d_fn, c_fn in (
            ("VPO_04", "vpo04_docs.jsonl", "vpo04_chunks.jsonl"),
            ("EXT_01", "ext01_docs.jsonl", "ext01_chunks.jsonl"),
        ):
            docs = [json.loads(l) for l in (extra_dir / d_fn).read_text(encoding="utf-8").splitlines() if l.strip()]
            chunks = [json.loads(l) for l in (extra_dir / c_fn).read_text(encoding="utf-8").splitlines() if l.strip()]
            res = fved.verify_dataset(name, docs, chunks)
            self.assertEqual(res["status"], "PASS", res["errors"])
            self.assertEqual(res["residual_markup_chunks"], 0)
            self.assertEqual(res["duplicate_chunks"], 0)

    def test_extra_eval_questions_verify_pass(self) -> None:
        extra_dir = ROOT / "data" / "extra"
        qs = [json.loads(l) for l in (extra_dir / "questions_extra.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = bee.verify_extra_questions(extra_dir, qs)
        self.assertEqual(rep["status"], "PASS", rep["errors"])
        self.assertEqual(rep["num_questions"], 16)
        self.assertEqual(rep["grounded_key_facts"], rep["total_key_facts"])

    def test_query_adaptive_router(self) -> None:
        m_fact, _ = hv2.classify_query_mode(
            "Trong Chuyện chức phán sự ở đền Tản Viên, nhân vật Ngô Tử Văn đã thực hiện hành động nào và năm nào?"
        )
        self.assertEqual(m_fact, "factual_heavy")

        m_glob, _ = hv2.classify_query_mode(
            "So sánh diễn biến tư tưởng, vai trò và đặc trưng thi pháp trong văn học trung đại như thế nào?"
        )
        self.assertEqual(m_glob, "global_heavy")

    def _load_or_make_fixture_rows(self, qs: list[dict]) -> tuple[dict, dict, bool]:
        t_path = ROOT / "outputs/inference/tagrag_full.jsonl"
        n_path = ROOT / "outputs/inference/naiverag.jsonl"
        if t_path.is_file() and n_path.is_file():
            return hv2.load_by_qid(t_path), hv2.load_by_qid(n_path), True
        # Clean pre-run repo fixture: synthetic summary + empty naive context so BM25+RRF pulls real chunks
        t_rows = {
            q["qid"]: {
                "qid": q["qid"],
                "retrieved_context": "[L2 | Mục tiêu] VĂN HỌC HÁN–VIỆT TRUNG ĐẠI\nTổng hợp hệ thống tư tưởng Nho–Phật–Thiền qua các tác phẩm trung đại.",
            }
            for q in qs
        }
        n_rows = {q["qid"]: {"qid": q["qid"], "retrieved_context": ""} for q in qs}
        return t_rows, n_rows, False

    def test_hybrid_v2_budget_and_rrf_beats_v1(self) -> None:
        qs = hv2.load_questions(ROOT / "data/eval/questions.jsonl")
        chunks = [json.loads(l) for l in (ROOT / "data/processed/corpus_chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        t_rows, n_rows, has_live = self._load_or_make_fixture_rows(qs)

        bench = hv2.benchmark_modes_cpu(qs, t_rows, n_rows, chunks, max_context_tokens=3200)
        auto_res = bench["modes"]["hybrid_v2_auto"]
        self.assertLessEqual(auto_res["max_context_tokens_seen"], 3200)
        if has_live:
            self.assertGreater(auto_res["group_b_context_hits"], 68)
        else:
            # Even with BM25-only (no live Dense/TagRAG outputs yet), RRF over v2 corpus hits >50/99 key facts
            self.assertGreater(auto_res["group_b_context_hits"], 50)

    def test_hybrid_v2_mock_inference_and_resume(self) -> None:
        qs = hv2.load_questions(ROOT / "data/eval/questions.jsonl")[:2]
        chunks = [json.loads(l) for l in (ROOT / "data/processed/corpus_chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        t_rows, n_rows, _ = self._load_or_make_fixture_rows(qs)

        with tempfile.TemporaryDirectory() as td:
            out_jsonl = Path(td) / "hv2.jsonl"
            stats_json = Path(td) / "hv2_stats.json"
            client = MockLLMClient()
            # Run 1 question
            s1 = hv2.run_hybrid_v2_inference(
                qs, t_rows, n_rows, chunks, client,
                out_jsonl=out_jsonl, stats_json=stats_json,
                mode="auto", limit_questions=1, concurrency=1,
            )
            self.assertEqual(s1["num_questions"], 1)
            # Resume to 2 questions
            s2 = hv2.run_hybrid_v2_inference(
                qs, t_rows, n_rows, chunks, client,
                out_jsonl=out_jsonl, stats_json=stats_json,
                mode="auto", limit_questions=2, concurrency=1,
            )
            self.assertEqual(s2["num_questions"], 2)
            rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), 2)
            for r in rows:
                self.assertLessEqual(r["context_est_tokens"], 3200)
                self.assertIn(r["mode_routed"], ("global_heavy", "balanced", "factual_heavy"))


if __name__ == "__main__":
    unittest.main()
