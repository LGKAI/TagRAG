"""Offline unit tests for Stage 3 LightRAG Baseline (GraphML stats, resume cleanup, mock run)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import stage3_baseline_lightrag as lrag  # noqa: E402


class TestStage3LightRAG(unittest.TestCase):
    def test_parse_graphml_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gml = Path(td) / "graph.graphml"
            gml.write_text(
                '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">'
                '<graph edgedefault="undirected">'
                '<node id="E1"/><node id="E2"/><node id="E3"/>'
                '<edge source="E1" target="E2"/><edge source="E2" target="E3"/>'
                "</graph></graphml>",
                encoding="utf-8",
            )
            counts = lrag.parse_graphml_counts(gml)
            self.assertEqual(counts, {"num_entities": 3, "num_relations": 2})

    def test_prepare_resume_workdir_cleans_locks_and_incomplete_docs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            (wd / "stale.lock").write_text("locked", encoding="utf-8")
            (wd / "kv_store_doc_status.json").write_text(
                json.dumps(
                    {
                        "doc_ok": {"status": "processed", "content_hash": "hash_ok", "chunks_list": ["c1"]},
                        "doc_fail": {"status": "failed", "content_hash": "hash_fail", "chunks_list": ["c2"]},
                    }
                ),
                encoding="utf-8",
            )
            (wd / "kv_store_full_docs.json").write_text(
                json.dumps({"doc_ok": {"content": "ok"}, "doc_fail": {"content": "fail"}}),
                encoding="utf-8",
            )
            (wd / "kv_store_text_chunks.json").write_text(
                json.dumps({"c1": {"content": "chunk1"}, "c2": {"content": "chunk2"}}),
                encoding="utf-8",
            )

            processed = lrag.prepare_resume_workdir(wd)
            self.assertEqual(processed, {"hash_ok"})
            self.assertFalse((wd / "stale.lock").exists())

            ds_after = json.loads((wd / "kv_store_doc_status.json").read_text(encoding="utf-8"))
            self.assertEqual(list(ds_after.keys()), ["doc_ok"])
            tc_after = json.loads((wd / "kv_store_text_chunks.json").read_text(encoding="utf-8"))
            self.assertEqual(list(tc_after.keys()), ["c1"])

    def test_run_mock_lightrag_end_to_end(self) -> None:
        chunks = [
            json.loads(l)
            for l in (ROOT / "data/processed/corpus_chunks.jsonl").read_text(encoding="utf-8").splitlines()[:4]
            if l.strip()
        ]
        questions = [
            json.loads(l)
            for l in (ROOT / "data/eval/eval_questions.jsonl").read_text(encoding="utf-8").splitlines()[:2]
            if l.strip()
        ]
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td) / "work"
            out = Path(td) / "out"
            wd.mkdir()
            out.mkdir()
            args = argparse.Namespace(query_mode="hybrid", max_tokens=256)
            lrag.run_mock_lightrag(args, chunks, questions, wd, out)

            rows = [json.loads(l) for l in (out / "lightrag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            stats = json.loads((out / "lightrag_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 2)
            self.assertEqual(stats["method"], "lightrag")
            self.assertEqual(stats["num_questions"], 2)
            self.assertEqual(stats["graph_stats"], {"num_entities": 2, "num_relations": 1})


if __name__ == "__main__":
    unittest.main()
