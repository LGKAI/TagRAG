"""Offline unit tests for Stage 1 TagRAG Graph Builder and DAG Analyzer."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import stage1_analyze_graph as ag  # noqa: E402
import stage1_tagrag_builder as tb  # noqa: E402
from llm_client import MockLLMClient, load_config  # noqa: E402


class TestStage1TagRAGBuild(unittest.TestCase):
    def test_normalization_and_ocr_skeleton(self) -> None:
        self.assertEqual(tb.normalize_tag_name('  "Trần Thái Tông"  '), "TRẦN THÁI TÔNG")
        self.assertEqual(
            tb.vietnamese_ascii_skeleton("TRẦN THẢI TÔNG"),
            tb.vietnamese_ascii_skeleton("TRẦN THÁI TÔNG"),
        )
        self.assertTrue(tb.is_eligible_for_ocr_merge("TRẦN THÁI TÔNG"))
        self.assertFalse(tb.is_eligible_for_ocr_merge("TỪ"))

    def test_dag_cycle_prevention_and_topological_layers(self) -> None:
        root = "VĂN HỌC HÁN–VIỆT"
        nodes = [root, "THIỀN TÔNG", "THƠ LÝ TRẦN", "KHÓA HƯ LỤC"]
        children = {
            root: ["THIỀN TÔNG", "THƠ LÝ TRẦN"],
            "THIỀN TÔNG": ["KHÓA HƯ LỤC"],
            "THƠ LÝ TRẦN": ["KHÓA HƯ LỤC"],
            "KHÓA HƯ LỤC": [],
        }
        self.assertTrue(tb.verify_dag_acyclic(nodes, children))
        self.assertTrue(tb.is_reachable(children, root, "KHÓA HƯ LỤC"))
        self.assertFalse(tb.is_reachable(children, "KHÓA HƯ LỤC", root))

        layers = tb.topological_layers(nodes, children, root)
        self.assertEqual(layers[0], [root])
        self.assertIn("KHÓA HƯ LỤC", layers[-1])

        is_valid, max_depth = ag.kahn_dag_check(nodes, children, root)
        self.assertTrue(is_valid)
        self.assertEqual(max_depth, 2)

        # Introducing a back-edge must be caught by both checks
        cyclic = {**children, "KHÓA HƯ LỤC": [root]}
        self.assertFalse(tb.verify_dag_acyclic(nodes, cyclic))
        self.assertFalse(ag.kahn_dag_check(nodes, cyclic, root)[0])

    def test_builder_process_round_mock_end_to_end(self) -> None:
        cfg = load_config(ROOT / "config.json")
        sample_chunks = [
            json.loads(l)
            for l in (ROOT / "data/processed/corpus_chunks.jsonl").read_text(encoding="utf-8").splitlines()[:2]
            if l.strip()
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            builder = tb.TagRAGGraphBuilder(cfg, MockLLMClient(), checkpoint_dir=tmp / "ckpt")
            metrics = builder.process_round(
                "unit_round_1",
                sample_chunks,
                out_dir=tmp / "tagrag_v1",
                skip_embed=True,
            )
            self.assertEqual(metrics["num_chunks_in_round"], 2)
            self.assertTrue(metrics["graph_counts"]["is_valid_dag"])
            self.assertGreater(metrics["graph_counts"]["Vo"], 0)
            self.assertGreater(metrics["graph_counts"]["Vd"], 0)
            self.assertTrue((tmp / "tagrag_v1" / "graph.json").is_file())
            self.assertTrue((tmp / "tagrag_v1" / "domain_summaries.json").is_file())


if __name__ == "__main__":
    unittest.main()
