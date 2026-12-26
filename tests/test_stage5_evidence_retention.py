"""Stage 5.6 offline checks for transitions, denominators and archived runs."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage5_evidence_retention as er


class TestEvidenceRetention(unittest.TestCase):
    def test_transitions_and_denominators(self):
        states = [er.classify(c, a) for c, a in [(1, 1), (0, 1), (0, 1), (1, 0), (0, 0)]]
        self.assertEqual(states, ["both", "answer_only", "answer_only", "context_only", "neither"])
        summary = er.summarize(states)
        self.assertEqual((summary["context_hits"], summary["answer_hits"]), (2, 3))
        self.assertEqual(summary["retention"], .5)
        self.assertIsNone(er.summarize(["answer_only", "neither"])["retention"])
        with self.assertRaises(ValueError):
            er.summarize(["unknown"])

    def test_common_context_uses_question_and_fact(self):
        def row(c, a):
            return dict(context=c, answer=a)

        left = {("q1", 1): row(True, True), ("q1", 2): row(True, True),
                ("q2", 1): row(True, False)}
        right = {("q2", 1): row(True, True), ("q1", 1): row(False, False),
                 ("q1", 2): row(True, False)}
        result = er.paired(left, right)
        self.assertEqual(result["common_context"], 2)
        self.assertEqual(result["left_answer_only"], 1)
        self.assertEqual(result["right_answer_only"], 1)
        self.assertEqual(result["disagreements_by_question"], {"q1": 1, "q2": 1})
        with self.assertRaises(ValueError):
            er.paired(left, {})

    def test_hybrid_sections(self):
        text = "### Phần 1: tóm tắt\n\n---\n\n### Phần 2: đoạn trích"
        self.assertEqual(er.split_hybrid(text), ("### Phần 1: tóm tắt", "### Phần 2: đoạn trích"))
        with self.assertRaises(ValueError):
            er.split_hybrid("unstructured")

    def test_archived_retention(self):
        data = json.loads((er.OUT / "summary.json").read_text(encoding="utf-8"))
        details = er.kfr.load_jsonl(er.OUT / "facts.jsonl")
        self.assertEqual(len(details), 8 * 99 + 3 * (16 + 12))
        self.assertEqual(len({(r["scope"], r["method"], r["qid"], r["fact"])
                              for r in details}), len(details))
        for scope, report in data.items():
            for method, result in report["systems"].items():
                self.assertNotEqual(method, "zeroshot")
                rows = [r for r in details if r["scope"] == scope and r["method"] == method]
                self.assertEqual(len(rows), er.kfr.SCOPES[scope])
                self.assertEqual(result["strict"], er.summarize(
                    er.classify(r["context"], r["answer"]) for r in rows))
                if method == er.HYBRID:
                    parts = result["strict_by_part"].values()
                    self.assertEqual(sum(p["total"] for p in parts), result["strict"]["context_hits"])
                    self.assertEqual(sum(p["both"] for p in parts), result["strict"]["both"])
        cv = data["CV04"]["systems"][er.HYBRID]["strict"]
        self.assertEqual([cv[s] for s in er.STATES], [73, 3, 7, 16])


if __name__ == "__main__":
    unittest.main()
