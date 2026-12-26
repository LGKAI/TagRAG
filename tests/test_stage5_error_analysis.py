"""Offline tests for the Stage 5.8 diagnostic audit."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage5_error_analysis as audit


class TestErrorAnalysis(unittest.TestCase):
    def test_detect_explicit_conflicts_only(self):
        rule = {"reference": "Phan Huy Ích (1751–1822)", "years": {"Phan Huy Ích": ["1751", "1822"]}}
        for text in ("Phan Huy Ích", "Phan Huy Ích (1751 - 1822)", "Phan Huy Chú (1782–1840)",
                     "Phan Huy Ích. Người khác (1733–1806)"):
            self.assertFalse(audit.conflicts(rule, audit.kfr.clean(text)))
        self.assertEqual(audit.conflicts(rule, "phan huy ích (1733–1806)")[0]["observed"],
                         ["1733", "1806"])

    def test_missing_components_can_have_different_origins(self):
        rule = {"reference": "Trần Thủ Độ ép Trần Cảnh năm 1237",
                "names": ["Trần Thủ Độ", "Trần Cảnh"], "years": {"Trần Thủ Độ": ["1237"]}}
        ctx = "trần thủ độ năm 1237"
        ans = "không rõ"
        result = audit.diagnose(rule, audit.kfr.score_strict(rule, ctx),
                                audit.kfr.score_strict(rule, ans), ans, ctx, [])
        self.assertEqual(result["gaps"]["name_missing_both"], ["Trần Cảnh"])
        self.assertEqual(result["gaps"]["name_in_context_only"], ["Trần Thủ Độ"])
        self.assertEqual(result["gaps"]["year_in_context_only"], ["1237"])
        self.assertNotIn("date_pair_conflict", result["flags"])

    def test_diacritic_trace_needs_source_support(self):
        v = audit.spelling_traces(["Liễu chi"], "liễu chỉ", "liễu chỉ",
                                  [("a", "liễu chi"), ("b", "điệu liễu chỉ")])
        self.assertEqual(v[0]["source_docs"], ["b"])
        self.assertTrue(v[0]["in_context"])
        self.assertEqual(audit.spelling_traces(["Trần Liễu"], "trần", "", []), [])

    def test_check6_is_separate_from_ai(self):
        questions, _ = audit.kfr.load_rules()
        ai, human = audit.reviews(questions)
        self.assertEqual((len(ai), len(human)), (297, 75))
        self.assertEqual(sum(ai[k] == g for k, g in human.items()), 65)
        self.assertIsNone(audit.verdict(False, None))
        self.assertEqual(audit.verdict(True, "wrong"), "fp")
        self.assertEqual(audit.verdict(False, "full"), "fn")

    def test_saved_audit(self):
        records = [json.loads(line) for line in (audit.OUT / "facts.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertEqual(len({(r["scope"], r["method"], r["qid"], r["fact"])
                              for r in records}), 876)
        focus = [r for r in records if r["ai"] is not None]
        self.assertTrue(all(r["scope"] == "CV04" for r in focus))
        self.assertEqual(audit.summarize(focus), audit.read(audit.OUT / "summary.json")["cv04_focus"])
        self.assertEqual(Counter(r["human_check"] for r in focus if r["human"] is not None),
                         {"tp": 2, "fp": 9, "tn": 62, "fn": 2})
        self.assertEqual(sum("date_pair_conflict" in r["flags"] for r in focus), 3)
        self.assertTrue(all(r["ai"] == "missing" for r in focus
                            if r["method"] == "tagrag_hybrid" and r["transition"] == "context_only"))


if __name__ == "__main__":
    unittest.main()
