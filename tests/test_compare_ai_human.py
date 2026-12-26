import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compare_ai_human as check


class TestCheck6(unittest.TestCase):
    def test_sampling_and_matching(self):
        with TemporaryDirectory() as temp:
            key = check.prepare(Path(temp))
            page = (Path(temp) / "Check6.html").read_text(encoding="utf-8")
        self.assertNotIn("judgments", page)
        self.assertNotIn("ai_preference", page)
        form = key["forms"]["Check6"]
        self.assertEqual(len(set(form["mapping"].values())), 6)
        self.assertEqual(sum(key["counts"].values()), 25)
        self.assertFalse(set(key["counts"]) & {"q_061", "q_082"})
        questions = check.load_data()[0]
        archive = json.loads(check.AI.read_text(encoding="utf-8"))
        # Only synthetic labels in memory, never exported as a human ballot.
        votes = {}
        for r in archive["reviews"]:
            q = r["qid"]
            if q not in form["mapping"]:
                continue
            order = form["mapping"][q]
            r["ai_preference"] = check.METHODS[len(votes) % 3]
            for c in r["criteria"]:
                c["judgments"] = dict(zip(check.METHODS, check.VI.values()))
            grades = [list(check.VI)[check.METHODS.index(m)] for m in order]
            votes[q] = {"grades": [grades[:] for _ in r["criteria"]],
                        "best": "ABC"[order.index(r["ai_preference"])]}
        ballot = dict(name="Check6", id=key["id"], complete=True, token=form["token"], votes=votes)
        result = check.compare(key, ballot, archive, questions)
        self.assertEqual(result["facts"]["matches"], 75)
        self.assertEqual(result["preferences"]["matches"], 6)
        self.assertEqual(result["facts"]["cohen_kappa"], 1)
        first = next(iter(votes.values()))
        first["best"] = "tie"
        row = first["grades"][0]
        row[0] = row[1]
        result = check.compare(key, ballot, archive, questions)
        self.assertEqual(result["preferences"]["matches"], 5)
        self.assertEqual(len(result["fact_disagreements"]), 1)
        ballot["complete"] = False
        with self.assertRaises(ValueError):
            check.compare(key, ballot, archive, questions)

    def test_kappa(self):
        self.assertIsNone(check.stats([("tie", "tie")], ["tie"])["cohen_kappa"])
        pairs = [(0, 0), (0, 1), (1, 1), (1, 1)]
        self.assertEqual(check.stats(pairs, [0, 1])["cohen_kappa"], .5)
