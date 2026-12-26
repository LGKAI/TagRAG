"""Independent checks of CV04 question-level resampling and paired swaps."""
import itertools
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage5_significance as sig


def brute_force(rows):
    # Exchange entire question totals, including denominators, with exact fractions.
    fixed = [r for r in rows if r[:2] == r[2:]]
    varying = [r for r in rows if r[:2] != r[2:]]
    stats = []
    for mask in itertools.product((False, True), repeat=len(varying)):
        sample = fixed + [r[2:] + r[:2] if swap else r for swap, r in zip(mask, varying)]
        a, n, b, m = map(sum, zip(*sample))
        if n and m:
            stats.append(abs(Fraction(a, n) - Fraction(b, m)))
    return sum(s >= stats[0] for s in stats) / len(stats)


class TestStage57(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.per_question = sig.analyze()

    def test_all_eight_against_brute_force(self):
        self.assertEqual(self.report["holm_family_size"], 8)
        for baseline, metrics in self.report["comparisons"].items():
            for metric, result in metrics.items():
                rows = [q[metric] for q in self.per_question[baseline].values()]
                with self.subTest(baseline=baseline, metric=metric):
                    self.assertEqual(len(rows), 24)
                    self.assertEqual(result["p"], brute_force(rows))
                    self.assertGreaterEqual(result["p_holm"], result["p"])

    def test_holm_monotone_and_capped(self):
        self.assertEqual(sig.holm([.5, .01, .012, .7]), [1., .04, .04, 1.])

    def test_sparse_resamples_exclude_empty_denominators(self):
        rows = np.array([[0, 0, 0, 0], [1, 1, 0, 1]])
        ci, skipped = sig.bootstrap(rows, np.array([[0, 0], [0, 1], [1, 1]]))
        self.assertEqual((ci, skipped), ([100., 100.], 1))
        self.assertIsNone(sig.difference([1, 1, 0, 0]))
        self.assertEqual(sig.exact_swap(np.array([[2, 4, 2, 4]]))["p"], 1.)

    def test_reproduces_report_and_shared_denominator(self):
        controls = self.report["lexical_answer_control"]
        np.testing.assert_allclose(controls["tagrag_full"]["ci95_pp"], [6.1, 26.0], atol=.05)
        np.testing.assert_allclose(controls["naiverag"]["ci95_pp"], [-8.1, 14.3], atol=.05)
        matched = self.report["comparisons"]["naiverag"]["shared_retention"]
        self.assertEqual(matched["hybrid"], [15, 21])
        self.assertEqual(matched["baseline"], [8, 21])
        self.assertEqual(matched["active_questions"], 3)
        self.assertEqual(matched["p"], .25)

    def test_no_single_fact_swaps_within_question(self):
        rows = np.array([[4, 5, 0, 5], [3, 4, 1, 4], [1, 4, 0, 4]])
        self.assertEqual(sig.exact_swap(rows)["valid_swaps"], 8)
        self.assertEqual(sig.exact_swap(rows)["p"], .25)


if __name__ == "__main__":
    unittest.main()
