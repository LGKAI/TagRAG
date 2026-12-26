"""CPU regression tests for exact entities and dates in saved KFR references."""
import sys
import unittest
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage5_kfr_strict as kfr


class TestStrictKFR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions, cls.rules = kfr.load_rules()

    def test_synthetic_controls(self):
        results = kfr.controls(self.rules)
        for group, n in (("unchanged", 127), ("altered_name", 324), ("altered_year", 58)):
            with self.subTest(group=group):
                self.assertEqual(results[group]["total"], n)
                self.assertEqual(results[group]["strict"], n if group == "unchanged" else 0)

    def test_name_boundary_and_tone(self):
        rule = self.rules["qx_008"][0]
        ref = rule["reference"]
        for replacement in ("Nguyễn Du", "Dữ Nguyễn", "Nguyễn. Dữ", "Nguyễn Dữx"):
            score = kfr.score_strict(rule, ref.replace("Nguyễn Dữ", replacement))
            self.assertTrue(score["legacy"])
            self.assertIn("Nguyễn Dữ", score["missing_names"])
            self.assertFalse(score["strict"])
        alt = ref.replace("Nguyễn Dữ", "NGUYỄN-DỮ").replace("kỳ", "kì")
        self.assertTrue(kfr.score_strict(rule, unicodedata.normalize("NFD", alt))["strict"])

    def test_metadata_and_unrelated_year(self):
        rule = self.rules["q_082"][2]
        ref = rule["reference"]
        for noise in ("trang 1308", "VPO_03_chunk_1308", "https://example.org/1308",
                      "13080", "không phải năm 1308", "1308 bài", "1309. Pháp Loa năm 1308"):
            with self.subTest(noise=noise):
                self.assertFalse(kfr.score_strict(rule, ref.replace("1308", noise))["strict"])

    def test_swapped_subjects_and_range(self):
        rule = self.rules["q_082"][0]
        ref = rule["reference"]
        swapped = ref.replace("987", "1789–1790", 1).replace("(1789–1790)", "(987)")
        for answer in (swapped, swapped.replace(";", ","), ref.replace("1789–1790", "1790–1789")):
            result = kfr.score_strict(rule, answer)
            self.assertTrue(result["legacy"])
            self.assertFalse(result["strict"])

    def test_non_dates(self):
        rule = self.rules["q_067"][2]
        score = kfr.score_strict(rule, rule["reference"].replace("660", "661"))
        self.assertEqual(score["missing_years"], [])
        self.assertEqual(score["unlinked_years"], [])

    def test_precise_date_if_supplied(self):
        ref = "Hội nghị Hà Nội khai mạc ngày 2 tháng 9 năm 2020"
        rule = {"reference": ref, "names": ["Hà Nội"], "years": {"Hà Nội": ["2020"]}}
        for date, expected in (("02/09/2020", True), ("2-9-2020", True),
                               ("3/9/2020", False), ("02/08/2020", False),
                               ("tháng 9 năm 2020", False), ("năm 2020", False)):
            with self.subTest(date=date):
                self.assertEqual(kfr.score_strict(rule, ref.split("ngày")[0] + date)["strict"],
                                 expected)


if __name__ == "__main__":
    unittest.main()
