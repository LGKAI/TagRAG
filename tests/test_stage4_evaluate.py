"""Offline unit tests for Stage 4 evaluation pipeline (src/stage4_evaluate.py)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# Ensure src is importable
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import stage4_evaluate as ev  # noqa: E402


class FakeJudgeClient:
    """Deterministic fake OpenAI-compatible client for offline judge tests."""

    def __init__(self, model: str, prefer_longer_or_first: str = "tagrag") -> None:
        self.model = model
        self.prefer_mode = prefer_longer_or_first
        self.calls = 0

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls += 1
        ans1_block = prompt.split("---Answer 1---", 1)[1].split("---Answer 2---", 1)[0]
        if self.prefer_mode == "tagrag":
            winner = "Answer 1" if "TAGRAG_MARKER" in ans1_block else "Answer 2"
        elif self.prefer_mode == "always_first":
            winner = "Answer 1"  # simulates position bias!
        else:
            winner = "Answer 2" if "TAGRAG_MARKER" in ans1_block else "Answer 1"

        return json.dumps(
            {
                "Comprehensiveness": {"Winner": winner, "Explanation": "More complete."},
                "Diversity": {"Winner": winner, "Explanation": "Broader coverage."},
                "Empowerment": {"Winner": winner, "Explanation": "Clearer synthesis."},
                "Overall Winner": {"Winner": winner, "Explanation": "Better overall."},
            }
        )

    def get_stats(self) -> dict[str, Any]:
        return {"total_calls": self.calls}


class TestEvaluateStage4Offline(unittest.TestCase):
    def test_rouge_l_and_key_fact_lexical(self) -> None:
        ref = "Ngô Chân Lưu sáng tác bài từ điệu Nguyễn lang quy năm 987 để tiễn sứ Tống Lý Giác."
        pred_good = "**Ngô Chân Lưu** (Khuông Việt) viết bài từ *Nguyễn lang quy* năm 987 tiễn sứ giả nhà Tống Lý Giác."
        pred_bad = "Thơ đường luật đời Đường phát triển mạnh ở Trung Quốc thế kỷ VIII."

        rl_good = ev.compute_rouge_l(pred_good, ref)
        rl_bad = ev.compute_rouge_l(pred_bad, ref)
        self.assertGreater(rl_good["f1"], rl_bad["f1"])
        self.assertGreater(rl_good["recall"], 0.6)

        kf_good = ev.score_key_fact_lexical(ref, pred_good)
        kf_bad = ev.score_key_fact_lexical(ref, pred_bad)
        self.assertTrue(kf_good["matched"])
        self.assertFalse(kf_bad["matched"])

    def test_parse_judge_json_robustness(self) -> None:
        messy = (
            "<think>internal reasoning</think>\n"
            "```json\n"
            '{“Comprehensiveness”: {“Winner”: “Answer 1”, “Explanation”: “Good”}, '
            '“Diversity”: {“Winner”: “Answer 2”, “Explanation”: “Diverse”}, '
            '“Empowerment”: {“Winner”: “Answer 1”, “Explanation”: “Clear”}, '
            '“Overall”: {“Winner”: “Answer 1”, “Explanation”: “Wins overall”},}\n'
            "```"
        )
        parsed = ev.parse_judge_json(messy)
        self.assertEqual(parsed["Comprehensiveness"]["Winner"], "Answer 1")
        self.assertEqual(parsed["Diversity"]["Winner"], "Answer 2")
        self.assertEqual(parsed["Overall Winner"]["Winner"], "Answer 1")

    def test_invalid_judge_is_not_cached_as_tie(self) -> None:
        from unittest.mock import Mock

        client = Mock(model="incomplete")
        client.complete.return_value = '{"Overall Winner":{"Winner":"Answer 1"}}'
        with self.assertRaises(ValueError):
            ev.judge_direction(client, "test", 512)
        self.assertEqual(client.complete.call_count, 2)

    def test_full_dataset_and_resume(self) -> None:
        questions = ev.load_questions(_ROOT / "data/eval/questions.jsonl")
        methods = ev.discover_method_outputs(_ROOT / "outputs")
        # Support clean pre-run repos (after v2 corpus reset) by filling missing methods with synthetic answers
        if set(ev.METHOD_FILE_MAP) - set(methods):
            for name in ev.METHOD_FILE_MAP:
                if name not in methods:
                    marker = "TAGRAG_MARKER " if name == "tagrag_full" else ""
                    methods[name] = {
                        q["qid"]: {"qid": q["qid"], "method": name, "answer": f"{marker}Câu trả lời thử nghiệm cho {q['qid']} ({name})."}
                        for q in questions
                    }
        ev.validate_stage4_inputs(questions, methods)
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            for tag in ("one", "two"):
                client = FakeJudgeClient(tag)
                paths = ev.run_judge_for_pairs(
                    questions, methods, client, judge_tag=tag, outputs_dir=folder, limit_questions=2,
                )
                self.assertEqual(len(paths), 7)
                self.assertEqual(client.calls, 28)
            with paths[-1].open("a", encoding="utf-8") as stream:
                stream.write('{"qid":')
            methods["lightrag"][questions[0]["qid"]]["answer"] = "changed"
            ev.run_judge_for_pairs(
                questions, methods, client, judge_tag="two", outputs_dir=folder, limit_questions=2,
            )
            self.assertEqual(client.calls, 30)
            (folder / "judge_old.jsonl").write_text("invalid", encoding="utf-8")
            summary = ev.aggregate_all_results(questions, methods, folder, judge_tags=["one", "two"])
            self.assertEqual(summary["global_inter_judge_agreement"]["Overall Winner"]["n"], 14)

    def test_constrained_retry_preserves_all_vote_combinations(self) -> None:
        from unittest.mock import Mock

        client = Mock()
        client.complete.side_effect = ["incomplete", ev.JUDGE_CHOICES[5]]
        result = ev.judge_direction(client, "test", 512)
        self.assertNotIn("structured_choices", client.complete.call_args_list[0].kwargs)
        self.assertEqual(len(set(client.complete.call_args.kwargs["structured_choices"])), 16)
        self.assertEqual([result[c]["Winner"] for c in ev.CRITERIA], ["Answer 1", "Answer 2"] * 2)

    def test_cohens_kappa(self) -> None:
        perfect = ev.compute_cohens_kappa(["A", "B", "A", "Tie"], ["A", "B", "A", "Tie"])
        self.assertEqual(perfect["raw_agreement_pct"], 100.0)
        self.assertEqual(perfect["cohens_kappa"], 1.0)

        partial = ev.compute_cohens_kappa(["A", "A", "B", "B"], ["A", "B", "B", "B"])
        self.assertEqual(partial["raw_agreement_pct"], 75.0)
        self.assertGreater(partial["cohens_kappa"], 0.4)

    def test_end_to_end_judge_swap_resume_and_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            questions = [
                {
                    "qid": "q_001",
                    "group": "A",
                    "scope": "CROSS",
                    "question": "So sánh tư tưởng Thiền và Nho qua 3 bộ sách?",
                    "reference_answer": "",
                    "key_facts": [],
                },
                {
                    "qid": "q_061",
                    "group": "B",
                    "scope": "VPO_01",
                    "question": "Trịnh Tử Sản dặn Thái Thúc điều gì?",
                    "reference_answer": "Trịnh Tử Sản dặn Thái Thúc dùng khoan hòa và chính sách mạnh.",
                    "key_facts": ["Trịnh Tử Sản dặn Thái Thúc dùng khoan hòa và chính sách mạnh."],
                },
            ]
            methods = {
                "tagrag_full": {
                    "q_001": {"qid": "q_001", "answer": "TAGRAG_MARKER tổng hợp xuyên sách rất sâu."},
                    "q_061": {"qid": "q_061", "answer": "TAGRAG_MARKER Trịnh Tử Sản dặn Thái Thúc dùng khoan hòa và chính sách mạnh."},
                },
                "naiverag": {
                    "q_001": {"qid": "q_001", "answer": "Đoạn trích cục bộ rời rạc."},
                    "q_061": {"qid": "q_061", "answer": "Nội dung chung chung không nhắc chi tiết."},
                },
            }

            # Judge 1 consistently prefers tagrag_full (both forward & backward)
            j1 = FakeJudgeClient("Qwen/Qwen2.5-14B-Instruct-AWQ", prefer_longer_or_first="tagrag")
            ev.run_judge_for_pairs(
                questions,
                methods,
                j1,
                judge_tag="qwen14b",
                outputs_dir=out_dir,
                selected_pairs=["tagrag_full_vs_naiverag"],
                concurrency=2,
            )
            self.assertEqual(j1.calls, 4)  # 2 questions x 2 directions

            # Re-run Judge 1 -> should resume with 0 new calls!
            ev.run_judge_for_pairs(
                questions,
                methods,
                j1,
                judge_tag="qwen14b",
                outputs_dir=out_dir,
                selected_pairs=["tagrag_full_vs_naiverag"],
                concurrency=2,
            )
            self.assertEqual(j1.calls, 4)

            # Judge 2 has pure position bias (always chooses Answer 1 -> Tie 50/50 after swap!)
            j2 = FakeJudgeClient("Orion-zhen/aya-expanse-8b-AWQ", prefer_longer_or_first="always_first")
            ev.run_judge_for_pairs(
                questions,
                methods,
                j2,
                judge_tag="aya8b",
                outputs_dir=out_dir,
                selected_pairs=["tagrag_full_vs_naiverag"],
                concurrency=2,
            )

            auto = ev.run_auto_metrics(questions, methods, skip_gpu_metrics=True)
            summary = ev.aggregate_all_results(questions, methods, out_dir, auto_metrics=auto)

            pair = summary["layer2_pairwise_judge"]["tagrag_full_vs_naiverag"]
            # Judge 1 gives 100% to tagrag_full, Judge 2 gives 50% (position-biased -> Tie) -> combined 75%
            self.assertEqual(pair["per_judge"]["qwen14b"]["all"]["criteria"]["Overall Winner"]["tagrag_full_win_pct"], 100.0)
            self.assertEqual(pair["per_judge"]["aya8b"]["all"]["criteria"]["Overall Winner"]["tagrag_full_win_pct"], 50.0)
            self.assertEqual(pair["combined_across_judges"]["all"]["criteria"]["Overall Winner"]["tagrag_full_win_pct"], 75.0)
            self.assertTrue((out_dir / "eval_summary.json").is_file())
            self.assertTrue((out_dir / "eval_report.md").is_file())


if __name__ == "__main__":
    unittest.main()
