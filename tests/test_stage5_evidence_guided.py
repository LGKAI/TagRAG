"""CPU-only contract checks for 5.9. All generated fixtures stay in temporary folders."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

from src.stage5 import evidence_guided as eg
from src.stage5 import bundle_evidence as bundle


def response(text, n=8):
    return dict(text=text, tokens=n, input=1000, finish="stop")


class TestEvidenceGuided(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = eg.inputs()

    def test_no_reference_fields_in_model_input(self):
        self.assertEqual(len(self.tasks), 24)
        for t in self.tasks:
            self.assertEqual(set(vars(t)), {"question", "context", "qid"})
            blocks = eg.spans(t.context)
            self.assertEqual("".join(blocks.values()), t.context)
            self.assertIn(t.question, eg.prompt(t, blocks))
            ids = eg.pick("E02 E02 E01 E999 E000 FAKE_CLAIM", blocks)
            self.assertEqual(ids, ["E02", "E01"])
            final = eg.prompt(t, blocks, ids)
            self.assertNotIn("FAKE_CLAIM", final)
            self.assertEqual(final.count("[★] "), 3)  # two spans + instructions
            self.assertIn(t.context, eg.prompt(t, blocks, []))
            self.assertEqual(eg.pick("NONE", blocks), [])

    def test_fixed_budget_and_pilot_resume(self):
        def generate(prompts, limits, tasks, selecting):
            calls.extend(t.qid for t in tasks)
            self.assertEqual(limits, [64 if selecting else 755] * len(tasks))
            return [response("E02 E03" if selecting else "Mô phỏng.", 13 if selecting else 755)
                    for _ in tasks]

        calls = []
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder)
            eg.inference(self.tasks[:2], out, generate)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                eg.evaluate(out, self.tasks)
            eg.inference(self.tasks, out, generate)
            eg.inference(self.tasks[:2], out, generate)
            self.assertEqual(len(calls), 48)
            self.assertEqual(len(list((out / "checkpoints").glob("*.json"))), 24)
            t = self.tasks[0]
            with self.assertRaisesRegex(ValueError, "Stale"):
                eg.load_done(out, eg.Input(t.qid, t.question, t.context + " changed"))

    def test_invalid_completion_is_not_checkpointed(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder)
            for text, n in [("", 10), ("bad", 770)]:
                def generate(prompts, limits, tasks, selecting):
                    return [response("E01") if selecting else response(text, n)]
                with self.assertRaises(ValueError):
                    eg.inference(self.tasks[:1], out, generate)
                self.assertFalse(eg.checkpoint(out, self.tasks[0]).exists())

    def test_worker_api_without_gpu(self):
        calls = []

        class Tokenizer:
            def apply_chat_template(self, messages, **options):
                calls.append(options)
                return [1, 2, 3]

        class Engine:
            def __init__(self, **options):
                self.options = options

            def get_tokenizer(self):
                return Tokenizer()

            def generate(self, requests, sampling_params, use_tqdm):
                results = []
                for req, params in zip(requests, sampling_params):
                    text = "E01" if params.max_tokens == 64 else "Mô phỏng."
                    result = SimpleNamespace(finish_reason="stop", text=text, token_ids=[9, 8])
                    results.append(SimpleNamespace(outputs=[result], **req))
                return results

        stub = SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace)
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"vllm": stub}):
            with contextlib.redirect_stdout(io.StringIO()):
                eg.gpu_worker(self.tasks[:2], Path(folder), 2)
            self.assertTrue(all(not x["enable_thinking"] for x in calls))
            self.assertEqual(len(calls), 4)
            self.assertEqual(eg.load_done(Path(folder), self.tasks[0])["selected"], ["E01"])

    def test_replay_archived_hybrid_as_control(self):
        baseline = {r["qid"]: r["answer"] for r in eg.metrics.load_jsonl(
            eg.ROOT / "outputs/inference/tagrag_hybrid.jsonl")}

        def replay(prompts, limits, tasks, selecting):
            return [response("E01" if selecting else baseline[t.qid]) for t in tasks]

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder) / "stage5_evidence"
            eg.inference(self.tasks, out, replay)
            eg.evaluate(out, self.tasks)
            with zipfile.ZipFile(out.parent / "stage5_evidence_outputs_core.zip") as zipf:
                result = json.loads(zipf.read("outputs/stage5_evidence/summary.json"))
                self.assertEqual(result["methods"][eg.NEW], result["methods"][eg.BASE])
                self.assertEqual(result["methods"][eg.NEW]["retained"], 16)
                self.assertEqual(result["methods"][eg.NEW]["strict_hits"], 19)
                self.assertEqual(result["strict_gains"] + result["strict_losses"], 0)
                self.assertEqual(result["exploratory_strict_answer"]["delta_pp"], 0)
                self.assertEqual(result["exploratory_strict_answer"]["p"], 1)
                self.assertEqual(len(zipf.read("outputs/stage5_evidence/facts.jsonl").splitlines()), 99)
                self.assertEqual(len(zipf.read("outputs/stage5_evidence/answers.jsonl").splitlines()), 24)

    def test_archived_stage5_evidence_results(self):
        folder = eg.ROOT / "outputs/stage5_evidence"

        def read(name):
            return (folder / name).read_text(encoding="utf-8")

        rows = [json.loads(line) for line in read("answers.jsonl").splitlines()]
        self.assertEqual([r["qid"] for r in rows], eg.IDS)
        candidates = {r["qid"]: r for r in rows}
        # Commit 2ee7600 preserves the exact pre-migration runner and its checkpoint signatures.
        inputs = [[t.qid, t.question, t.context] for t in self.tasks]
        self.assertEqual(eg.digest(eg.as_json(inputs)),
                         "fd3c6234dfbfe4202e1b54c9c2e0f382e50d4d8c4a28099bf2ffd96c3070c8f7")
        self.assertEqual(eg.digest(read("answers.jsonl")),
                         "dfff2706887d5438919185947b55d42a64b1fa18bfc8937c13dde171b1515ba6")
        for t in self.tasks:
            r = candidates[t.qid]
            self.assertEqual(r["context_sha256"], eg.digest(t.context))
            self.assertEqual(r["selected"], eg.pick(r["selector_output"], eg.spans(t.context)))
            self.assertEqual((r["selection_finish"], r["answer_finish"]), ("stop", "stop"))
            self.assertLessEqual(r["answer_tokens"] + r["selection_tokens"], eg.BUDGET)
            self.assertEqual(len(r["selected"]), 8)

        saved = json.loads(read("summary.json"))
        run = saved.pop("generation")
        self.assertEqual(run["program_sha256"], "071fd04f38de337f5d34a55e15d7fe9acaf462e2d4f6e3eb83e52ef7b50c6257")
        self.assertEqual(run["calls"], 2 * len(rows))
        self.assertEqual(run["prompt_tokens"], sum(sum(r["prompt_tokens"]) for r in rows))
        self.assertEqual(run["completion_tokens"], sum(r["selection_tokens"] + r["answer_tokens"] for r in rows))
        summary, facts, auto = eg.compare(self.tasks, candidates)
        self.assertEqual(facts, [json.loads(line) for line in read("facts.jsonl").splitlines()])
        self.assertEqual(auto, json.loads(read("auto.json")))
        self.assertEqual(eg.review(self.tasks, candidates).splitlines(), read("review.md").splitlines())
        # Reaggregate the saved GPU scores. CPU replay covers all other metrics.
        bert = json.loads(read("bertscore.json"))
        self.assertEqual(bert["model"], "xlm-roberta-large")
        for method in (eg.BASE, eg.NEW):
            scores = bert["f1"][method]
            self.assertEqual(sorted(scores), eg.IDS)
            self.assertTrue(all(math.isfinite(x) for x in scores.values()))
            summary["methods"][method]["bertscore_f1"] = round(statistics.mean(scores.values()), 4)
        self.assertEqual(summary, saved)

    def test_notebook_runner_matches_local_source(self):
        nb = json.loads((eg.ROOT / "notebooks/stage5_kaggle_evidence_guided.ipynb").read_text(
            encoding="utf-8"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for cell in code:
            compile(cell, "<notebook>", "exec")
        self.assertIn(eg.CODES, code[0])
        self.assertTrue(nb == bundle.sync(copy.deepcopy(nb)), "Run python -m src.stage5.bundle_evidence")
        self.assertIn(Path(eg.__file__).read_text(encoding="utf-8"), code[2])

    def test_packaged_notebook_check(self):
        nb = json.loads(bundle.NOTEBOOK.read_text(encoding="utf-8"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            tmp = Path(folder).as_posix()
            code[0] = (code[0].replace('MODE = "full"', 'MODE = "check"')
                       .replace('/kaggle/working', tmp + '/working')
                       .replace('tempfile.mkdtemp(prefix="lm40_stage5_evidence_")', repr(tmp + '/snapshot')))
            env = {}
            for cell in code:
                exec(cell, env)
            self.assertEqual(env["PROGRAM"].read_text(encoding="utf-8"),
                             Path(eg.__file__).read_text(encoding="utf-8"))
            self.assertFalse(any(name.startswith("local/") for name in env["files"]))


if __name__ == "__main__":
    unittest.main()
