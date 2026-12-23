"""Offline integrity tests for Stage 0 aligned corpus and evaluation dataset."""

from __future__ import annotations

import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import stage0_build_extra_eval as bee  # noqa: E402
import stage0_fetch_extra_data as fved  # noqa: E402
import stage0_preprocess_corpus as corpus  # noqa: E402
import stage0_build_eval_dataset as evaluation  # noqa: E402
import stage4_evaluate as ev  # noqa: E402


class TestStage0CorpusAndEval(unittest.TestCase):
    def test_eval_rebuild_matches_cv04(self) -> None:
        saved = [json.loads(line) for line in evaluation.DEFAULT_OUT_PATH.read_text(
            encoding="utf-8").splitlines()]
        records = evaluation.build_records()
        self.assertEqual(records, saved)
        ok, report = evaluation.verify_dataset(
            records, evaluation.load_corpus_docs(evaluation.DEFAULT_DOCS_PATH))
        self.assertTrue(ok, report)

    def test_cv04_rebuild_without_pdfs(self) -> None:
        source = ROOT / "data/CV04"
        if not source.is_dir():
            self.skipTest("Local CV04 input is not installed")
        docs = []
        for build in (corpus.build_vpo_01, corpus.build_vpo_02, corpus.build_vpo_03):
            docs.extend(build(source)[0])
        for name, rebuilt in (("docs", docs), ("chunks", corpus.chunk_documents(docs))):
            path = ROOT / f"data/processed/corpus_{name}.jsonl"
            saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rebuilt), len(saved))
            for index, (actual, expected) in enumerate(zip(rebuilt, saved)):
                self.assertTrue(actual == expected, f"{name} mismatch at row {index + 1}")

    def test_aligned_corpus_integrity(self) -> None:
        proc = ROOT / "data" / "processed"
        stats = json.loads((proc / "corpus_stats.json").read_text(encoding="utf-8"))
        docs = [json.loads(l) for l in (proc / "corpus_docs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        chunks = [json.loads(l) for l in (proc / "corpus_chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

        self.assertEqual(stats["corpus_version"], "cv04_aligned")
        self.assertEqual(stats["total"]["aligned_works"], 544)
        self.assertEqual(stats["total"]["aligned_rows"], 9557)
        self.assertEqual(len(docs), stats["total"]["num_docs"])
        self.assertEqual(len(chunks), stats["total"]["num_chunks"])

        # Every book present, unique IDs, sane page spans and chunk sizes
        self.assertEqual(set(d["book_id"] for d in docs), {"VPO_01", "VPO_02", "VPO_03"})
        self.assertEqual(len({d["doc_id"] for d in docs}), len(docs))
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))
        doc_ids = {d["doc_id"] for d in docs}
        for d in docs:
            self.assertLessEqual(d["page_end"] - d["page_start"], 60, f"Abnormal span in {d['doc_id']}")
            self.assertTrue(d["text"].strip())
        for c in chunks:
            self.assertIn(c["doc_id"], doc_ids)
            self.assertGreaterEqual(c["word_count"], 100, f"Tiny chunk {c['chunk_id']}")
            self.assertLessEqual(c["word_count"], 1100, f"Oversized chunk {c['chunk_id']}")

    def test_eval_questions_grounding_and_zeroshot_alignment(self) -> None:
        docs = [json.loads(l) for l in (ROOT / "data/processed/corpus_docs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        qs = [json.loads(l) for l in (ROOT / "data/eval/eval_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        doc_ids = {d["doc_id"] for d in docs}

        self.assertEqual(len(qs), 84)
        self.assertEqual(Counter(q["group"] for q in qs), {"A": 60, "B": 24})
        grp_b = [q for q in qs if q["group"] == "B"]
        self.assertEqual(sum(len(q["key_facts"]) for q in grp_b), 99)

        # Every source_doc_id must exist in corpus_docs.jsonl
        for q in qs:
            self.assertTrue(q.get("source_doc_ids"), f"Empty source_doc_ids in {q['qid']}")
            for did in q["source_doc_ids"]:
                self.assertIn(did, doc_ids, f"Stale source_doc_id {did} in {q['qid']}")

        # Zero-shot output (preserved across corpus reset) must match all 84 QIDs
        zs_path = ROOT / "outputs/inference/zeroshot.jsonl"
        self.assertTrue(zs_path.is_file())
        zs_rows = [json.loads(l) for l in zs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual({r["qid"] for r in zs_rows}, {q["qid"] for q in qs})
        self.assertTrue(all((r.get("answer") or "").strip() for r in zs_rows))

        # Grounding check: >=95% of Group B key facts match inside a single corpus document
        doc_toks = {d["doc_id"]: set(ev.tokenize_vi_words(d["text"])) for d in docs}
        doc_nodia = {d["doc_id"]: {ev.strip_diacritics(t) for t in doc_toks[d["doc_id"]]} for d in docs}
        hits = 0
        for q in grp_b:
            for kf in q["key_facts"]:
                fact_clean = re.sub(r"\bVPO_0[123]\b", "", kf)
                ftoks = [t for t in ev.tokenize_vi_words(fact_clean) if t not in ev.VI_STOPWORDS and len(t) >= 2]
                fnums = [t for t in ftoks if t.isdigit()]
                matched = False
                for did in doc_ids:
                    pt, pn = doc_toks[did], doc_nodia[did]
                    nr = (sum(1 for n in fnums if n in pt) / len(fnums)) if fnums else 1.0
                    cr = sum(1.0 if t in pt else (0.85 if len(t) >= 3 and ev.strip_diacritics(t) in pn else 0.0) for t in ftoks)
                    if (cr / len(ftoks)) >= 0.45 and nr >= 0.5:
                        matched = True
                        break
                if matched:
                    hits += 1
        self.assertGreaterEqual(hits, 95, f"Expected >=95/99 grounded key facts, got {hits}/99")

    def test_extra_datasets_and_questions_verify_pass(self) -> None:
        extra_dir = ROOT / "data" / "extra"
        for name, d_fn, c_fn in (
            ("VPO_04", "extra_vpo04_docs.jsonl", "extra_vpo04_chunks.jsonl"),
            ("EXT_01", "extra_ext01_docs.jsonl", "extra_ext01_chunks.jsonl"),
        ):
            docs = [json.loads(l) for l in (extra_dir / d_fn).read_text(encoding="utf-8").splitlines() if l.strip()]
            chunks = [json.loads(l) for l in (extra_dir / c_fn).read_text(encoding="utf-8").splitlines() if l.strip()]
            res = fved.verify_dataset(name, docs, chunks)
            self.assertEqual(res["status"], "PASS", res["errors"])
            self.assertEqual(res["residual_markup_chunks"], 0)
            self.assertEqual(res["duplicate_chunks"], 0)

        qs = [json.loads(l) for l in (extra_dir / "extra_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = bee.verify_extra_questions(extra_dir, qs)
        self.assertEqual(rep["status"], "PASS", rep["errors"])
        self.assertEqual(rep["num_questions"], 16)
        self.assertEqual(rep["grounded_key_facts"], rep["total_key_facts"])


if __name__ == "__main__":
    unittest.main()
