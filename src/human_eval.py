"""Build one offline Check6 form for comparison with the CV04 AI review."""
from __future__ import annotations

import json
import random
import uuid
from collections import Counter
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local" / "human_eval"
METHODS = ("naiverag", "tagrag_full", "tagrag_hybrid")
LETTERS = "ABC"
SCOPES = ("VPO_01", "VPO_02", "VPO_03", "CROSS")
LABELS = ("full", "missing", "wrong")
TEMPLATE = Path(__file__).with_name("human_eval.html")


def indexed(path, key):
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if row[key] in result:
                raise ValueError(f"Duplicate {row[key]} in {path}")
            result[row[key]] = row
    return result


def load_data():
    questions = indexed(ROOT / "data/eval/eval_questions.jsonl", "qid")
    questions = {k: q for k, q in questions.items() if q["group"] == "B"}
    docs = indexed(ROOT / "data/processed/corpus_docs.jsonl", "doc_id")
    if (Counter(q["scope"] for q in questions.values()) != Counter({s: 6 for s in SCOPES})
            or sum(len(q["key_facts"]) for q in questions.values()) != 99):
        raise ValueError("Expected 24 CV04 Group B questions with 99 facts")
    for qid, q in questions.items():
        if not q["source_doc_ids"] or not all(docs[k]["text"].strip() for k in q["source_doc_ids"]):
            raise ValueError(f"Missing source for {qid}")
    answers = {}
    for m in METHODS:
        rows = indexed(ROOT / f"outputs/inference/{m}.jsonl", "qid")
        answers[m] = {}
        for qid in questions:
            row = rows[qid]
            if row["method"] != m or not row["answer"].strip() or row.get("error"):
                raise ValueError(f"Invalid {m} answer for {qid}")
            answers[m][qid] = row["answer"]
    return questions, docs, answers


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def prepare(folder):
    manifest_path = folder / "private_key.json"
    if manifest_path.exists():
        raise FileExistsError(f"Đã có bộ phiếu ở {folder}. Giữ nguyên để tiếp tục chấm.")
    questions, docs, answers = load_data()
    rng = random.Random(42)
    extra = rng.sample(SCOPES, 2)
    chosen = []
    for scope in SCOPES:
        # These two examples were already discussed in the walkthrough.
        pool = sorted(k for k, q in questions.items()
                      if q["scope"] == scope and k not in ("q_061", "q_082"))
        chosen.extend(rng.sample(pool, 1 + (scope in extra)))
    rng.shuffle(chosen)
    orders = list(permutations(METHODS))
    random.SystemRandom().shuffle(orders)
    mapping = dict(zip(chosen, orders))
    name = "Check6"
    template = TEMPLATE.read_text(encoding="utf-8")
    manifest = {"id": uuid.uuid4().hex, "forms": {}, "counts": {
        qid: len(questions[qid]["key_facts"]) for qid in chosen}}
    tasks, sources = [], {}
    for qid, order in mapping.items():
        q = questions[qid]
        tasks.append({"id": qid, "scope": q["scope"], "question": q["question"],
                      "facts": q["key_facts"], "sources": q["source_doc_ids"],
                      "answers": [answers[m][qid] for m in order]})
        for key in q["source_doc_ids"]:
            d = docs[key]
            sources[key] = {k: d[k] for k in ("section", "page_start", "page_end", "text")}
    token = uuid.uuid4().hex
    manifest["forms"][name] = {"token": token, "mapping": mapping}
    payload = {"id": manifest["id"], "name": name, "token": token,
               "tasks": tasks, "docs": sources}
    # The answers are original model outputs. Do not interpolate them as markup.
    page = template.replace("__PAYLOAD__", dump(payload).replace("<", r"\u003c"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "returned").mkdir(exist_ok=True)
    path = folder / f"{name}.html"
    if path.exists():
        raise FileExistsError(f"Đã có phiếu tại {path}")
    manifest_path.write_text(dump(manifest), encoding="utf-8")
    path.write_text(page, encoding="utf-8")
    print(f"Đã tạo phiếu tại {path}")
    return manifest


def kappa(observed, expected):
    return None if expected == 1 else round((observed - expected) / (1 - expected), 5)
