"""Stage 5.6: pair saved context and answer matches without running a model."""
import json
from collections import Counter
from itertools import combinations

from src.stage5 import kfr_strict as kfr

BASE = kfr.OUT / "analysis"
OUT = BASE / "evidence_retention"
HYBRID = "tagrag_hybrid"
FOCUS = (HYBRID, "naiverag", "tagrag_full")
STATES = ("neither", "answer_only", "context_only", "both")
PARTS = ("combined_only", "passages_only", "summaries_only", "both")


def classify(context, answer):
    return STATES[2 * int(context) + int(answer)]


def summarize(states):
    counts = Counter(states)
    if set(counts) - set(STATES):
        raise ValueError("Unknown transition")
    n = counts["both"] + counts["context_only"]
    return dict(total=sum(counts.values()), context_hits=n,
                answer_hits=counts["both"] + counts["answer_only"],
                **{s: counts[s] for s in STATES},
                retention=round(counts["both"] / n, 6) if n else None)


def paired(left, right):
    """Restrict both denominators to the exact same strict context hits."""
    if left.keys() != right.keys():
        raise ValueError("Unpaired fact IDs")
    common = [key for key in left if left[key]["context"] and right[key]["context"]]
    shared = Counter((left[key]["answer"], right[key]["answer"]) for key in common)
    differing = Counter(qid for qid, i in common
                        if left[qid, i]["answer"] != right[qid, i]["answer"])
    return dict(common_context=len(common), both_answers=shared[True, True],
                left_answer_only=shared[True, False], right_answer_only=shared[False, True],
                neither_answer=shared[False, False], disagreements_by_question=dict(differing))


def split_hybrid(text):
    # Preserve headings so the two pieces contain the same words as the
    # original context. The score of the concatenation is computed separately.
    pieces = text.split("\n\n---\n\n### Phần 2:")
    if len(pieces) != 2 or not pieces[0].startswith("### Phần 1:"):
        raise ValueError("Unexpected Hybrid context sections")
    return pieces[0], "### Phần 2:" + pieces[1]


def analyze():
    questions, rules = kfr.load_rules()
    scores, answers = kfr.evaluate(questions, rules)
    def key(row):
        return row["scope"], row["method"], row["qid"], row["fact"]

    saved = kfr.load_jsonl(BASE / "kfr_strict/facts.jsonl")
    indexed = {key(row): row for row in saved}
    if (len(saved) != len(indexed) or len(saved) != len(answers)
            or any(indexed.get(key(row)) != row for row in answers)):
        raise ValueError("Answer scores differ from the archived KFR run")
    controls = json.loads((BASE / "tagrag_hybrid_context_check.json").read_text(
        encoding="utf-8"))["context_lexical_hits"]
    details, summary = [], {}
    for scope, methods, _ in kfr.datasets():
        systems = {}
        paired_rows = {}
        for method, predictions in methods.items():
            if method == "zeroshot":
                continue  # No retrieved context by design.
            rows = {}
            for qid, q in questions.items():
                dataset = q["scope"] if q["scope"] in kfr.SCOPES else "CV04"
                if dataset != scope:
                    continue
                text = predictions[qid]["retrieved_context"]
                if not text or not text.strip():
                    raise ValueError(f"Missing context for {scope}/{method}/{qid}")
                subjects = {name for e in rules[qid] for name in e.get("years", {})}
                if method == HYBRID:
                    summaries, passages = split_hybrid(text)
                for i, rule in enumerate(rules[qid], 1):
                    ctx = kfr.score_strict(rule, text, subjects=subjects)
                    ans = indexed[scope, method, qid, i]
                    entry = dict(scope=scope, book=q["scope"], method=method, qid=qid, fact=i,
                                 context=ctx["strict"], answer=ans["strict"],
                                 strict=classify(ctx["strict"], ans["strict"]),
                                 legacy=classify(ctx["legacy"], ans["legacy"]))
                    if method == HYBRID and ctx["strict"]:
                        s = kfr.score_strict(rule, summaries, subjects=subjects)["strict"]
                        p = kfr.score_strict(rule, passages, subjects=subjects)["strict"]
                        entry["hybrid_match"] = PARTS[2 * int(s) + int(p)]
                    if entry["strict"] == "context_only":
                        entry["failed_checks"] = {
                            name: ans[name] for name in ("missing_names", "missing_years",
                                                         "unlinked_years", "reversed_ranges")
                            if ans[name]}
                        if not ans["masked"]:
                            entry["failed_checks"]["cleaned_lexical"] = False
                    rows[qid, i] = entry
            system = {metric: summarize(r[metric] for r in rows.values())
                      for metric in ("strict", "legacy")}
            for metric in system:
                result = system[metric]
                if (result["total"] != kfr.SCOPES[scope]
                        or result["answer_hits"] != scores[scope][method][metric]):
                    raise ValueError(f"Inconsistent totals for {scope}/{method}/{metric}")
            if (scope == "CV04" and method in controls
                    and system["legacy"]["context_hits"] != controls[method]):
                raise ValueError(f"Lexical context mismatch for {method}")
            if scope == "CV04":
                books = sorted({r["book"] for r in rows.values()})
                system["strict_by_book"] = {
                    b: summarize(r["strict"] for r in rows.values() if r["book"] == b)
                    for b in books}
            if method == HYBRID:
                system["strict_by_part"] = {
                    part: summarize(r["strict"] for r in rows.values()
                                    if r.get("hybrid_match") == part)
                    for part in PARTS}
            systems[method] = system
            if method in FOCUS:
                paired_rows[method] = rows
            details.extend(rows.values())
        comparisons = [dict(left=a, right=b, **paired(paired_rows[a], paired_rows[b]))
                       for a, b in combinations(FOCUS, 2)]
        summary[scope] = dict(systems=systems, paired_strict=comparisons)
    return summary, details


def main():
    summary, details = analyze()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "facts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in details), encoding="utf-8")
    print(f"{len(details)} context-answer pairs")
    for scope, data in summary.items():
        print(scope, "context answer both context_only answer_only neither")
        for name, result in data["systems"].items():
            s = result["strict"]
            print(name, s["context_hits"], s["answer_hits"], s["both"],
                  s["context_only"], s["answer_only"], s["neither"])
        print("Hybrid", {k: (v["both"], v["total"])
                         for k, v in data["systems"][HYBRID]["strict_by_part"].items()})
        print(data["paired_strict"])


if __name__ == "__main__":
    main()
