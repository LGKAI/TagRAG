"""Stage 5.8. Diagnose paired KFR misses and audit them against saved reviews."""
import json
import re
from collections import Counter

from src.stage4 import human_eval
from src.stage5 import evidence_retention as er
from src.stage5 import kfr_strict as kfr
from src.stage4.evaluate import strip_diacritics

OUT = er.BASE / "error_analysis"
VI = {"Đủ": "full", "Thiếu": "missing", "Sai": "wrong"}
DATE_PAIR = re.compile(r"\s*\(\s*(\d{3,4})\s*[-–—]\s*(\d{3,4})\b")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reviews(questions):
    """Recover Check6 labels from published agreements and disagreements only."""
    archive = read(kfr.ROOT / "local/ai_check/ai_review.json")
    comparison = read(kfr.ROOT / "local/agreement.json")
    ai = {}
    for q in archive["reviews"]:
        qid = q["qid"]
        if (q["question"] != questions[qid]["question"]
                or [r["reference"] for r in q["criteria"]] != questions[qid]["key_facts"]):
            raise ValueError(f"Reference mismatch: {qid}")
        for i, fact in enumerate(q["criteria"], 1):
            if set(fact["judgments"]) != set(er.FOCUS):
                raise ValueError(f"Unexpected methods: {qid}")
            for method, judgment in fact["judgments"].items():
                ai[qid, i, method] = VI[judgment]
    checked = {r["qid"] for r in comparison["choices"]}
    human = {k: v for k, v in ai.items() if k[0] in checked}
    for r in comparison["fact_disagreements"]:
        key = r["qid"], r["fact"], r["method"]
        if (human[key] != VI[r["ai"]] or r["human"] == r["ai"]
                or questions[r["qid"]]["key_facts"][r["fact"] - 1] != r["reference"]):
            raise ValueError(f"Check6 mismatch: {key}")
        human[key] = VI[r["human"]]
    matrix = Counter((h, ai[k]) for k, h in human.items())
    expected = comparison["facts"]["human_rows_ai_columns"]
    if (len(ai) != 297 or len(human) != 75 or len(checked) != 6
            or any(matrix[VI[h], VI[a]] != expected[h][a] for h in VI for a in VI)):
        raise ValueError("Check6 counts do not match the archived review")
    return ai, human


def date_pairs(name, text):
    # Only direct parenthetical dates. Never compare unrelated numbers in a list.
    return {match.groups() for m in kfr.pattern(name).finditer(text)
            if (match := DATE_PAIR.match(text, m.end()))}


def conflicts(rule, answer):
    out = []
    for name in rule.get("years", {}):
        expected = date_pairs(name, kfr.clean(rule["reference"]))
        if len(expected) != 1:
            continue
        for pair in sorted(date_pairs(name, answer) - expected):
            out.append(dict(name=name, reference=list(next(iter(expected))), observed=list(pair)))
    return out


def spelling_traces(missing, answer, context, sources):
    """Track accent variants. These are candidates, not OCR attributions."""
    if not missing:
        return []
    out = []
    folded = strip_diacritics(answer)
    for name in missing:
        if len(name.split()) < 2:
            continue
        pattern = kfr.pattern(strip_diacritics(name))
        variants = {answer[m.start():m.end()] for m in pattern.finditer(folded)}
        for variant in sorted(variants):
            match = kfr.pattern(variant)
            out.append(dict(expected=name, observed=variant, in_context=bool(match.search(context)),
                            source_docs=[doc for doc, text in sources if match.search(text)]))
    return out


def verdict(hit, grade):
    if grade is None:
        return None
    return ("tp" if hit else "fn") if grade == "full" else ("fp" if hit else "tn")


def diagnose(rule, context_score, answer_score, text, ctx, sources):
    names = answer_score["missing_names"]
    years = answer_score["missing_years"]
    variants = spelling_traces(names, text, ctx, sources)
    wrong_dates = conflicts(rule, text)
    # A fact may require multiple names. Some can be missing at both stages
    # while another appears only in the retrieved context.
    gaps = {}
    for label, items in (("name", names), ("year", years)):
        missed = context_score["missing_" + label + "s"]
        for value in items:
            code = label + ("_missing_both" if value in missed else "_in_context_only")
            gaps.setdefault(code, []).append(value)
    flags = {
        "name_absent": bool(names),
        "year_absent": bool(years),
        "year_unlinked": bool(answer_score["unlinked_years"]),
        "range_reversed": bool(answer_score["reversed_ranges"]),
        "date_pair_conflict": bool(wrong_dates),
        "accent_candidate": bool(variants),
        "variant_in_source_and_context": any(v["in_context"] and v["source_docs"] for v in variants),
        "lexical_only_failure": not answer_score["masked"] and not (
            names or years or answer_score["unlinked_years"] or answer_score["reversed_ranges"]),
    }
    return dict(flags=[k for k, v in flags.items() if v] + list(gaps),
                **({"gaps": gaps} if gaps else {}),
                **({"variants": variants} if variants else {}),
                **({"date_conflicts": wrong_dates} if wrong_dates else {}))


def summarize(rows):
    result = dict(total=len(rows), transitions=dict(Counter(r["transition"] for r in rows)),
                  flags=dict(Counter(f for r in rows for f in r["flags"])))
    for reviewer in ("ai", "human"):
        rated = [r for r in rows if r[reviewer] is not None]
        if not rated:
            continue
        result[reviewer] = dict(
            n=len(rated),
            grades_by_transition={s: dict(Counter(r[reviewer] for r in rated if r["transition"] == s))
                                  for s in er.STATES},
            strict=dict(Counter(r[reviewer + "_check"] for r in rated)),
            legacy=dict(Counter(r[reviewer + "_legacy"] for r in rated)))
    return result


def analyze():
    questions, rules = kfr.load_rules()
    ai, human = reviews(questions)
    docs = human_eval.indexed(kfr.ROOT / "data/processed/corpus_docs.jsonl", "doc_id")
    sources = {q: [(d, kfr.clean(docs[d]["text"])) for d in item["source_doc_ids"]]
               for q, item in questions.items() if item["scope"] in human_eval.SCOPES}
    previous = kfr.load_jsonl(er.OUT / "facts.jsonl")
    indexed = {(r["scope"], r["method"], r["qid"], r["fact"]): r for r in previous}
    if len(indexed) != len(previous):
        raise ValueError("Duplicate Stage 5.6 rows")
    details, summary = [], {}
    for scope, systems, _ in kfr.datasets():
        summary[scope] = {}
        for method, answers in systems.items():
            if method == "zeroshot":
                continue
            rows = []
            for qid, q in questions.items():
                if (q["scope"] if q["scope"] in kfr.SCOPES else "CV04") != scope:
                    continue
                item = answers[qid]
                text, ctx = item["answer"], item["retrieved_context"]
                if item.get("error") or not text.strip() or not ctx.strip():
                    raise ValueError(f"Missing input: {method}/{qid}")
                subjects = {n for r in rules[qid] for n in r.get("years", {})}
                cleaned = kfr.clean(text), kfr.clean(ctx)
                for i, rule in enumerate(rules[qid], 1):
                    key = (qid, i, method)
                    old = indexed.pop((scope, method, qid, i))
                    c = kfr.score_strict(rule, ctx, subjects=subjects)
                    a = kfr.score_strict(rule, text, subjects=subjects)
                    if (old["context"] != c["strict"] or old["answer"] != a["strict"]
                            or any(er.classify(c[k], a[k]) != old[k] for k in ("strict", "legacy"))):
                        raise ValueError(f"Run Step 5.6 again: {key}")
                    diag = diagnose(rule, c, a, *cleaned, sources.get(qid, []))
                    record = dict(scope=scope, method=method, qid=qid, fact=i,
                                  transition=old["strict"], **diag)
                    for name, grades in (("ai", ai), ("human", human)):
                        grade = grades.get(key)
                        record[name] = grade
                        if grade is not None:
                            record[name + "_check"] = verdict(a["strict"], grade)
                            record[name + "_legacy"] = verdict(a["legacy"], grade)
                    rows.append(record)
            summary[scope][method] = summarize(rows)
            details.extend(rows)
    if indexed or len(details) != 876:
        raise ValueError("Stage 5.6 coverage mismatch")
    focus = summarize([r for r in details if r["scope"] == "CV04" and r["method"] in er.FOCUS])
    check6 = read(er.BASE / "kfr_strict/check6.json")
    if focus["ai"]["n"] != 297 or focus["human"]["n"] != 75:
        raise ValueError("Review coverage mismatch")
    for metric in ("strict", "legacy"):
        if any(focus["human"][metric].get(k, 0) != check6[metric][k]
               for k in ("tp", "fp", "tn", "fn")):
            raise ValueError("Check6 score mismatch")
    return dict(by_scope=summary, cv04_focus=focus), details


def main():
    report, details = analyze()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "facts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in details), encoding="utf-8")
    print(len(details), "paired observations")
    print(report["cv04_focus"])
    for method in er.FOCUS:
        print(method, report["by_scope"]["CV04"][method])


if __name__ == "__main__":
    main()
