"""Reference-based KFR checks. Standard library only, no inference or GPU."""
import argparse
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from src.stage4.evaluate import discover_method_outputs, load_jsonl, score_key_fact_lexical

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
SCOPES = {"CV04": 99, "VPO_04": 16, "EXT_01": 12}
VARIANTS = [
    ("Truyền kì mạn lục", "Truyền kỳ mạn lục"),
    ("Truyền kì tân phả", "Truyền kỳ tân phả"),
    ("Bích Câu kì ngộ kí", "Bích Câu kỳ ngộ ký"),
    ("Đại Việt sử ký toàn thư", "Đại Việt sử kí toàn thư", "ĐVSKTT"),
    ("Khóa hư lục", "Khoá hư lục"),
    ("Minh Ti", "Minh Ty"),
]
META = re.compile(
    r"\b(?:VPO|EXT)[ _-]*0\d(?:[ _-]+(?:doc|chunk|p)[ _-]*\d+)*\b"
    r"|\b(?:qx?|doc|chunk)[_-]\d+\b"
    r"|\b(?:trang(?:\s+pdf)?|tr\.|đoạn)\s*\d+(?:\s*[-–]\s*\d+)?\b",
    re.I,
)
YEAR = re.compile(r"\b\d{3,4}\b")
RANGE = re.compile(r"\b(\d{3,4})\s*(?:[-‐‑–—]|đến(?: năm)?)\s*(\d{3,4})\b")
MONTH_DAY = re.compile(
    r"\b(?:(?:ngày\s+)?(?P<day>\d{1,2})\s+)?tháng\s+(?P<month>\d{1,2})\s+(?:năm\s+)?$"
    r"|\b(?P<dd>\d{1,2})[/-](?P<mm>\d{1,2})[/-]$"
    r"|\btháng\s+(?P<m>\d{1,2})[/-]$"
)


def date_parts(prefix):
    """Read explicit Vietnamese dates immediately preceding a year."""
    m = MONTH_DAY.search(prefix)
    if not m:
        return None, None
    day = m["day"] or m["dd"]
    return int(m["month"] or m["mm"] or m["m"]), int(day) if day else None


def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"[*_~\x60]", "", META.sub(" ", text)).casefold()


@lru_cache(maxsize=512)
def pattern(name):
    variants = next((group for group in VARIANTS if name in group), (name,))
    phrases = [r"[ \t‐‑–—-]+".join(re.findall(r"\w+", clean(v))) for v in variants]
    return re.compile(r"(?<!\w)(?:" + "|".join(phrases) + r")(?!\w)")


def load_rules():
    rows = load_jsonl(ROOT / "data/eval/eval_questions.jsonl")
    rows += load_jsonl(ROOT / "data/extra/extra_questions.jsonl")
    questions = {q["qid"]: q for q in rows if q["group"] == "B"}
    rules = json.loads((ROOT / "data/eval/kfr_requirements.json").read_text(encoding="utf-8"))
    if set(questions) != set(rules):
        raise ValueError("KFR annotations do not match question IDs")
    for qid, entries in rules.items():
        if [e["reference"] for e in entries] != questions[qid]["key_facts"]:
            raise ValueError(f"Stale annotations: {qid}")
        for e in entries:
            dates = e.get("years", {})
            years = {y for ys in dates.values() for y in ys}
            counts = set(e.get("counts", []))
            if (years & counts or years | counts != set(YEAR.findall(clean(e["reference"])))
                    or not dates.keys() <= set(e["names"])
                    or any(name not in e["reference"] for name in e["names"])):
                raise ValueError(f"Invalid name/year annotations: {qid}: {e}")
    return questions, rules


def linked_years(text, subjects):
    """Heuristic: use the preceding dated subject or the first if year-first."""
    # A parenthetical list can contain semicolons without ending the statement
    # about the work named before the list (CV04 q_074).
    text = re.sub(r"\([^()\n]*\)", lambda m: m.group().replace(";", ","), text)
    for clause in re.split(r"[.!?;\n]+", text):
        if not YEAR.search(clause):
            continue
        mentions = sorted((m.start(), name) for name in subjects
                          for m in pattern(name).finditer(clause))
        if not mentions:
            continue
        for y in YEAR.finditer(clause):
            if re.match(r"\s*(?:bài|điệu|thể|đề mục|trang|quyển)\b", clause[y.end():]):
                continue
            if re.search(r"\b(?:không phải(?: là)?|thay vì)\s*(?:năm\s*)?$", clause[:y.start()]):
                continue
            previous = [m for m in mentions if m[0] < y.start()]
            offset, name = previous[-1] if previous else mentions[0]
            if len(clause[min(offset, y.start()):max(offset, y.start())].split()) <= 48:
                yield name, y.group(), *date_parts(clause[:y.start()])


def score_strict(rule, answer, *, subjects=()):
    """Preserve Stage 4 as a control and evaluate stricter constraints separately."""
    fact = rule["reference"]
    legacy = score_key_fact_lexical(fact, answer)["matched"]
    text = clean(answer)
    masked = score_key_fact_lexical(clean(fact), text)["matched"]
    missing = [n for n in rule["names"] if not pattern(n).search(text)]
    dates = rule.get("years", {})
    years = set(YEAR.findall(text))
    subjects = set(subjects) | set(dates)
    links = set(linked_years(text, subjects)) if dates else set()
    precise = {(n, y): (month, day)
               for n, y, month, day in linked_years(clean(fact), subjects) if month}
    ranges = set(RANGE.findall(text)) if dates else set()
    reversed_ranges = [f"{b}–{a}" for a, b in RANGE.findall(clean(fact))
                       if (b, a) in ranges and (a, b) not in ranges]
    absent, unrelated = [], []
    for name, required in dates.items():
        for year in required:
            month, day = precise.get((name, year), (None, None))
            if year not in years:
                absent.append(year)
            elif not any(n == name and y == year and
                         (month is None or month == mo) and (day is None or day == d)
                         for n, y, mo, d in links):
                unrelated.append(f"{name} ({year})")
    return {"legacy": legacy, "masked": masked, "missing_names": missing,
            "missing_years": absent, "unlinked_years": unrelated,
            "reversed_ranges": reversed_ranges,
            "strict": bool(masked and not (missing or absent or unrelated or reversed_ranges))}


def controls(rules):
    """Synthetic sensitivity checks, independent of the saved model answers."""
    stats = {k: dict(total=0, legacy=0, masked=0, strict=0)
             for k in ("unchanged", "altered_name", "altered_year")}

    def record(group, rule, text, subjects):
        score = score_strict(rule, text, subjects=subjects)
        stats[group]["total"] += 1
        for metric in ("legacy", "masked", "strict"):
            stats[group][metric] += score[metric]

    for rows in rules.values():
        subjects = {n for e in rows for n in e.get("years", {})}
        for rule in rows:
            ref = rule["reference"]
            record("unchanged", rule, ref, subjects)
            for name in rule["names"]:
                # Replace the last word of this name everywhere in the fact.
                replacement = name[:len(name) - len(name.split()[-1])] + "XYZ"
                record("altered_name", rule, ref.replace(name, replacement), subjects)
            for years in rule.get("years", {}).values():
                for y in years:
                    other = int(y) + 1
                    while str(other) in ref:
                        other += 1
                    record("altered_year", rule, ref.replace(y, str(other)), subjects)
    return stats


def compare_human(details):
    """Use only the reader's Check6 ballot. Do not read the automated AI judgments."""
    from src.stage4.human_eval import LABELS, LETTERS, METHODS

    base = ROOT / "local/human_eval/check6"
    key = json.loads((base / "private_key.json").read_text(encoding="utf-8"))
    form = key["forms"]["Check6"]
    ballot = json.loads((base / "returned/CV04_Check6_final.json").read_text(encoding="utf-8-sig"))
    if (ballot["name"] != "Check6" or ballot["id"] != key["id"]
            or ballot["token"] != form["token"] or ballot["complete"] is not True
            or len(ballot["votes"]) != 6 or set(ballot["votes"]) != set(form["mapping"])):
        raise ValueError("Wrong or incomplete Check6 ballot")
    by_key = {(e["qid"], e["fact"], e["method"]): e for e in details}
    pairs = []
    for qid, v in ballot["votes"].items():
        order = form["mapping"][qid]
        if sorted(order) != sorted(METHODS) or len(v["grades"]) != key["counts"][qid]:
            raise ValueError(f"Invalid Check6 mapping: {qid}")
        for i, grades in enumerate(v["grades"], 1):
            if len(grades) != len(LETTERS) or any(g not in LABELS for g in grades):
                raise ValueError(f"Invalid grade: {qid}/{i}")
            for method, label in zip(order, grades):
                pairs.append((label, by_key[qid, i, method]))
    if len(pairs) != 75:
        raise ValueError("Expected 25 facts across three systems")
    result = {}
    for metric in ("legacy", "masked", "strict"):
        tp = sum(label == "full" and e[metric] for label, e in pairs)
        fp = sum(label != "full" and e[metric] for label, e in pairs)
        fn = sum(label == "full" and not e[metric] for label, e in pairs)
        tn = len(pairs) - tp - fp - fn
        result[metric] = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                              precision=round(tp/(tp+fp), 5) if tp+fp else None,
                              recall=round(tp/(tp+fn), 5) if tp+fn else None,
                              f1=round(2*tp/(2*tp+fp+fn), 5) if tp+fp+fn else None)
    return result


def datasets():
    base = OUT / "evaluation/eval_auto_metrics.json"
    cv = json.loads(base.read_text(encoding="utf-8"))["methods"]
    yield "CV04", discover_method_outputs(OUT), cv
    extra = OUT / "extra"
    saved = json.loads((extra / "extra_eval_auto.json").read_text(encoding="utf-8"))
    for scope, prefix in (("VPO_04", "vpo04"), ("EXT_01", "ext01")):
        methods = {}
        for method in saved["overall"]["methods"]:
            rows = load_jsonl(extra / f"{prefix}_{method}.jsonl")
            answers = {r["qid"]: r for r in rows}
            if len(answers) != len(rows) or any(
                    r["scope"] != scope or r["method"] != method for r in rows):
                raise ValueError(f"Invalid {scope}/{method}")
            methods[method] = answers
        yield scope, methods, saved["by_scope"][scope]["methods"]


def evaluate(questions, rules):
    details, summary = [], {}
    for scope, methods, saved in datasets():
        if set(methods) != set(saved) or len(methods) != (9 if scope == "CV04" else 4):
            raise ValueError(f"Unexpected systems for {scope}")
        summary[scope] = {}
        for method, answers in methods.items():
            entries = []
            for qid, q in questions.items():
                if (q["scope"] if q["scope"] in SCOPES else "CV04") != scope:
                    continue
                pred = answers[qid]
                if pred.get("error") or not pred["answer"].strip():
                    raise ValueError(f"Invalid answer: {method}/{qid}")
                subjects = {name for e in rules[qid] for name in e.get("years", {})}
                for i, rule in enumerate(rules[qid], 1):
                    result = score_strict(rule, pred["answer"], subjects=subjects)
                    entries.append(dict(scope=scope, method=method, qid=qid, fact=i, **result))
            counts = {k: sum(e[k] for e in entries) for k in ("legacy", "masked", "strict")}
            counts["total"] = len(entries)
            counts["strict_recall"] = round(counts["strict"] / len(entries), 5)
            if (counts["legacy"] != saved[method]["key_fact_lexical_hits"]
                    or len(entries) != SCOPES[scope]):
                raise ValueError(f"Archived results differ for {scope}/{method}")
            summary[scope][method] = counts
            details.extend(entries)
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check6", action="store_true", help="Compare with the local Check6 ballot")
    args = parser.parse_args()
    questions, rules = load_rules()
    summary, details = evaluate(questions, rules)
    checks = controls(rules)
    print("Synthetic controls (hits)", checks)
    folder = OUT / "analysis/kfr_strict"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "controls.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    if args.check6:
        comparison = compare_human(details)
        (folder / "check6.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        print("Check6 (positive = full)", comparison)
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "facts.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in details), encoding="utf-8")
    for scope, methods in summary.items():
        print(scope, "original / cleaned / strict")
        for m, r in methods.items():
            print(m, r["legacy"], r["masked"], r["strict"], "/", r["total"])


if __name__ == "__main__":
    main()
