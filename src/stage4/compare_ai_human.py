"""Match a single Check6 ballot with the archived AI review, never by letter."""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.stage4.human_eval import LOCAL, ROOT, METHODS, LETTERS, LABELS, dump, kappa, prepare, load_data

FOLDER = LOCAL / "check6"
AI = ROOT / "local/ai_check/ai_review.json"
VI = dict(zip(LABELS, ("Đủ", "Thiếu", "Sai")))


def stats(pairs, labels):
    n = len(pairs)
    counts = Counter(pairs)
    human, ai = (Counter(col) for col in zip(*pairs))
    agree = sum(counts[c, c] for c in labels)
    expected = sum(human[c] * ai[c] for c in labels) / n**2
    return {"n": n, "matches": agree, "agreement": round(agree/n, 5),
            "cohen_kappa": kappa(agree/n, expected),
            "human_rows_ai_columns": {h: {a: counts[h, a] for a in labels} for h in labels}}


def compare(key, ballot, archive, questions):
    form = key["forms"]["Check6"]
    mapping = form["mapping"]
    if (ballot["name"] != "Check6" or ballot["token"] != form["token"]
            or ballot["id"] != key["id"] or ballot["complete"] is not True
            or len(mapping) != 6 or set(ballot["votes"]) != set(mapping)):
        raise ValueError("Cần phiếu hoàn tất của đúng bộ Check6.")
    reviews = {r["qid"]: r for r in archive["reviews"]}
    if (archive["evaluation_type"] != "AI_only_reference_based_review"
            or len(reviews) != len(archive["reviews"]) or set(reviews) != set(questions)):
        raise ValueError("Cần đúng bộ AI chấm 24 câu CV04.")
    facts, prefs, differences, choices = [], [], [], []
    for qid, order in mapping.items():
        vote, review = ballot["votes"][qid], reviews[qid]
        best = vote["best"]
        refs = [c["reference"] for c in review["criteria"]]
        if (sorted(order) != sorted(METHODS) or refs != questions[qid]["key_facts"]
                or review["question"] != questions[qid]["question"]
                or len(vote["grades"]) != len(refs) or best not in (*LETTERS, "tie")
                or review["ai_preference"] not in (*METHODS, "tie")):
            raise ValueError(f"Dữ liệu không khớp ở {qid}")
        pick = order[LETTERS.index(best)] if best != "tie" else "tie"
        prefs.append((pick, review["ai_preference"]))
        choices.append({"qid": qid, "human": pick, "ai": review["ai_preference"]})
        for i, row in enumerate(vote["grades"]):
            if not isinstance(row, list) or len(row) != 3 or any(x not in VI for x in row):
                raise ValueError(f"Nhãn chưa đủ ở {qid}, ý {i+1}")
            for method, code in zip(order, row):
                h = VI[code]
                a = review["criteria"][i]["judgments"][method]
                if a not in VI.values():
                    raise ValueError(f"Nhãn AI không hợp lệ ở {qid}")
                facts.append((h, a))
                if h != a:
                    differences.append({"qid": qid, "method": method, "fact": i+1,
                                        "reference": refs[i], "human": h, "ai": a})
    return {"mode": "one_human_vs_one_ai", "human_questions": 6, "ai_questions": 24,
            "paired_questions": len(prefs), "facts": stats(facts, tuple(VI.values())),
            "preferences": stats(prefs, (*METHODS, "tie")),
            "choices": choices, "fact_disagreements": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "compare"])
    parser.add_argument("ballot", nargs="?", type=Path,
                        default=FOLDER / "returned/CV04_Check6_final.json")
    args = parser.parse_args()
    if args.action == "prepare":
        key = prepare(FOLDER)
        print(list(key["counts"]), sum(key["counts"].values()), "dữ kiện")
        return
    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))
    result = compare(read(FOLDER / "private_key.json"), read(args.ballot),
                     read(AI), load_data()[0])
    out = ROOT / "local/agreement.json"
    out.write_text(dump(result), encoding="utf-8")
    for label in ("facts", "preferences"):
        s = result[label]
        print(label, f"{s['matches']}/{s['n']} ({s['agreement']:.1%})",
              "Cohen's kappa", s["cohen_kappa"])
    print(out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(f"Không thể hoàn tất: {exc}") from exc
