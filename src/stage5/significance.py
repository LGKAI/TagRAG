"""Stage 5.7. Paired, question-level inference for the CV04 Group B audit."""
import json
from collections import Counter

import numpy as np

from src.stage5 import evidence_retention as retention

BASE = retention.BASE
OUT = BASE / "significance"
HYBRID = retention.HYBRID
BASELINES = ("tagrag_full", "naiverag")
METRICS = ("context", "answer", "retention", "shared_retention")
DRAWS = 10_000
SEED = 42


def load_data():
    questions, rules = retention.kfr.load_rules()
    ids = {qid: q for qid, q in questions.items() if q["scope"] not in ("EXT_01", "VPO_04")}
    expected = {(qid, i) for qid in ids for i in range(1, len(rules[qid]) + 1)}
    if (len(ids), len(expected)) != (24, 99):
        raise ValueError("Unexpected CV04 question set")
    data = {method: {} for method in (HYBRID, *BASELINES)}
    for row in retention.kfr.load_jsonl(retention.OUT / "facts.jsonl"):
        if row["scope"] != "CV04" or row["method"] not in data:
            continue
        rows = data[row["method"]]
        key = row["qid"], row["fact"]
        if (key not in expected or key in rows or row["book"] != ids[key[0]]["scope"]
                or not all(isinstance(row[k], bool) for k in ("context", "answer"))
                or row["strict"] != retention.classify(row["context"], row["answer"])
                or row["legacy"] not in retention.STATES):
            raise ValueError(f"Invalid or duplicate Stage 5.6 observation: {key}")
        rows[key] = row
    saved = json.loads((retention.OUT / "summary.json").read_text(encoding="utf-8"))["CV04"]
    for method, rows in data.items():
        if set(rows) != expected:
            raise ValueError(f"Incomplete Stage 5.6 data for {method}")
        for metric in ("strict", "legacy"):
            if retention.summarize(r[metric] for r in rows.values()) != saved["systems"][method][metric]:
                raise ValueError(f"Inconsistent Stage 5.6 totals: {method}/{metric}")
    return list(ids), data


def counts(qids, left, right):
    """Each row is [left hits, left eligible, right hits, right eligible]."""
    out = {metric: np.zeros((len(qids), 4), dtype=np.int64)
           for metric in (*METRICS, "lexical_answer")}
    index = {qid: i for i, qid in enumerate(qids)}
    if left.keys() != right.keys():
        raise ValueError("Mismatched question/fact keys")
    for key, a in left.items():
        b = right[key]
        i = index[key[0]]
        common = a["context"] and b["context"]
        for offset, row in ((0, a), (2, b)):
            c, y = row["context"], row["answer"]
            col = slice(offset, offset + 2)
            out["context"][i, col] += [c, 1]
            out["answer"][i, col] += [y, 1]
            out["retention"][i, col] += [c and y, c]
            out["shared_retention"][i, col] += [common and y, common]
            out["lexical_answer"][i, col] += [row["legacy"] in ("answer_only", "both"), 1]
    return out


def difference(totals):
    a, n, b, m = map(int, totals)
    return 100 * (a * m - b * n) / (n * m) if n and m else None


def bootstrap(rows, samples):
    """Resample whole paired questions and recompute both pooled rates."""
    a, n, b, m = rows[samples].sum(axis=1).T
    valid = (n > 0) & (m > 0)
    if not valid.any():
        return None, len(samples)
    delta = 100 * (a * m - b * n)[valid] / (n * m)[valid]
    return np.percentile(delta, [2.5, 97.5]).round(5).tolist(), int((~valid).sum())


def exact_swap(rows):
    """Two-sided paired randomization. Count identical sums without losing multiplicity."""
    a, n, b, m = map(int, rows.sum(axis=0))
    if not n or not m:
        raise ValueError("Undefined observed rate")
    # A swap transfers both numerator and denominator between systems.
    shifts = Counter({(0, 0): 1})
    active = 0
    for x, u, y, v in rows.tolist():
        if (x, u) == (y, v):
            continue
        active += 1
        shifts.update({(h + y - x, k + v - u): w for (h, k), w in shifts.items()})
    extreme = valid = 0
    for (h, k), weight in shifts.items():
        den = (n + k) * (m - k)
        if not den:
            continue
        num = (a + h) * (m - k) - (b - h) * (n + k)
        valid += weight
        if abs(num) * n * m >= abs(a * m - b * n) * den:
            extreme += weight
    return dict(active_questions=active, valid_swaps=valid, undefined_swaps=2**active - valid,
                extreme_swaps=extreme, p=extreme / valid)


def holm(values):
    adjusted = [0.0] * len(values)
    high = 0.0
    for i, idx in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        high = max(high, (len(values) - i) * values[idx])
        adjusted[idx] = min(1.0, high)
    return adjusted


def estimate(rows, samples):
    total = rows.sum(axis=0)
    ci, skipped = bootstrap(rows, samples)
    return dict(hybrid=total[:2].tolist(), baseline=total[2:].tolist(),
                delta_pp=round(difference(total), 5), ci95_pp=ci, undefined_bootstrap=skipped)


def analyze():
    ids, data = load_data()
    samples = np.random.default_rng(SEED).integers(len(ids), size=(DRAWS, len(ids)))
    results, controls, sensitivity, by_question = {}, {}, {}, {}
    tests = []
    for method in BASELINES:
        arrays = counts(ids, data[HYBRID], data[method])
        controls[method] = estimate(arrays["lexical_answer"], samples)
        results[method] = {}
        by_question[method] = {qid: {name: arrays[name][i].tolist() for name in METRICS}
                               for i, qid in enumerate(ids)}
        for name in METRICS:
            rows = arrays[name]
            result = {**estimate(rows, samples), **exact_swap(rows)}
            results[method][name] = result
            tests.append(result)
        # Post-hoc sensitivity check motivated by the concentration seen in Stage 5.6.
        sensitivity[method] = {}
        for omitted in (("q_061",), ("q_062",), ("q_061", "q_062")):
            keep = [qid not in omitted for qid in ids]
            sensitivity[method]["+".join(omitted)] = {
                name: difference(arrays[name][keep].sum(axis=0)) for name in METRICS}
    for result, adjusted in zip(tests, holm([t["p"] for t in tests])):
        result["p_holm"] = adjusted
        result["reject_at_05"] = adjusted <= .05
    return dict(scope="CV04 Group B", questions=len(ids), draws=DRAWS, seed=SEED,
                holm_family_size=len(tests), comparisons=results,
                lexical_answer_control=controls, sensitivity_excluded_qids=sensitivity), by_question


def main():
    report, rows = analyze()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("summary", report), ("per_question", rows)):
        (OUT / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for baseline, metrics in report["comparisons"].items():
        print("Hybrid minus", baseline, "(pp, 95% bootstrap CI, raw p, Holm p)")
        for metric, r in metrics.items():
            print(metric, r["delta_pp"], r["ci95_pp"], r["p"], r["p_holm"],
                  "active", r["active_questions"], "skipped", r["undefined_bootstrap"])
        print("Lexical control:", report["lexical_answer_control"][baseline])
        print("Excluding q061 and q062:", report["sensitivity_excluded_qids"][baseline]["q_061+q_062"])


if __name__ == "__main__":
    main()
