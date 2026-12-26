"""Regenerate the paper's vector figures and paired checks from archived answers."""
from pathlib import Path
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))
from src.stage4.evaluate import score_key_fact_lexical

INK, BLUE, TEAL, RUST = "#172b41", "#315889", "#006b65", "#a84721"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def save(fig, name):
    fig.savefig(HERE / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def architecture():
    """Two retrieval routes share one context budget. Dimensions are in points."""
    fig = plt.figure(figsize=(6.28, 1.36))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 452), ylim=(0, 98))
    ax.axis("off")

    def box(x, y, w, h, color, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3",
                                    facecolor=fill, edgecolor=color, lw=.85))

    def text(x, y, value, bold=False, color=INK, size=8.5):
        ax.text(x, y, value, ha="center", va="center", size=size, color=color,
                weight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", color=color,
                                    mutation_scale=9, shrinkA=0, shrinkB=0, lw=1))

    box(1, 31, 63, 36, INK, "#f5f7fa")
    text(32.5, 55, "Question", True)
    text(32.5, 43, "Vietnamese")
    for y, color, fill, title, subtitle in [
        (73, BLUE, "#edf3fa", "TagRAG graph", "Domain summaries"),
        (25, TEAL, "#eaf6f3", "Dense retrieval", "Source passages"),
    ]:
        ax.plot([64, 74, 74], [49, 49, y], color=color, lw=1)
        arrow(74, y, 88, y, color)
        box(89, y-17, 125, 34, color, fill)
        text(164, y+6, title, True, color, 8.8)
        text(164, y-6, subtitle)
        arrow(214, y, 237, y, color)
    # Glyphs distinguish a domain hierarchy from direct passage retrieval.
    for x in (98, 106, 114):
        ax.plot([106, x], [80, 67], lw=1, color=BLUE)
        ax.add_patch(plt.Circle((x, 67), 2.4, color=BLUE))
    ax.add_patch(plt.Circle((106, 80), 3.2, color=BLUE))
    for i, length in enumerate((16, 12, 16, 9)):
        ax.plot([98, 98+length], [32-4*i]*2, color=TEAL, lw=1.5)
    box(238, 3, 117, 92, INK, "white")
    text(296.5, 83, "Hybrid context", True, INK, 9.2)
    text(296.5, 68, "1,200 summary tokens", False, BLUE)
    ax.barh(49, 99*3/8, left=247, height=14, color=BLUE)
    ax.barh(49, 99*5/8, left=247+99*3/8, height=14, color=TEAL)
    text(265.5, 49, "37.5%", True, "white", 7.7)
    text(315, 49, "62.5%", True, "white", 7.7)
    text(296.5, 31, "2,000 passage tokens", False, TEAL)
    text(296.5, 15, "3,200 total target", True)
    arrow(355, 49, 374, 49, INK)
    box(375, 31, 76, 36, INK, "#f5f7fa")
    text(413, 55, "Qwen3-4B", True)
    text(413, 43, "Answer")
    save(fig, "architecture")


def lexical():
    questions = [q for q in rows(ROOT / "data/eval/eval_questions.jsonl") if q["group"] == "B"]
    original = read(OUT / "evaluation/eval_auto_metrics.json")["methods"]
    # Resample whole questions in pairs. All facts of a sampled question stay together.
    counts = np.array([len(q["key_facts"]) for q in questions])
    idx = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    totals = counts[idx].sum(axis=1)
    labels = re.compile(r"\bVPO_0[123]\b", re.I)
    predictions = {}
    for path in (OUT / "inference").glob("*.jsonl"):
        for row in rows(path):
            by_qid = predictions.setdefault(row["method"], {})
            assert row["qid"] not in by_qid
            by_qid[row["qid"]] = row["answer"]
    assert set(original) == set(predictions)
    summary = {}
    for method, answers in predictions.items():
        saved = {r["qid"]: r["key_fact_lex_hits"] for r in original[method]["per_question"]}
        scores = []
        for q in questions:
            a = answers[q["qid"]]
            facts = q["key_facts"]
            pair = [sum(score_key_fact_lexical(clean(f), clean(a))["matched"] for f in facts)
                    for clean in (lambda t: t, lambda t: labels.sub(" ", t))]
            assert pair[0] == saved[q["qid"]], (method, q["qid"])
            scores.append(pair)
        summary[method] = np.array(scores)
        print(method, "original / masked:", summary[method].sum(axis=0))
    for other in ("tagrag_full", "naiverag"):
        delta = summary["tagrag_hybrid"] - summary[other]
        diff = 100 * delta[idx].sum(axis=1) / totals[:, None]
        print("Hybrid minus", other, "pp; 95% percentile intervals, original / masked:",
              np.round(np.percentile(diff, [2.5, 97.5], axis=0), 2))
    votes = rows(OUT / "evaluation/judge_qwen14b_tagrag_hybrid_vs_tagrag_full.jsonl")
    by_id = {v["qid"]: v["combined"]["Overall Winner"]["score_a"] for v in votes}
    assert len(by_id) == len(votes) == 84
    # Compare both evaluations on exactly the same questions, independent of file order.
    direction = np.sign(summary["tagrag_hybrid"][:, 0] - summary["tagrag_full"][:, 0])
    ballots = np.array([by_id[q["qid"]] for q in questions])
    for sign, label in [(1, "more"), (0, "equal"), (-1, "fewer")]:
        group = ballots[direction == sign]
        print("Hybrid", label, "matches; wins / splits / losses:",
              [int((group == score).sum()) for score in (1, .5, 0)])
    return summary


def paired():
    """Show effect sizes and uncertainty from the paired Group B tests."""
    stats = read(OUT / "analysis/significance/summary.json")["comparisons"]
    fig = plt.figure(figsize=(3.02, 1.89))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 217), ylim=(0, 136))
    ax.axis("off")

    def label(x, y, value, align="left", color=INK, bold=False):
        ax.text(x, y, value, size=8.0, ha=align, va="center", color=color,
                weight="bold" if bold else "normal")

    def pos(pp):
        return 111 + pp * .68

    label(1, 129, "Hybrid vs.", bold=True)
    label(111, 129, "95% interval", "center", bold=True)
    label(176, 129, "Δ", "center", bold=True)
    label(204, 129, "p", "center", bold=True)
    ax.plot([0, 217], [122]*2, lw=.8, color=INK)
    keys = [("context", "Context KFR"), ("answer", "Answer KFR"),
            ("retention", "Retention"), ("shared_retention", "Shared retention")]
    for j, (name, key, color) in enumerate([("Full", "tagrag_full", BLUE),
                                           ("NaiveRAG", "naiverag", TEAL)]):
        y = 115 - j*56
        ax.axhspan(y-5, y+5, color="#eef2f5", lw=0)
        label(1, y, name, color=color, bold=True)
        for tick in [-50, 0, 60]:
            x = pos(tick)
            ax.plot([x, x], [y-50, y-5], lw=.75 if not tick else .45,
                    color="#788898" if not tick else "#d5dee6")
            label(x, y, f"{tick:+d}" if tick else "0", "center")
        for i, (metric, title) in enumerate(keys):
            sy = y - 11*(i+1)
            result = stats[key][metric]
            low, high = result["ci95_pp"]
            delta = result["delta_pp"]
            label(1, sy, title)
            ax.plot([pos(low), pos(high)], [sy, sy], color=color, lw=1.2,
                    marker="|", ms=4, mew=.85)
            ax.plot(pos(delta), sy, "o" if not j else "s", color=color, ms=4)
            label(185, sy, f"{delta:+.1f}", "right")
            label(216, sy, f"{result['p']:.4f}".lstrip("0"), "right")
    ax.plot([0, 217], [8]*2, lw=.8, color=INK)
    save(fig, "paired")


def coverage():
    """Partition strict matches by the stage at which they occur."""
    methods = ["tagrag_full", "naiverag", "tagrag_hybrid"]
    data = read(OUT / "analysis/evidence_retention/summary.json")["CV04"]["systems"]
    fig, ax = plt.subplots(figsize=(3.02, 1.48))
    fig.subplots_adjust(left=.24, right=.97, bottom=.2, top=.78)
    segments = [("both", "Both", TEAL), ("context_only", "Context only", "#cddbea"),
                ("answer_only", "Answer only", RUST)]
    for i, method in enumerate(methods):
        r = data[method]["strict"]
        assert r["both"] + r["context_only"] == r["context_hits"]
        assert r["both"] + r["answer_only"] == r["answer_hits"]
        left = 0
        for key, label, color in segments:
            n = r[key]
            ax.barh(i, n, height=.68, left=left, edgecolor="white", linewidth=.55, color=color, label=label if not i else None)
            ax.text(left + n / 2, i, str(n), ha="center", va="center", color=INK if key == "context_only" else "white",
                    size=8.5, weight="bold")
            left += n
    ax.set(yticks=range(3), yticklabels=["Full", "NaiveRAG", "Hybrid"],
           xlim=(0, 27), xticks=range(0, 26, 5))
    ax.legend(loc="lower center", bbox_to_anchor=(.36, 1.03), ncol=3, frameon=False,
              fontsize=7.6, handlelength=.9, columnspacing=.85, handletextpad=.35, borderaxespad=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce2e7", lw=.6)
    save(fig, "coverage")


def preferences():
    # Use the same judge, order correction and comparator in each row.
    fig, ax = plt.subplots(figsize=(3.02, 1.48))
    fig.subplots_adjust(left=.24, right=.94, bottom=.2, top=.78)
    colors = [TEAL, "#dce3eb", RUST]
    for i, (folder, scope, label) in enumerate([
        ("evaluation", None, "CV04"), ("extra", "VPO_04", "VPO 04"), ("extra", "EXT_01", "EXT 01")]):
        votes = rows(OUT / folder / "judge_qwen14b_tagrag_hybrid_vs_tagrag_full.jsonl")
        values = [v["combined"]["Overall Winner"]["score_a"] for v in votes
                  if scope is None or scope == v["scope"]]
        n = len(values)
        assert n == (84 if not i else 8)
        assert set(values) <= {0, .5, 1}
        left = 0
        for k, (score, color, key) in enumerate(zip([1, .5, 0], colors, ["Hybrid", "Split", "Full"])):
            count = values.count(score)
            width = count/n * 100
            ax.barh(2-i, width, left=left, height=.68, edgecolor="white", linewidth=.55, color=color, label=key if not i else None)
            ax.text(left+width/2, 2-i, str(count), va="center", ha="center", size=8.5,
                    color=INK if k == 1 else "white", weight="bold")
            left += width
        print(label, "Hybrid vs Full preference", 100*np.mean(values))
    ax.set(yticks=range(3), yticklabels=["EXT 01", "VPO 04", "CV04"], xticks=[0, 25, 50, 75, 100],
           xticklabels=["0%", "25%", "50%", "75%", "100%"], xlim=(0, 100))
    ax.legend(loc="lower center", bbox_to_anchor=(.37, 1.03), ncol=3, frameon=False,
              columnspacing=.8, handlelength=.9, handletextpad=.35, borderaxespad=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce2e7", lw=.6)
    save(fig, "preferences")


if __name__ == "__main__":
    architecture()
    lexical()
    coverage()
    preferences()
    paired()
