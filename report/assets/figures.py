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
sys.path.insert(0, str(ROOT / "src"))
from stage4_evaluate import score_key_fact_lexical

INK, BLUE, TEAL, RUST = "#172d44", "#2a5682", "#006861", "#9b4119"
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
    fig = plt.figure(figsize=(6.28, 1.46))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 450), ylim=(0, 105))
    ax.axis("off")

    def box(x, y, w, h, title, detail, color=BLUE, fill="#edf3f9"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4",
                                    facecolor=fill, edgecolor=color, lw=.9))
        ax.text(x+w/2, y+h/2+6, title, ha="center", va="center", size=9, weight="bold", color=color)
        ax.text(x+w/2, y+h/2-6, detail, ha="center", va="center", size=8.6)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", color=INK, mutation_scale=10,
                                    shrinkA=0, shrinkB=0, lw=1.1))
    box(1, 34, 72, 37, "Question", "Vietnamese")
    box(99, 59, 129, 38, "TagRAG graph", "Target summaries")
    box(99, 8, 129, 38, "Dense index", "Ranked source passages", TEAL, "#e4f5f1")
    box(258, 25, 91, 55, "Hybrid", "Pack context", RUST, "#fff2e9")
    box(369, 34, 80, 37, "Qwen3-4B", "Answer")
    for y, end in [(78, 67), (27, 38)]:
        ax.plot([73, 85, 85], [52.5, 52.5, y], lw=1.1, color=INK)
        arrow((85, y), (98, y))
        arrow((228, y), (257, end))
    arrow((349, 52.5), (368, 52.5))
    ax.text(303, 91, "1,200 tokens", ha="center", color=BLUE, weight="bold")
    ax.text(303, 8, "2,000 tokens", ha="center", color=TEAL, weight="bold")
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


def coverage():
    """Partition strict matches by the stage at which they occur."""
    methods = ["tagrag_full", "naiverag", "tagrag_hybrid"]
    data = read(OUT / "analysis/evidence_retention/summary.json")["CV04"]["systems"]
    fig, ax = plt.subplots(figsize=(3.02, 1.63))
    fig.subplots_adjust(left=.26, right=.96, bottom=.2, top=.76)
    segments = [("both", "Both", TEAL), ("context_only", "Context only", BLUE),
                ("answer_only", "Answer only", RUST)]
    for i, method in enumerate(methods):
        r = data[method]["strict"]
        assert r["both"] + r["context_only"] == r["context_hits"]
        assert r["both"] + r["answer_only"] == r["answer_hits"]
        left = 0
        for key, label, color in segments:
            n = r[key]
            ax.barh(i, n, height=.72, left=left, color=color, label=label if not i else None)
            ax.text(left + n / 2, i, str(n), ha="center", va="center", color="white",
                    size=8.5, weight="bold")
            left += n
    ax.set(yticks=range(3), yticklabels=["Full", "NaiveRAG", "Hybrid"],
           xlim=(0, 27), xticks=range(0, 26, 5))
    ax.legend(loc="lower center", bbox_to_anchor=(.34, 1.01), ncol=3, frameon=False,
              fontsize=7.6, handlelength=.9, columnspacing=.85, handletextpad=.35, borderaxespad=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce2e7", lw=.6)
    save(fig, "coverage")


def preferences():
    # Use the same judge, order correction and comparator in each row.
    fig, ax = plt.subplots(figsize=(3.02, 1.63))
    fig.subplots_adjust(left=.26, right=.92, bottom=.2, top=.76)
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
            ax.barh(2-i, width, left=left, height=.74, color=color, label=key if not i else None)
            ax.text(left+width/2, 2-i, str(count), va="center", ha="center", size=8.5,
                    color=INK if k == 1 else "white", weight="bold")
            left += width
        print(label, "Hybrid vs Full preference", 100*np.mean(values))
    ax.set(yticks=range(3), yticklabels=["EXT 01", "VPO 04", "CV04"], xticks=[0, 50, 100],
           xticklabels=["0%", "50%", "100%"], xlim=(0, 100))
    ax.legend(loc="lower center", bbox_to_anchor=(.35, 1), ncol=3, frameon=False,
              columnspacing=.8, handlelength=.9, handletextpad=.35, borderaxespad=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "preferences")


if __name__ == "__main__":
    architecture()
    lexical()
    coverage()
    preferences()
