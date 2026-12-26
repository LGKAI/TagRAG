"""Render the four PNG charts in outputs/analysis. The paper uses report/assets/figures.py."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
DEST = OUT / "analysis"

NAVY = "#1B365D"
TEAL = "#007A78"
ORANGE = "#C26D27"
SLATE = "#4A607A"
TEAL_BG = "#E8F4F4"
ORANGE_BG = "#FDF3EA"
NAVY_BG = "#EAF0F7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(6.30, 1.56), dpi=300)
    ax.set_xlim(0, 6.30)
    ax.set_ylim(0, 1.56)
    ax.axis("off")

    pad = 0.025

    def box(x, y, w, h, title, body, fc, ec, title_color=NAVY, lw=1.15):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad={pad},rounding_size=0.055",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h - 0.045, title,
            ha="center", va="top", fontsize=8.3, fontweight="bold",
            color=title_color, family="serif",
        )
        ax.text(
            x + w / 2, y + (h - 0.18) / 2, body,
            ha="center", va="center", fontsize=7.6, color="#111827",
            family="serif", linespacing=1.15,
        )

    def arrow(x1, y1, x2, y2, color=SLATE):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=3.4,head_width=1.8",
            color=color, linewidth=1.35,
            shrinkA=0, shrinkB=0,
        )
        ax.add_patch(arr)

    # Box 1: Midterm CV04 + Extra (x: 0.05..1.33, visual: 0.025..1.355)
    box(
        0.05, 0.28, 1.28, 1.21,
        "1. Midterm CV04",
        "544 works, 9,557 rows\n+ Dedupl. philology\n-> 746 chunks\n+ VPO_04 (91)\n+ EXT_01 (59)",
        NAVY_BG, NAVY, NAVY,
    )

    # Box 2a: TagRAG DAG (x: 1.65..3.00, visual: 1.625..3.025)
    box(
        1.65, 0.82, 1.35, 0.67,
        "2. TagRAG DAG",
        "Qwen3-4B: Vo, Vd, Ed\nCycle block (90)\nv1->v4: 96.5% reuse",
        TEAL_BG, TEAL, TEAL,
    )

    # Box 2b: Offline OCR audit
    box(
        1.65, 0.28, 1.35, 0.33,
        "OCR Merge Audit",
        "Blocks 7/178; fixes 55",
        ORANGE_BG, ORANGE, ORANGE, lw=1.05,
    )

    # Box 3a: Domain Path (x: 3.32..4.67, visual: 3.295..4.695)
    box(
        3.32, 0.94, 1.35, 0.55,
        "3a. Domain (<=1.2k)",
        "Top-3 summaries +\nDAG ancestor chain",
        TEAL_BG, TEAL, TEAL,
    )

    # Box 3b: Dense Span Path
    box(
        3.32, 0.28, 1.35, 0.55,
        "3b. Spans (<=2.0k)",
        "Top-3 BGE-M3 chunks\n(73/99 ctx recall)",
        ORANGE_BG, ORANGE, ORANGE,
    )

    # Box 4: Gen & Eval (x: 4.99..6.25, visual: 4.965..6.275)
    box(
        4.99, 0.28, 1.26, 1.21,
        "4. Gen & Eval",
        "Hybrid (<=3.2k tok)\nQwen3-4B (<=768)\nL1: R-L, BERT, KFR\nL2: Swapped Judges\n(Qwen14B, Aya8B)",
        NAVY_BG, NAVY, NAVY,
    )

    # Arrow lengths (~0.25 in horizontal, 0.15 in vertical)
    arrow(1.36, 1.15, 1.62, 1.15, NAVY)
    arrow(2.325, 0.79, 2.325, 0.64, ORANGE)
    arrow(3.03, 1.21, 3.29, 1.21, TEAL)
    arrow(4.70, 1.21, 4.96, 1.03, TEAL)
    arrow(4.70, 0.56, 4.96, 0.74, ORANGE)

    # Route passage edges under the graph
    cy = 0.12
    ax.plot([0.69, 0.69, 3.995], [0.255, cy, cy], color=ORANGE, linewidth=1.35)
    arrow(3.995, cy, 3.995, 0.25, ORANGE)
    ax.text(
        2.34, 0.005, "Direct BGE-M3 dense chunk path (zero graph rebuild)",
        ha="center", va="bottom", fontsize=7.5, style="italic",
        color=ORANGE, family="serif",
    )

    fig.subplots_adjust(left=0.002, right=0.998, top=0.995, bottom=0.01)
    fig.savefig(DEST / "pipeline_arch.png", dpi=300)
    plt.close(fig)


def make_judge_scores_chart() -> None:
    quant = json.loads((DEST / "quantitative.json").read_text(encoding="utf-8"))
    pairs_data = quant["pairs"]
    order = [
        ("tagrag_full_vs_zeroshot", "Full vs Zero-shot"),
        ("tagrag_full_vs_naiverag", "Full vs NaiveRAG"),
        ("tagrag_full_vs_wo_chain", "Full vs w/o Chain"),
        ("tagrag_full_vs_wo_fusion", "Full vs w/o Fusion"),
        ("tagrag_v2_vs_v1", "v2 vs v1"),
        ("tagrag_full_vs_v2", "Full vs v2"),
        ("tagrag_full_vs_lightrag", "Full vs LightRAG"),
    ]

    fig, ax = plt.subplots(figsize=(3.20, 1.72), dpi=300, layout="constrained")
    ax.axvline(50, color="#64748B", linestyle="--", linewidth=1.0)
    for i, (pid, label) in enumerate(order):
        row = pairs_data[pid]["all"]
        q = row["qwen14b"]["score"]
        a = row["aya8b"]["score"]
        p = row["pooled"]["score"]
        ax.plot([q, a], [i, i], color="#B8C7D6", linewidth=2.6, zorder=2)
        ax.scatter(q, i, color=TEAL, marker="o", s=24, label="Qwen14B" if i == 0 else None, zorder=3)
        ax.scatter(a, i, color=ORANGE, marker="s", s=24, label="Aya8B" if i == 0 else None, zorder=3)
        ax.scatter(p, i, color=NAVY, marker="D", s=26, label="Mean" if i == 0 else None, zorder=4)
        ax.text(78.5, i, f"{p:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=NAVY)

    ax.set_yticks(range(len(order)), [lbl for _, lbl in order], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(38, 93)
    ax.set_xticks([40, 50, 60, 70])
    ax.tick_params(axis="x", labelsize=8.0)
    ax.set_xlabel("Preference P (%) · 84 Qs · splits = 1/2", fontsize=8.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.0), ncol=3, frameon=False, fontsize=7.8, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(DEST / "judge_scores.png", dpi=300)
    plt.close(fig)


def hybrid_preference(scope: str, opponent: str) -> float:
    """Score an order split as half a point, consistently with Stage 4."""
    folder = "extra" if scope in {"VPO_04", "EXT_01"} else "evaluation"
    path = OUT / folder / f"judge_qwen14b_tagrag_hybrid_vs_{opponent}.jsonl"
    rows = [r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            if r["scope"] == scope]
    if not rows or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate ballots for {scope} in {path}")
    return 100 * sum(r["combined"]["Overall Winner"]["score_a"] for r in rows) / len(rows)


def make_extra_scaling_chart() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.20, 1.66), dpi=300, layout="constrained")

    # Panel A: Incremental Domain Reuse Rate & Total Domain Nodes (v1 -> v4)
    rounds = ["v1\n(+01)", "v2\n(+02)", "v3\n(+03)", "v4\n(+04)"]
    builds = json.loads((OUT / "graph/tagrag_build_metrics.json").read_text(encoding="utf-8"))["rounds"]
    builds.append(json.loads((OUT / "extra/extra_build_metrics.json").read_text(encoding="utf-8"))["VPO_04"])
    vd_nodes = [r["graph_counts"]["Vd"] for r in builds]
    reuse_x = range(1, len(builds))
    reuse_pct = [100 * r["fusion_counts"]["unchanged_domains_skipped"] / previous
                 for r, previous in zip(builds[1:], vd_nodes)]

    x = np.arange(len(rounds))
    bars = ax1.bar(x, [v / 1000.0 for v in vd_nodes], width=0.52, color="#D8E1EB", edgecolor=NAVY, linewidth=0.85)
    ax1.set_xticks(x, rounds, fontsize=8.0)
    ax1.set_ylabel("Domains |Vd| (x1k)", color=NAVY, fontsize=8.3)
    ax1.set_ylim(0, 6.8)
    ax1.tick_params(axis="y", labelcolor=NAVY, labelsize=7.8)
    for i, (b, v) in enumerate(zip(bars, vd_nodes)):
        if i == 0:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"{v:,}", ha="center", va="bottom", fontsize=7.6, color=NAVY)
        else:
            ax1.text(b.get_x() + b.get_width() / 2, 0.28, f"{v:,}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(reuse_x, reuse_pct, color=TEAL, marker="o", linewidth=2.0, markersize=5.2)
    ax1b.set_ylabel("Reuse (%)", color=TEAL, fontsize=8.3)
    ax1b.set_ylim(74, 107)
    ax1b.tick_params(axis="y", labelcolor=TEAL, labelsize=7.8)
    for xi, yi in zip(reuse_x, reuse_pct):
        ax1b.text(xi, yi + (4.7 if xi == 3 else 2.7), f"{yi:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)
    ax1.set_title("(a) Graph size and domain reuse", fontsize=8.8, fontweight="bold", color=NAVY, pad=4)

    comparisons = [
        ("VPO_04", "tagrag_full", "Full"),
        ("VPO_04", "naiverag", "Naive"),
        ("VPO_02", "lightrag", "Light"),
        ("EXT_01", "tagrag_full", "Full"),
        ("VPO_03", "tagrag_full", "Full"),
    ]
    scopes = [f"{scope} vs {label}" for scope, _, label in comparisons]
    vals = [hybrid_preference(scope, opponent) for scope, opponent, _ in comparisons]
    colors = [TEAL, TEAL, TEAL, SLATE, ORANGE]
    y = np.arange(len(scopes))

    hb = ax2.barh(y, vals, height=0.58, color=colors)
    ax2.axvline(50, color="#64748B", linestyle="--", linewidth=1.0)
    ax2.set_yticks(y, scopes, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Qwen2.5 score (%)", fontsize=8.3)
    ax2.tick_params(axis="x", labelsize=7.8)
    for b, v in zip(hb, vals):
        label = f"{v:.2f}".rstrip("0").rstrip(".")
        ax2.text(v + 1.8, b.get_y() + b.get_height() / 2, label + "%", va="center",
                 ha="left", fontsize=8.0, fontweight="bold", color="#111827",
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
    ax2.set_title("(b) Hybrid preference by corpus", fontsize=8.8, fontweight="bold", color=NAVY, pad=4)

    fig.savefig(DEST / "extra_scaling.png", dpi=300)
    plt.close(fig)


def make_coverage_cost_chart() -> None:
    auto = json.loads((OUT / "evaluation" / "eval_auto_metrics.json").read_text(encoding="utf-8"))["methods"]
    costs = json.loads((OUT / "efficiency" / "efficiency_comparison.json").read_text(encoding="utf-8"))["methods"]
    hyb_stats = json.loads((OUT / "inference" / "tagrag_hybrid_stats.json").read_text(encoding="utf-8"))

    order = [
        ("tagrag_hybrid", "Hybrid", ORANGE),
        ("tagrag_full", "Full", TEAL),
        ("naiverag", "NaiveRAG", NAVY),
        ("lightrag", "LightRAG", NAVY),
        ("zeroshot", "Zero-shot", NAVY),
        ("tagrag_wo_chain", "w/o Chain", NAVY),
        ("tagrag_wo_fusion", "w/o Fusion", NAVY),
        ("tagrag_v1", "v1", NAVY),
        ("tagrag_v2", "v2", NAVY),
    ]

    labels = [lbl for _, lbl, _ in order]
    colors = [c for _, _, c in order]
    hits = [auto[k]["key_fact_lexical_hits"] for k, _, _ in order]
    idx_h = [
        (costs["tagrag_full"]["index_elapsed_sec"] + costs["naiverag"]["index_elapsed_sec"]) / 3600.0
        if k == "tagrag_hybrid" else costs[k]["index_elapsed_sec"] / 3600.0
        for k, _, _ in order
    ]
    wall_s = [
        float(hyb_stats["wall_elapsed_sec"])
        if k == "tagrag_hybrid" else float(costs[k]["query_wall_elapsed_sec"])
        for k, _, _ in order
    ]

    fig, axes = plt.subplots(1, 3, figsize=(6.20, 1.82), dpi=300, sharey=True, layout="constrained")
    specs = [
        ("Lexical Hits (/99)", hits, "%.0f", 76),
        ("Index Build Time (h)", idx_h, "%.2f", 14.8),
        ("Query Wall-Time (84q, s)", wall_s, "%.0f", 4450),
    ]
    for ax, (title, vals, fmt, xmax) in zip(axes, specs):
        bars = ax.barh(labels, vals, color=colors, height=0.62)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=NAVY, pad=4)
        ax.tick_params(axis="both", labelsize=8.0)
        for b, v in zip(bars, vals):
            txt = "0" if v == 0 else (f"{v:.2f}" if fmt == "%.2f" and v < 10 else (f"{v:.1f}" if fmt == "%.2f" else fmt % v))
            ax.text(v + xmax * 0.025, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", fontsize=7.8, color="#111827")
    axes[0].invert_yaxis()
    fig.savefig(DEST / "coverage_cost.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    make_pipeline_diagram()
    make_judge_scores_chart()
    make_extra_scaling_chart()
    make_coverage_cost_chart()
    print("Saved analysis charts to", DEST)
