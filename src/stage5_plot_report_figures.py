"""Generate all 4 ACL-ready report figures at true 1:1 print scale (large, crisp 8.5-9.5pt fonts)."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = OUT / "analysis"
DEST.mkdir(parents=True, exist_ok=True)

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
    """Figure 1: True 1:1 print scale (6.30 x 1.56 in) with large 7.8-8.6pt fonts."""
    fig, ax = plt.subplots(figsize=(6.30, 1.56), dpi=300)
    ax.set_xlim(0, 6.30)
    ax.set_ylim(0, 1.56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color=NAVY, lw=1.15):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.06",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h - 0.06, title,
            ha="center", va="top", fontsize=8.4, fontweight="bold",
            color=title_color, family="serif",
        )
        ax.text(
            x + w / 2, y + (h - 0.19) / 2, body,
            ha="center", va="center", fontsize=7.8, color="#111827",
            family="serif", linespacing=1.16,
        )

    def arrow(x1, y1, x2, y2, color=SLATE):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.0,head_width=2.6",
            color=color, linewidth=1.2,
        )
        ax.add_patch(arr)

    # Box 1: Midterm CV04 + Extra
    box(
        0.05, 0.27, 1.32, 1.22,
        "1. Midterm CV04",
        "544 works, 9,557 rows\n+ Dedupl. philology\n-> 746 chunks\n+ VPO_04 (91)\n+ EXT_01 (59)",
        NAVY_BG, NAVY, NAVY,
    )

    # Box 2a: TagRAG DAG
    box(
        1.56, 0.77, 1.44, 0.72,
        "2. TagRAG DAG",
        "Qwen3-4B: Vo, Vd, Ed\nCycle block (90)\nv1->v4: 96.5% reuse",
        TEAL_BG, TEAL, TEAL,
    )

    # Box 2b: Offline OCR Audit
    box(
        1.56, 0.27, 1.44, 0.39,
        "OCR Merge Audit",
        "Blocks 7/178; fixes 55",
        ORANGE_BG, ORANGE, ORANGE, lw=1.05,
    )

    # Box 3a: Domain Path
    box(
        3.20, 0.92, 1.46, 0.57,
        "3a. Domain (<=1.2k)",
        "Top-3 summaries +\nDAG ancestor chain",
        TEAL_BG, TEAL, TEAL,
    )

    # Box 3b: Dense Span Path
    box(
        3.20, 0.27, 1.46, 0.55,
        "3b. Spans (<=2.0k)",
        "Top-3 BGE-M3 chunks\n(73/99 ctx recall)",
        ORANGE_BG, ORANGE, ORANGE,
    )

    # Box 4: Gen & Eval
    box(
        4.86, 0.27, 1.39, 1.22,
        "4. Gen & Eval",
        "Hybrid (<=3.2k tok)\nQwen3-4B (<=768)\nL1: R-L, BERT, KFR\nL2: Swapped Judges\n(Qwen14B, Aya8B)",
        NAVY_BG, NAVY, NAVY,
    )

    # Arrows
    arrow(1.40, 1.12, 1.53, 1.12, NAVY)
    arrow(2.28, 0.74, 2.28, 0.69, ORANGE)
    arrow(3.03, 1.18, 3.17, 1.18, TEAL)
    arrow(4.69, 1.19, 4.83, 1.02, TEAL)
    arrow(4.69, 0.54, 4.83, 0.72, ORANGE)

    # Clean bottom channel for dense chunks
    cy = 0.13
    ax.plot([0.71, 0.71, 3.93], [0.24, cy, cy], color=ORANGE, linewidth=1.2)
    arrow(3.93, cy, 3.93, 0.24, ORANGE)
    ax.text(
        2.32, 0.005, "Direct BGE-M3 dense chunk path (zero graph rebuild)",
        ha="center", va="bottom", fontsize=7.6, style="italic",
        color=ORANGE, family="serif",
    )

    fig.subplots_adjust(left=0.002, right=0.998, top=0.995, bottom=0.01)
    fig.savefig(DEST / "pipeline_arch.png", dpi=300)
    plt.close(fig)


def make_judge_scores_chart() -> None:
    """Figure 2: Single-column 1:1 print scale (3.15 x 1.95 in) -> rendered at 1.0\\columnwidth."""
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


def make_extra_scaling_chart() -> None:
    """Figure 3: True 1:1 print scale (6.20 x 1.85 in) -> rendered at 0.98\\textwidth."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.20, 1.66), dpi=300, layout="constrained")

    # Panel A: Incremental Domain Reuse Rate & Total Domain Nodes (v1 -> v4)
    rounds = ["v1\n(+01)", "v2\n(+02)", "v3\n(+03)", "v4\n(+04)"]
    vd_nodes = [543, 1942, 4675, 5209]
    reuse_x = [1, 2, 3]
    reuse_pct = [83.61, 86.20, 96.53]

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
        ax1b.text(xi, yi + 2.1, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)
    ax1.set_title("(a) Incremental DAG Growth & Reuse (v1->v4)", fontsize=8.8, fontweight="bold", color=NAVY, pad=4)

    # Panel B: Clean vs Noisy Prose — TagRAG-Hybrid Judge Win-Rate (Qwen2.5-14B)
    scopes = [
        "VPO_04 vs Full",
        "VPO_04 vs Naive",
        "VPO_02 vs Light",
        "EXT_01 vs Full",
        "VPO_03 vs Full",
    ]
    vals = [62.5, 56.3, 69.0, 43.8, 9.5]
    colors = [TEAL, TEAL, TEAL, SLATE, ORANGE]
    y = np.arange(len(scopes))

    hb = ax2.barh(y, vals, height=0.58, color=colors)
    ax2.axvline(50, color="#64748B", linestyle="--", linewidth=1.0)
    ax2.set_yticks(y, scopes, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 88)
    ax2.set_xlabel("Qwen2.5-14B Win-Rate (%)", fontsize=8.3)
    ax2.tick_params(axis="x", labelsize=7.8)
    for b, v in zip(hb, vals):
        ax2.text(v + 1.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#111827")
    ax2.set_title("(b) Hybrid Win-Rate: Clean vs. Noisy Text", fontsize=8.8, fontweight="bold", color=NAVY, pad=4)

    fig.savefig(DEST / "extra_scaling.png", dpi=300)
    plt.close(fig)


def make_coverage_cost_chart() -> None:
    """Figure 4: True 1:1 print scale (6.20 x 2.02 in) -> rendered at 0.98\\textwidth."""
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
    make_pipeline_diagram()
    make_judge_scores_chart()
    make_extra_scaling_chart()
    make_coverage_cost_chart()
    print("Regenerated all 4 true-scale ACL figures in", DEST)
