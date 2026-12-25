"""Generate publication-grade architecture diagram and Stage 5 scaling/transfer chart for the ACL report."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs" / "analysis"
DEST.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#007A78"
ORANGE = "#C26D27"
SLATE = "#4A607A"
TEAL_BG = "#E8F4F4"
ORANGE_BG = "#FDF3EA"
NAVY_BG = "#EAF0F7"


def make_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(10.4, 2.55), dpi=300)
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 2.55)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color=NAVY, lw=1.25):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h - 0.14, title,
            ha="center", va="top", fontsize=8.4, fontweight="bold",
            color=title_color, family="serif",
        )
        ax.text(
            x + w / 2, y + (h - 0.28) / 2, body,
            ha="center", va="center", fontsize=7.1, color="#1E293B",
            family="serif", linespacing=1.28,
        )

    def arrow(x1, y1, x2, y2, color=SLATE):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=color, linewidth=1.3,
        )
        ax.add_patch(arr)

    # Box 1: CV04 Dual-Layer Corpus
    box(
        0.10, 0.42, 2.02, 1.98,
        "1. Midterm CV04 + Extra",
        "544 works, 9,557 parallel rows\n(12,199 scan edits, 0 drift)\n+ Deduplicated philology\n-> 129 docs / 746 chunks\n+ VPO_04 (91) & EXT_01 (59)",
        NAVY_BG, NAVY, NAVY,
    )

    # Box 2a: Incremental TagRAG DAG
    box(
        2.48, 1.18, 2.34, 1.22,
        "2. Incremental TagRAG DAG",
        "Qwen3-4B: Object tags (Vo) &\nDomain chains (Vd, Ed; depth 3)\nStrict cycle check (90 blocked)\nv1->v4: 96.5% domain reuse",
        TEAL_BG, TEAL, TEAL,
    )

    # Box 2b: Offline Context-Gated OCR Audit (clear vertical gap above bottom route)
    box(
        2.48, 0.42, 2.34, 0.56,
        "Context-Gated OCR Audit",
        "Blocks 7/178 entity collisions;\nreverses 55/171 clean->typo rules",
        ORANGE_BG, ORANGE, ORANGE, lw=1.1,
    )

    # Box 3a: Domain-Chain Path
    box(
        5.18, 1.44, 2.34, 0.96,
        "3a. Domain-Chain Path (<=1.2k)",
        "BGE-M3 top-3 domain summaries\n+ ancestor/child DAG expansion\n(global cross-book synthesis)",
        TEAL_BG, TEAL, TEAL,
    )

    # Box 3b: Dense Span Path
    box(
        5.18, 0.42, 2.34, 0.88,
        "3b. Dense Span Path (<=2.0k)",
        "BGE-M3 top-3 verbatim chunks\n(preserves exact names, dates,\nmetaphors -> 73/99 ctx recall)",
        ORANGE_BG, ORANGE, ORANGE,
    )

    # Box 4: Fixed 4B Generation & 2-Layer Eval
    box(
        7.88, 0.42, 2.42, 1.98,
        "4. Fixed 4B Gen & 2-Layer Eval",
        "TagRAG-Hybrid (<=3,200 tok)\nFixed Qwen3-4B (<=768 tok)\nLayer 1: ROUGE-L, BERTScore,\nBGE-Cos, Lexical & Sem. KFR\nLayer 2: Swapped Qwen14B/Aya8B",
        NAVY_BG, NAVY, NAVY,
    )

    # Clean non-crossing arrows
    arrow(2.17, 1.78, 2.43, 1.78, NAVY)
    arrow(3.65, 1.13, 3.65, 1.03, ORANGE)
    arrow(4.87, 1.88, 5.13, 1.88, TEAL)
    arrow(7.57, 1.88, 7.83, 1.62, TEAL)
    arrow(7.57, 0.86, 7.83, 1.10, ORANGE)

    # Clean orthogonal bottom routing channel from Box 1 to Box 3b (zero crossing!)
    channel_y = 0.16
    ax.plot([1.11, 1.11, 6.35], [0.37, channel_y, channel_y], color=ORANGE, linewidth=1.3)
    arrow(6.35, channel_y, 6.35, 0.37, ORANGE)
    ax.text(
        3.65, 0.03, "Direct dense chunk index (BGE-M3, zero graph rebuild)",
        ha="center", va="bottom", fontsize=6.9, style="italic",
        color=ORANGE, family="serif",
    )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.02)
    fig.savefig(DEST / "pipeline_arch.png", dpi=300)
    plt.close(fig)


def make_extra_scaling_chart() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.45), dpi=300, layout="constrained")

    # Panel A: Incremental Domain Reuse Rate & Total Domain Nodes (v1 -> v4)
    rounds = ["v1\n(+01)", "v2\n(+02)", "v3\n(+03)", "v4\n(+04)"]
    vd_nodes = [543, 1942, 4675, 5209]
    reuse_x = [1, 2, 3]
    reuse_pct = [83.61, 86.20, 96.53]

    x = np.arange(len(rounds))
    bars = ax1.bar(x, [v / 1000.0 for v in vd_nodes], width=0.52, color="#D8E1EB", edgecolor=NAVY, linewidth=0.8)
    ax1.set_xticks(x, rounds, fontsize=7.8)
    ax1.set_ylabel("Domain Nodes |Vd| (x1k)", color=NAVY, fontsize=7.8)
    ax1.set_ylim(0, 6.4)
    ax1.tick_params(axis="y", labelcolor=NAVY, labelsize=7.3)
    for i, (b, v) in enumerate(zip(bars, vd_nodes)):
        if i == 0:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.16, f"{v:,}", ha="center", va="bottom", fontsize=7.0, color=NAVY)
        else:
            ax1.text(b.get_x() + b.get_width() / 2, 0.25, f"{v:,}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(reuse_x, reuse_pct, color=TEAL, marker="o", linewidth=2.0, markersize=5.5)
    ax1b.set_ylabel("Domain Reuse (%)", color=TEAL, fontsize=7.8)
    ax1b.set_ylim(74, 104)
    ax1b.tick_params(axis="y", labelcolor=TEAL, labelsize=7.3)
    for xi, yi in zip(reuse_x, reuse_pct):
        ax1b.text(xi, yi + 1.6, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=TEAL)
    ax1.set_title("(a) Incremental DAG Growth & Reuse (v1->v4)", fontsize=8.5, fontweight="bold", color=NAVY, pad=5)

    # Panel B: Clean vs Noisy Prose — TagRAG-Hybrid Judge Win-Rate (Qwen2.5-14B)
    scopes = [
        "VPO_04 (clean)\nvs. Full",
        "VPO_04 (clean)\nvs. Naive",
        "VPO_02 (clean)\nvs. LightRAG",
        "EXT_01 (AI)\nvs. Full",
        "VPO_03 (noisy)\nvs. Full",
    ]
    vals = [62.5, 56.3, 69.0, 43.8, 9.5]
    colors = [TEAL, TEAL, TEAL, SLATE, ORANGE]
    y = np.arange(len(scopes))

    hb = ax2.barh(y, vals, height=0.58, color=colors)
    ax2.axvline(50, color="#64748B", linestyle="--", linewidth=1.0)
    ax2.set_yticks(y, scopes, fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 86)
    ax2.set_xlabel("Qwen2.5-14B Win-Rate (%)", fontsize=7.8)
    ax2.tick_params(axis="x", labelsize=7.3)
    for b, v in zip(hb, vals):
        ax2.text(v + 1.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) TagRAG-Hybrid: Clean vs. Noisy Text", fontsize=8.5, fontweight="bold", color=NAVY, pad=5)

    fig.savefig(DEST / "extra_scaling.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_pipeline_diagram()
    make_extra_scaling_chart()
    print("Saved pipeline_arch.png and extra_scaling.png to", DEST)
