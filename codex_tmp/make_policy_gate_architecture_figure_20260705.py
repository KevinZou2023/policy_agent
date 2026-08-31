from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patches


OUT = Path(r"E:\aaai27\AuthorKit27\Figures\policy_gate_architecture.pdf")


INK = "#111827"
TEXT = "#374151"
MUTED = "#6b7280"
LINE = "#374151"
PANEL = "#f8fafc"
BOX = "#ffffff"
BLUE = "#e8f1ff"
BLUE_EDGE = "#1d4ed8"
GREEN = "#ecfdf5"
GREEN_EDGE = "#047857"
RED = "#fef2f2"
RED_EDGE = "#b91c1c"
ORANGE = "#fff7ed"
ORANGE_EDGE = "#c2410c"


def panel(ax, x, y, w, h, label):
    ax.add_patch(
        patches.Rectangle(
            (x, y),
            w,
            h,
            linewidth=0.9,
            edgecolor="#d1d5db",
            facecolor=PANEL,
        )
    )
    ax.text(
        x + 0.015,
        y + h - 0.045,
        label,
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=MUTED,
    )


def box(ax, x, y, w, h, title, note="", fc=BOX, ec="#9ca3af", lw=1.0):
    ax.add_patch(
        patches.Rectangle(
            (x, y),
            w,
            h,
            linewidth=lw,
            edgecolor=ec,
            facecolor=fc,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.62,
        title,
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=INK,
    )
    if note:
        ax.text(
            x + w / 2,
            y + h * 0.30,
            note,
            ha="center",
            va="center",
            fontsize=6.8,
            color=MUTED,
        )


def arrow(ax, x1, y1, x2, y2, lw=1.05):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=lw,
            color=LINE,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def rule(ax, x, y, text, color=TEXT):
    ax.text(
        x,
        y,
        text,
        ha="left",
        va="center",
        fontsize=7.3,
        color=color,
    )


def main():
    fig, ax = plt.subplots(figsize=(10.4, 2.28))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Three high-level blocks.  The figure caption carries the title, so the
    # diagram itself stays compact and paper-like.
    panel(ax, 0.018, 0.19, 0.275, 0.68, "1. Semantic policy signal")
    panel(ax, 0.322, 0.19, 0.365, 0.68, "2. Parameterized policy gate")
    panel(ax, 0.716, 0.19, 0.266, 0.68, "3. Long-only execution")

    y = 0.50
    h = 0.18

    # Semantic signal.
    box(ax, 0.045, y, 0.095, h, "Policy", "PIT docs")
    box(ax, 0.170, y, 0.095, h, "LLM judge", "dir., strength", fc=BLUE, ec=BLUE_EDGE)
    arrow(ax, 0.140, y + h / 2, 0.170, y + h / 2)

    # Parameterized gate.
    box(ax, 0.345, y, 0.085, h, "Novelty", "not priced", fc=ORANGE, ec=ORANGE_EDGE)
    box(ax, 0.455, y, 0.085, h, "Market", "rev7", fc=ORANGE, ec=ORANGE_EDGE)
    box(ax, 0.565, y, 0.095, h, "Memory", r"$c_t$", fc=GREEN, ec=GREEN_EDGE, lw=1.15)
    arrow(ax, 0.430, y + h / 2, 0.455, y + h / 2)
    arrow(ax, 0.540, y + h / 2, 0.565, y + h / 2)

    # Execution.
    box(ax, 0.740, y, 0.095, h, "Risk-off", "neg. -> cash", fc=RED, ec=RED_EDGE)
    box(ax, 0.865, y, 0.085, h, "Target", r"$w_t$", fc=BOX, ec="#6b7280")
    arrow(ax, 0.835, y + h / 2, 0.865, y + h / 2)

    # Cross-panel arrows.
    arrow(ax, 0.265, y + h / 2, 0.345, y + h / 2)
    arrow(ax, 0.660, y + h / 2, 0.740, y + h / 2)

    # Readable rules; no tiny explanatory sentence rows.
    rule(ax, 0.045, 0.355, r"$s_t =$ direction $\times$ intensity")
    rule(ax, 0.345, 0.355, r"$a_t=s_t$ only if novel and tradable")
    rule(ax, 0.565, 0.355, r"$c_t=\mathrm{clip}(\lambda c_{t-1}+a_t,\ \mathrm{cap})$", color=GREEN_EDGE)
    rule(ax, 0.740, 0.355, r"$w_t=\mathrm{clip}(b_t+c_t,\ 0,\ 1)$")
    rule(ax, 0.740, 0.265, r"negative signal $\rightarrow$ cash window", color=RED_EDGE)

    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
