"""A diverging bar chart of the words that push predictions hardest."""

from __future__ import annotations

from pathlib import Path

from .pipeline import SentimentModel

POSITIVE = "#257de0"  # diverging pair: blue for positive...
NEGATIVE = "#ec4647"  # ...red for negative
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def top_features_chart(model: SentimentModel, path: str | Path, n: int = 12, title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positive, negative = model.top_features(n)
    rows = sorted(positive + negative, key=lambda kv: kv[1])  # most negative at the bottom
    labels = [name for name, _ in rows]
    values = [w for _, w in rows]

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4), dpi=150)
    fig.patch.set_facecolor("white")
    ax.barh(range(len(rows)), values, height=0.72, color=[POSITIVE if v > 0 else NEGATIVE for v in values],
            edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(rows)), labels, fontsize=9, color=TEXT)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("weight (push on the log-odds of positive)", color=MUTED, fontsize=9)
    lim = max(abs(v) for v in values) * 1.1
    ax.set_xlim(-lim, lim)
    # Direct labels instead of a legend: a colored key square, text in the text color.
    y = len(rows) - 0.2
    ax.text(-lim, y, "\u25a0", color=NEGATIVE, fontsize=10, va="bottom")
    ax.annotate("pushes negative", (-lim, y), xytext=(13, 0), textcoords="offset points",
                color=TEXT, fontsize=9, va="bottom")
    ax.text(lim, y, "\u25a0", color=POSITIVE, fontsize=10, va="bottom", ha="right")
    ax.annotate("pushes positive", (lim, y), xytext=(-13, 0), textcoords="offset points",
                color=TEXT, fontsize=9, va="bottom", ha="right")
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=22)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
