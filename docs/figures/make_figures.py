"""Regenerate the README charts: python docs/figures/make_figures.py"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "src"))

from spotbot.prepared import load_prepared_splits

HUMAN, AI = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DOMAINS = {
    "reddit_eli5": "Reddit ELI5",
    "finance": "Finance",
    "open_qa": "Open Q&A",
    "medicine": "Medicine",
    "wiki_csai": "Wikipedia CS",
}

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def finish(fig, ax, title, filename):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              borderaxespad=0.2, handlelength=1, handleheight=1)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200, facecolor="white")
    plt.close(fig)


def answer_length(df):
    words = df["text"].str.split().str.len()
    bins = np.arange(0, 621, 20)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, name, color in [(0, "Human", HUMAN), (1, "AI (ChatGPT)", AI)]:
        values = words[df["label"] == label]
        share = np.histogram(values, bins=bins)[0] / len(values) * 100
        ax.stairs(share, bins, color=color, linewidth=2, label=name)
        ax.stairs(share, bins, color=color, alpha=0.1, fill=True)
    top = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, top)
    for label, name, color, side in [(0, "Human", HUMAN, "right"), (1, "AI", AI, "left")]:
        median = words[df["label"] == label].median()
        ax.axvline(median, color=color, linewidth=1.5, linestyle="--")
        offset = -6 if side == "right" else 6
        ax.text(median + offset, top * 0.97, f"{name} median\n{median:g} words",
                ha=side, va="top", fontsize=10)
    over = [(words[df["label"] == label] > bins[-1]).mean() * 100 for label in (0, 1)]
    ax.text(1, 0.5, f"Not shown, over {bins[-1]} words:\n{over[0]:.1f}% of human answers\n"
            f"{'under 0.1' if over[1] < 0.1 else format(over[1], '.1f')}% of AI answers", transform=ax.transAxes, ha="right",
            fontsize=9, color=MUTED)
    ax.set_xlim(0, bins[-1])
    ax.set_xlabel("Words per answer")
    ax.set_ylabel("% of that class's answers")
    ax.grid(axis="y", color=GRID)
    finish(fig, ax, "Answer length by label", "answer_length_by_label.png")


def domain_balance(df):
    counts = pd.crosstab(df["source"], df["label"])
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    total = counts.sum(axis=1)
    names = [DOMAINS.get(source, source) for source in counts.index]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style = {"height": 0.6, "edgecolor": "white", "linewidth": 1}
    ax.barh(names, counts[0], color=HUMAN, label="Human", **style)
    ax.barh(names, counts[1], left=counts[0], color=AI, label="AI (ChatGPT)", **style)
    for row, source in enumerate(counts.index):
        ax.text(total[source] + total.max() * 0.012, row,
                f"{total[source]:,}  ({counts.loc[source, 1] / total[source]:.0%} AI)",
                va="center", fontsize=10)
    ax.set_xlim(0, total.max() * 1.3)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.set_xlabel("Answers")
    ax.grid(axis="x", color=GRID)
    finish(fig, ax, "Answers by domain and label", "domain_balance.png")


if __name__ == "__main__":
    answers = pd.concat(load_prepared_splits(), ignore_index=True)
    answer_length(answers)
    domain_balance(answers)
