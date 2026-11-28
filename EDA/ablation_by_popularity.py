"""RQ3: where the codebook swap puts its gain.

One panel: the `R@10` ratio between the two arms that differ only in the SID,
both on v1 features, per target popularity quintile. The question "is this a
head effect" is answered by the shape of the bars, not by the reader
subtracting logarithms off two nearly parallel lines.

    ablation_codebook_by_popularity.png

Every number is transcribed from `docs/ablation.md` section 4, where the
quintiles come from `log1p(train target count)` over the 98,304 validation
targets. "Tail" is the bin whose targets never appear as a training target at
all, which is not the same as a new item, since an item can be tail-heavy as a target
and still sit in training histories as an exposure.

The two arms are

    v1sid_v1feat   4x256 + 731 suffix, v1 events
    v2sid_v1feat   2x8192,             v1 events

so the only thing that moves is the codebook. The feature axis is deliberately
absent: it moves the tail and the head in opposite directions, and mixing the
two axes in one figure is what makes this ablation easy to misread.

Run:
    python EDA/ablation_by_popularity.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter

QUINTILES = ["tail", "lower", "middle", "upper", "head"]
ROWS = np.array([15715, 21192, 21459, 20146, 19792])

NARROW = np.array([0.1782, 0.3964, 0.6477, 1.6083, 9.9788])   # v1sid_v1feat
WIDE = np.array([0.1400, 0.2265, 0.4846, 1.8912, 13.4499])   # v2sid_v1feat

NARROW_ALL = 2.5940
WIDE_ALL = 3.2725

C_NARROW = "#1f77b4"
C_WIDE = "#d95f02"
MUTED = "#666666"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#cccccc",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e8e8e8",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )


def fig_rq3():
    _style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    ratio = WIDE / NARROW
    labels = QUINTILES + ["all"]
    values = np.append(ratio, WIDE_ALL / NARROW_ALL)
    pos = np.arange(len(labels))

    # Diverging bars from 1.0 rather than bars from zero. A ratio chart on a
    # truncated axis is the one thing a reader can fairly call distorted, and
    # the bars from zero would be four pixels tall against a 1.26x headline.
    ax.bar(
        pos,
        values - 1.0,
        bottom=1.0,
        width=0.62,
        color=[C_WIDE if v > 1.0 else C_NARROW for v in values],
        edgecolor="white",
        linewidth=0.8,
    )
    ax.axhline(1.0, color=MUTED, linewidth=1.0)
    for p, v in zip(pos, values):
        ax.text(
            p,
            v + (0.025 if v > 1.0 else -0.025),
            f"{v:.2f}x",
            ha="center",
            va="bottom" if v > 1.0 else "top",
            fontsize=8.5,
            color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        )

    ax.axvline(4.5, color="#d9d9d9", linewidth=1.0)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 0.75, 1.0, 1.25, 1.5]))
    ax.set_ylim(0.45, 1.58)
    ax.set_title("Codebook effect, v2 SID over v1 SID")
    ax.set_xlabel("population")
    ax.set_ylabel("R@10 ratio, 1.0 = no change")

    fig.tight_layout()
    out = __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0] + "/ablation_codebook_by_popularity.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")

    print()
    print(f"{'population':10} {'rows':>7} {'v1 SID':>8} {'v2 SID':>8} {'ratio':>7} {'delta':>9}")
    for name, n, a, b in zip(QUINTILES, ROWS, NARROW, WIDE):
        print(f"{name:10} {n:7,} {a:7.4f}% {b:7.4f}% {b / a:6.2f}x {b - a:+8.4f} pp")
    print(
        f"{'all':10} {ROWS.sum():7,} {NARROW_ALL:7.4f}% {WIDE_ALL:7.4f}% "
        f"{WIDE_ALL / NARROW_ALL:6.2f}x {WIDE_ALL - NARROW_ALL:+8.4f} pp"
    )


if __name__ == "__main__":
    fig_rq3()
