"""SID diagnostics, one figure per diagnostic.

Four standalone panels, each its own PNG:

    sid_diagnostics_items.png      items per code vs depth
    sid_diagnostics_entropy.png    normalised level entropy vs level
    sid_diagnostics_lift.png       lift vs depth
    sid_diagnostics_lift_1k.png    lift per 1,000 candidates vs depth

The numbers are the published table, transcribed from `docs/README.md` (the
diagnostics block above section 1.9) and `docs/sid.md`. They are not recomputed
here: this script only plots them, so the figure and the docs cannot drift.

Run:
    python EDA/sid_diagnostics.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter

# --------------------------------------------------------------------------
# Data. Depth k means "the first k codes"; depth 1 is the level-0 code.
# items_per_code[d-1] = N / number of distinct depth-d prefixes.
# --------------------------------------------------------------------------

LABEL_V1 = "v1 (4x256 + 731 suffix)"
LABEL_V2 = "v2 (2x8192)"

V1 = {
    "depth": np.array([1, 2, 3, 4, 5]),
    "items_per_code": np.array([18684.20, 83.74, 3.18, 1.38, 1.00]),
    "lift": np.array([46.89, 1437.58, 8257.61, 4505.02, 827.16]),
    "lift_per_1k": np.array([0.949, 7.276, 19.946, 29.389, 17.293]),
    "level": np.array([0, 1, 2, 3, 4]),
    "norm_entropy": np.array([0.9905, 0.9842, 0.9917, 0.9976, 0.1855]),
}

V2 = {
    "depth": np.array([1, 2]),
    "items_per_code": np.array([583.88, 1.59]),
    "lift": np.array([463.33, 7880.64]),
    "lift_per_1k": np.array([7.589, 42.486]),
    "level": np.array([0, 1]),
    "norm_entropy": np.array([0.9855, 0.9821]),
}

C_V1 = "#1f77b4"
C_V2 = "#d95f02"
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


def _plot_pair(ax, xkey, ykey, marker1="o", marker2="s"):
    for spec, colour, label, marker in (
        (V1, C_V1, LABEL_V1, marker1),
        (V2, C_V2, LABEL_V2, marker2),
    ):
        ax.plot(
            spec[xkey],
            spec[ykey],
            marker=marker,
            color=colour,
            label=label,
            linewidth=1.8,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.0,
        )


def _tidy(ax, xticks, yticks, ylimits, logy=False):
    ax.set_xticks(xticks)
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.set_ylim(*ylimits)
    ax.grid(True, which="major")


def _save(fig, name):
    out = __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0] + "/" + name
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def fig_items():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _plot_pair(ax, "depth", "items_per_code")
    ax.axhline(1.0, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_title("Items per code vs depth")
    ax.set_xlabel("depth $k$  (first $k$ codes)")
    ax.set_ylabel("items per code")
    _tidy(ax, [1, 2, 3, 4, 5], [1, 10, 100, 1000, 10000], (0.7, 4e4), logy=True)
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, "sid_diagnostics_items.png")


def fig_entropy():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _plot_pair(ax, "level", "norm_entropy")
    ax.axhline(1.0, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_title("Normalised level entropy vs level")
    ax.set_xlabel("level $l$")
    ax.set_ylabel(r"$H_l \,/\, \log_2 K_l$")
    _tidy(ax, [0, 1, 2, 3, 4], [0, 0.2, 0.4, 0.6, 0.8, 1.0], (0.0, 1.08))
    ax.legend(loc="lower left", fontsize=9)
    _save(fig, "sid_diagnostics_entropy.png")


def fig_lift():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _plot_pair(ax, "depth", "lift")
    ax.set_title("Lift vs depth")
    ax.set_xlabel("depth $k$")
    ax.set_ylabel(r"lift  ($R_k$ / chance)")
    _tidy(ax, [1, 2, 3, 4, 5], [50, 100, 1000, 10000], (30, 2e4), logy=True)
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, "sid_diagnostics_lift.png")


def fig_lift_1k():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _plot_pair(ax, "depth", "lift_per_1k")
    ax.set_title("Lift per 1,000 candidates vs depth")
    ax.set_xlabel("depth $k$")
    ax.set_ylabel("hits per 1,000 candidates")
    _tidy(ax, [1, 2, 3, 4, 5], [0, 10, 20, 30, 40, 50], (0, 52))
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, "sid_diagnostics_lift_1k.png")


def main() -> None:
    _style()
    fig_items()
    fig_entropy()
    fig_lift()
    fig_lift_1k()


if __name__ == "__main__":
    main()
