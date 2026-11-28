"""How popular the validation sample is, against the catalogue it is drawn from.

Two figures, each its own PNG:

    popularity_clicks.png          training clicks per item, catalogue against val
    popularity_concentration.png   share of val targets captured by the top-N items

The popularity of an item is the number of training targets pointing at it, so
the catalogue side includes the 89.78% of items that are never a training target
and the validation side includes the 15.99% of rows whose target is one of them.

A density estimate is deliberately not used for the first figure. The click
count is a discrete variable with 89.78% of its catalogue mass on a single value
(0), and a kernel would smear that spike over the neighbouring bins and hide the
one fact the figure exists to show. Bins are used instead, spaced evenly in
log(1 + clicks), which is close to geometric in clicks.

Run:
    python EDA/popularity_sample.py
    python EDA/popularity_sample.py --data_dir local/2026-27-10-1-pre/digr_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = "local/2026-27-10-1-pre/digr_data"

C_CAT = "#d95f02"
C_VAL = "#1f77b4"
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


def _save(fig, name):
    out = Path(__file__).resolve().parent / name
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def _load(data_dir: Path):
    train = np.load(data_dir / "train" / "targets.npy")
    val = np.load(data_dir / "val" / "targets.npy")
    n_items = int(np.load(data_dir / "catalog_item_ids.npy").shape[0])
    freq = np.bincount(train, minlength=n_items)
    return freq, val, len(val)


COUNT_EDGES = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
     512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384],
    dtype=np.int64,
)


def fig_clicks(freq: np.ndarray, val_freq: np.ndarray) -> None:
    pos = np.log1p(COUNT_EDGES.astype(np.float64))
    centres = 0.5 * (pos[:-1] + pos[1:])
    widths = np.diff(pos) * 0.95
    cat_share = np.histogram(freq, bins=COUNT_EDGES)[0] / len(freq) * 100
    val_share = np.histogram(val_freq, bins=COUNT_EDGES)[0] / len(val_freq) * 100

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.bar(centres, cat_share, width=widths, color=C_CAT, edgecolor="none",
           label=f"catalogue ({len(freq):,} items)")
    ax.bar(centres, val_share, width=widths * 0.55, color=C_VAL, edgecolor="none",
           label=f"validation targets ({len(val_freq):,} rows)")

    ax.set_yscale("log")
    ax.set_title("Training clicks per item: catalogue against validation targets")
    ax.set_xlabel("training clicks on the item")
    ax.set_ylabel("share of population (%)")

    ticks = [0.0, np.log1p(1), np.log1p(10), np.log1p(100), np.log1p(1000), np.log1p(10000)]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels(["0", "1", "10", "100", "1k", "10k"])
    ax.set_xlim(-0.35, 9.5)
    ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1, 10, 100]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(5e-4, 3e2)
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, "popularity_clicks.png")


def fig_concentration(freq: np.ndarray, val_counts: np.ndarray, n_rows: int) -> None:
    order = np.argsort(-freq, kind="stable")
    ranked = freq[order]

    n_items = len(freq)
    frac_items = np.arange(1, n_items + 1) / n_items * 100
    cum_val = np.cumsum(val_counts[order]) / n_rows * 100
    cum_train = np.cumsum(ranked) / ranked.sum() * 100

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(frac_items, cum_val, color=C_VAL, linewidth=1.8,
            label="validation targets")
    ax.plot(frac_items, cum_train, color=C_CAT, linewidth=1.8,
            label="training clicks")

    top = 10_000
    ax.axvline(top / n_items * 100, color=MUTED, linewidth=0.9, linestyle=":")
    ax.text(top / n_items * 100 * 1.25, 4, f"top {top:,} items", color=MUTED,
            fontsize=8.5, rotation=90, va="bottom")

    ax.set_xscale("log")
    ax.set_title("Concentration of validation targets")
    ax.set_xlabel("catalogue ranked by training clicks (%, log scale)")
    ax.set_ylabel("cumulative share (%)")
    ax.xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1, 10, 100]))
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.0008, 110)
    ax.set_ylim(0, 104)
    ax.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, "popularity_concentration.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()

    data_dir = REPO / args.data_dir
    freq, val_targets, n_rows = _load(data_dir)
    val_freq = freq[val_targets]
    val_counts = np.bincount(val_targets, minlength=len(freq))

    print(f"catalogue items          {len(freq):,}")
    print(f"  never a training target {100 * (freq == 0).mean():.2f}%")
    print(f"  mean training clicks    {freq.mean():.4f}")
    print(f"validation rows          {n_rows:,}  ({len(np.unique(val_targets)):,} distinct targets)")
    print(f"  target never clicked    {100 * (val_freq == 0).mean():.2f}%")
    print(f"  mean training clicks    {val_freq.mean():.2f}   median {int(np.median(val_freq))}")

    order = np.argsort(-freq, kind="stable")
    for k in (1_000, 10_000, 50_000, 100_000):
        top = order[:k]
        print(
            f"  top {k:>7,} items ({100 * k / len(freq):.3f}% of catalogue)"
            f"  hold {100 * val_counts[top].sum() / n_rows:5.2f}% of val rows"
        )

    _style()
    fig_clicks(freq, val_freq)
    fig_concentration(freq, val_counts, n_rows)


if __name__ == "__main__":
    main()
