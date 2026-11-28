"""The cross-entropy floor that SID collisions impose, one figure.

For a validation row whose target sits in a tie group of size g, every member of
that group gets the identical item vector, so the best possible softmax must put
1/g on each of them. The row's cross-entropy therefore cannot go below log g,
and the set's floor is the mean of that over rows:

    floor = mean over the 98,304 val rows of log g

This is the mean of the logs, not the log of the mean. mean g = 6.39, but
log 6.39 = 1.855, which is 78% higher than the true 1.045.

Figure:

    loss_floor_distribution.png    per-row floor, share of rows

Run:
    python EDA/loss_floor.py
    python EDA/loss_floor.py --data_dir local/2026-27-10-1-pre/digr_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = "local/2026-27-10-1-pre/digr_data"
OUT_NAME = "loss_floor_distribution.png"

C_FLOOR = "#1f77b4"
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


def tie_group_sizes(data_dir: Path) -> np.ndarray:
    """Size of the target's own tie group for every validation row."""
    codes = np.load(data_dir / "catalog_sid_codes.npy")
    targets = np.load(data_dir / "val" / "targets.npy")

    sizes = codes.max(axis=0).astype(np.int64) + 1
    key = np.zeros(len(codes), dtype=np.int64)
    for level in range(codes.shape[1]):
        key = key * sizes[level] + codes[:, level]

    uniq, counts = np.unique(key, return_counts=True)
    lookup = np.zeros(int(key.max()) + 1, dtype=np.int32)
    lookup[uniq] = counts
    return lookup[key[targets]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()

    g = tie_group_sizes(REPO / args.data_dir)
    floor = np.log(g.astype(np.float64))

    mean_g = float(g.mean())
    mean_log = float(floor.mean())
    share_alone = float((g == 1).mean())
    mean_log_tied = float(floor[g > 1].mean())

    print(f"rows                {len(g)}")
    print(f"mean g              {mean_g:.4f}")
    print(f"floor mean(log g)   {mean_log:.4f} nats")
    print(f"  (log of mean g    {np.log(mean_g):.4f}, the wrong figure)")
    print(f"g == 1 share        {100 * share_alone:.4f}%  (floor 0)")
    print(f"mean log g | g > 1  {mean_log_tied:.4f}  on {100 * (1 - share_alone):.2f}% of rows")
    print(f"largest g           {g.max()}  (floor {np.log(g.max()):.4f})")

    values, counts = np.unique(floor, return_counts=True)
    share = 100.0 * counts / len(floor)

    _style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.bar(values, share, width=0.30, align="center", color=C_FLOOR,
           edgecolor="white", linewidth=0.8, label="share of rows at this floor")
    ax.axvline(mean_log, color=MUTED, linewidth=0.9, linestyle=":",
               label=f"floor = mean $\\log g$ = {mean_log:.3f} nats")

    ax.set_title("Cross-entropy floor imposed by tie groups")
    ax.set_xlabel(r"floor for one row, $\log g$ (nats)")
    ax.set_ylabel("share of validation rows (%)")

    ax.xaxis.set_major_locator(FixedLocator([0.0, 0.693, 1.386, 2.079, 2.773, 3.466]))
    ax.set_xticklabels(["0\n(1)", "0.69\n(2)", "1.39\n(4)", "2.08\n(8)", "2.77\n(16)", "3.47\n(32)"])
    ax.yaxis.set_major_locator(FixedLocator([0, 10, 20, 30, 40]))
    ax.set_xlim(-0.4, 5.7)
    ax.set_ylim(0, 40)
    ax.legend(loc="upper right", fontsize=9)

    out = Path(__file__).resolve().parent / OUT_NAME
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
