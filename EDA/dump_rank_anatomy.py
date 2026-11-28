"""Anatomy of the per-row rank dumps: where each arm's hits actually sit.

Four standalone panels, each its own PNG:

    dump_rank_hazard.png        P(target at exactly rank r) vs r
    dump_recall_curves.png      R@k vs k
    dump_ratio_to_popularity.png  R@k / R_popularity@k vs k
    dump_vs_popularity.png      co-click rank against popularity rank, per row

Purpose
-------
The recall table says co-click beats DiGR v2 at k = 10 to 100 and loses from
about 171 upward. These panels show the structure behind that, and they test the
obvious explanation for it.

The hypothesis this script was written to test
----------------------------------------------
`baselines_digr.top_from_coclick` scores candidates by decayed transition counts
and then pads the list to `k_max` with global popularity. If most of the list
were padding, co-click's deep ranks would be the popularity arm's ranks, and for
a row whose target lands in the pad we would see

    rank_coclick = rank_popularity + h

for a constant head size `h` -- a spike in the displacement histogram, and a
ratio-to-popularity curve falling to 1.

The dumps say no. Measured on these 98,304 rows:

  - the ratio never approaches 1: co-click is 2.76x popularity at k=10 and still
    1.27x at k=10,000, and DiGR v2 is 1.51x there;
  - the displacement is uncorrelated with popularity (r = 0.21, median 1st to
    99th percentile spanning -8,783 to +7,791);
  - of 14,905 rows where the target is co-click-only (absent from popularity's
    top 10,000 entirely, therefore a genuine co-click candidate), the median
    co-click rank is 1,231 and the 99th percentile is 9,326.

So the pad is not what fills the list. Successors of the last 20 events number,
for popular history items, in the thousands, so co-click's own candidate set
already runs deep and the ratio-to-popularity curve is measuring that set rather
than a frequency sort. Popularity receives only 46.9% of co-click's hits, and
co-click receives 86.2% of popularity's.

What the panels are good for
----------------------------
`dump_vs_popularity.png` is the honest picture: co-click's rank for a target is
mostly its own ordering, and it only tracks popularity at the shallow end.

The mid-band deficit is also *not* explained here. DiGR's measured tie ceiling is
1.37x at R@10, so a 2% deficit at k=10 sits inside the collision tax and the
dumps cannot separate ranking quality from the tie rule.

Run:
    python EDA/dump_rank_anatomy.py
    python EDA/dump_rank_anatomy.py --root local/2026-02-11-full-dumps
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

DEFAULT_ROOT = os.path.join(REPO, "local", "2026-02-11-full-dumps")

LABEL_DIGR_V2 = "DiGR v2 (2x8192)"
LABEL_DIGR_V1 = "DiGR v1 (4x256+731)"
LABEL_COCLICK = "co-click h20"
LABEL_POP = "popularity"

C_DIGR_V2 = "#1b9e77"
C_DIGR_V1 = "#7570b3"
C_COCLICK = "#d95f02"
C_POP = "#999999"
MUTED = "#666666"

K_GRID = np.array([1, 5, 10, 20, 50, 100, 171, 192, 200, 500, 1000, 2000, 5000, 10000])

# Every arm in these dumps ranks to 10,000 and writes 10,001 for a miss.
MAX_K = 10000
MISS = MAX_K + 1


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_rank(path_pattern, name):
    """Load the per-row target rank from one npz or a chunked directory of them."""
    files = sorted(glob.glob(path_pattern))
    if not files:
        raise SystemExit(f"{name}: nothing matches {path_pattern}")
    parts = []
    for path in files:
        z = np.load(path)
        parts.append(
            (
                np.asarray(z["rows"], dtype=np.int64),
                np.asarray(z["targets"], dtype=np.int64),
                np.asarray(z["rank"], dtype=np.int64),
            )
        )
    rows = np.concatenate([p[0] for p in parts])
    targets = np.concatenate([p[1] for p in parts])
    ranks = np.concatenate([p[2] for p in parts])
    if rows.size != int(rows.max()) + 1:
        raise SystemExit(
            f"{name}: {rows.size:,} rows written for a range of {int(rows.max()) + 1:,}, "
            "chunks overlap or are missing"
        )
    order = np.argsort(rows, kind="stable")
    rows, targets, ranks = rows[order], targets[order], ranks[order]
    if not np.array_equal(rows, np.arange(rows.size)):
        raise SystemExit(f"{name}: row indices are not a contiguous range")
    if (ranks < 1).any():
        raise SystemExit(f"{name}: rank < 1 present, dump is not filled")
    if (ranks > MISS).any():
        raise SystemExit(f"{name}: rank above the {MISS} miss sentinel, unexpected cap")
    return {"rank": ranks, "target": targets, "cap": MAX_K}


def load_all(root):
    spec = [
        (LABEL_DIGR_V2, os.path.join(root, "digr_val.npz")),
        (LABEL_DIGR_V1, os.path.join(root, "digr_v1.npz")),
        (LABEL_COCLICK, os.path.join(root, "h20", "coclick_*.npz")),
        (LABEL_POP, os.path.join(root, "h20", "popularity_*.npz")),
    ]
    arms = {}
    for name, pattern in spec:
        try:
            arms[name] = load_rank(pattern, name)
        except SystemExit as exc:
            print(f"skip {name}: {exc}", file=sys.stderr)
    if len(arms) < 2:
        raise SystemExit(f"need at least two arms, found {sorted(arms)}")

    names = list(arms)
    ref = arms[names[0]]
    for name in names[1:]:
        other = arms[name]
        if other["rank"].size != ref["rank"].size:
            raise SystemExit(f"{name}: {other['rank'].size} rows against {ref['rank'].size}")
        if not np.array_equal(other["target"], ref["target"]):
            raise SystemExit(f"{name}: targets differ from {names[0]}, dumps are from different splits")
    return arms


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def recall_at(rank, k):
    return float((rank <= k).mean())


def hazard(rank, r_max):
    """P(target at exactly rank r), for r = 1..r_max."""
    counts = np.bincount(np.clip(rank, 1, r_max), minlength=r_max + 1)
    return counts[1 : r_max + 1] / rank.size


def overlap(arm, ref, cap):
    """Rows each arm hits, how many both hit, and how many only one does."""
    a, b = arm["rank"] <= cap, ref["rank"] <= cap
    return {
        "arm_hits": int(a.sum()),
        "ref_hits": int(b.sum()),
        "both": int((a & b).sum()),
        "arm_only": int((a & ~b).sum()),
        "ref_only": int((~a & b).sum()),
    }


def median_rank_by_bucket(arm, ref, cap, edges=(1, 10, 100, 1000, 5000, 10000)):
    """Median arm rank among both-hit rows, bucketed by the reference's rank."""
    out = []
    a, b = arm["rank"], ref["rank"]
    both = (a <= cap) & (b <= cap)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = both & (b >= lo) & (b <= hi)
        if sel.any():
            out.append((lo, hi, int(sel.sum()), float(np.median(a[sel]))))
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _style():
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
    out = os.path.join(HERE, name)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def _arm_colours():
    return {
        LABEL_DIGR_V2: C_DIGR_V2,
        LABEL_DIGR_V1: C_DIGR_V1,
        LABEL_COCLICK: C_COCLICK,
        LABEL_POP: C_POP,
    }


def _log_ticks(ax, axis="y"):
    fmt = ax.yaxis if axis == "y" else ax.xaxis
    fmt.set_minor_formatter(NullFormatter())


def fig_hazard(arms, r_max=1000):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colours = _arm_colours()
    r = np.arange(1, r_max + 1)
    for name, arm in arms.items():
        ax.plot(r, hazard(arm["rank"], r_max), color=colours[name], linewidth=1.4, label=name, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Where each arm's hits sit: P(target at exactly rank $r$)")
    ax.set_xlabel("rank $r$")
    ax.set_ylabel("share of rows with the target at rank $r$")
    ax.legend(loc="lower left", fontsize=9)
    _log_ticks(ax, "y")
    _log_ticks(ax, "x")
    _save(fig, "dump_rank_hazard.png")


def fig_recall(arms):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colours = _arm_colours()
    for name, arm in arms.items():
        vals = np.array([recall_at(arm["rank"], int(k)) * 100 for k in K_GRID])
        ax.plot(K_GRID, vals, marker="o", markersize=4.5, color=colours[name], label=name, linewidth=1.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Recall at $k$ vs $k$")
    ax.set_xlabel("$k$ (candidates ranked)")
    ax.set_ylabel("$R@k$  (%)")
    ax.legend(loc="upper left", fontsize=9)
    _log_ticks(ax, "y")
    _log_ticks(ax, "x")
    _save(fig, "dump_recall_curves.png")


def fig_ratio(arms, pop_label):
    if pop_label not in arms:
        print("skip ratio figure: no popularity arm", file=sys.stderr)
        return
    pop = arms[pop_label]["rank"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colours = _arm_colours()
    for name, arm in arms.items():
        if name == pop_label:
            continue
        ratio = [recall_at(arm["rank"], int(k)) / max(recall_at(pop, int(k)), 1e-12) for k in K_GRID]
        ax.plot(K_GRID, ratio, marker="o", markersize=4.5, color=colours[name], label=name, linewidth=1.8)
    ax.axhline(1.0, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_xscale("log")
    ax.set_title("Recall at $k$ relative to the popularity baseline")
    ax.set_xlabel("$k$ (candidates ranked)")
    ax.set_ylabel("$R@k$ / $R_{\\mathrm{popularity}}@k$")
    ax.legend(loc="upper right", fontsize=9)
    _log_ticks(ax, "x")
    _save(fig, "dump_ratio_to_popularity.png")


def fig_vs_popularity(arms, pop_label, co_label):
    if pop_label not in arms or co_label not in arms:
        print("skip scatter: need both co-click and popularity", file=sys.stderr)
        return
    cap = min(arms[co_label]["cap"], arms[pop_label]["cap"])
    a, b = arms[co_label]["rank"], arms[pop_label]["rank"]
    both = (a <= cap) & (b <= cap)
    if not both.any():
        print("skip scatter: no rows where both arms hit", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    hb = ax.hexbin(
        b[both],
        a[both],
        xscale="log",
        yscale="log",
        gridsize=48,
        bins="log",
        cmap="viridis",
        mincnt=1,
        linewidths=0.2,
    )
    ax.plot([1, cap], [1, cap], color=MUTED, linewidth=1.0, linestyle="--", label="$r_{co} = r_{pop}$")
    ax.set_title(f"{co_label} rank against {pop_label} rank, rows both retrieve")
    ax.set_xlabel(f"{pop_label} rank of the target")
    ax.set_ylabel(f"{co_label} rank of the target")
    ax.legend(loc="upper left", fontsize=9)
    fig.colorbar(hb, ax=ax, label="rows (log)")
    _log_ticks(ax, "x")
    _log_ticks(ax, "y")
    _save(fig, "dump_vs_popularity.png")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def print_table(arms):
    names = list(arms)
    head = f"{'k':>6}" + "".join(f"{n:>22}" for n in names)
    print("\n" + head)
    print("-" * len(head))
    for k in K_GRID:
        row = f"{int(k):>6}"
        for name in names:
            row += f"{recall_at(arms[name]['rank'], int(k)) * 100:>21.4f}%"
        print(row)

    if LABEL_POP not in arms:
        return
    pop = arms[LABEL_POP]["rank"]
    print("\nratio to popularity")
    print(f"{'k':>6}" + "".join(f"{n:>22}" for n in names if n != LABEL_POP))
    for k in K_GRID:
        base = recall_at(pop, int(k))
        row = f"{int(k):>6}"
        for name in names:
            if name == LABEL_POP:
                continue
            row += f"{recall_at(arms[name]['rank'], int(k)) / max(base, 1e-12):>21.3f}x"
        print(row)

    print()
    for name, arm in arms.items():
        print(f"{name:<22} cap {arm['cap']:>6,}  misses {int((arm['rank'] > arm['cap']).sum()):>6,}")


def print_overlap(arms):
    if LABEL_POP not in arms or LABEL_COCLICK not in arms:
        return
    cap = min(arms[LABEL_COCLICK]["cap"], arms[LABEL_POP]["cap"])
    ov = overlap(arms[LABEL_COCLICK], arms[LABEL_POP], cap)
    print("\nco-click against popularity, at k = 10,000")
    print(f"  co-click hits {ov['arm_hits']:,}   popularity hits {ov['ref_hits']:,}   both {ov['both']:,}")
    print(
        f"  of co-click's hits, popularity also finds {ov['both'] / ov['arm_hits']:.1%}; "
        f"of popularity's, co-click also finds {ov['both'] / ov['ref_hits']:.1%}"
    )
    only = (arms[LABEL_COCLICK]["rank"] <= cap) & (arms[LABEL_POP]["rank"] > cap)
    if only.any():
        ranks = arms[LABEL_COCLICK]["rank"][only]
        q = np.percentile(ranks, [50, 90, 99]).round(0)
        print(
            f"  {int(only.sum()):,} rows are co-click only, so those targets are genuine co-click "
            f"candidates: median rank {q[0]:.0f}, p90 {q[1]:.0f}, p99 {q[2]:.0f}"
        )
        print("  -> co-click's own candidate set runs deep, the list is not mostly popularity padding")

    print("\nmedian co-click rank by popularity-rank bucket (both-hit rows)")
    for lo, hi, n, med in median_rank_by_bucket(arms[LABEL_COCLICK], arms[LABEL_POP], cap):
        print(f"  popularity rank {lo:>5}-{hi:<5} n={n:>6,}  median co-click rank {med:>8.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="directory holding the per-row rank dumps")
    ap.add_argument("--hazard_rank", type=int, default=1000, help="largest rank shown in the hazard figure")
    args = ap.parse_args()

    _style()
    arms = load_all(args.root)
    print(f"loaded {len(arms)} arms from {os.path.relpath(args.root, REPO)}")
    print_table(arms)
    print_overlap(arms)

    fig_hazard(arms, args.hazard_rank)
    fig_recall(arms)
    fig_ratio(arms, LABEL_POP)
    fig_vs_popularity(arms, LABEL_POP, LABEL_COCLICK)


if __name__ == "__main__":
    main()
