"""Items in the cells ranked above the target, for the hits each arm actually scores.

A cell is one tuple of SID codes. When a model returns cells it never says which
member of a cell it prefers, so an item's position is decided by the cell sizes
above it. That overhead is the bloat:

    bloat = items in cells ranked above the target's cell
          = cell rank, expanded

So if the target's cell is the eighth thing returned, bloat is the number of
items in the seven cells ahead of it. The figure draws that distribution over
the rows both arms count as hits at a chosen cut-off.

TIGER. The dump stores the ``beam_width`` tuples, so the target's cell slot is
found directly and bloat is the sum of the cell sizes in the slots above it.
At ``k=10`` the set is the 8,746 rows whose cell is in the first ten slots.

DiGR. Two hit sets are possible and they are not the same.

With ``--digr_cells`` pointing at a ``region_rank.py --dump_path`` file, the set
is the rows whose *SID* rank is within ``k``, which is what the injective
experiment measures, and bloat is ``item_rank - within``. At ``k=10`` that is
4,943 rows, 5.0283%.

Without it, the script falls back to the item ranks in the DiGR dump, so the
set is the rows inside the first ``k`` *items*, 3,595 rows at ``k=10``. That is
the measured convention, not the injective one, and its box is bounded by ``k``
because a hit at item rank 10 cannot have more than nine items above it.

The SID version is the one to use. The fallback exists only so the script runs
without a GPU pass.

Misses have no bloat and are excluded.

Figure:
    bloat_before_target.png    bloat for the hits at one cut-off, both arms

Run:
    python EDA/bloat_before_target.py
    python EDA/bloat_before_target.py --digr_cells local/2026-28-11-dumps/region_rank_v2.npz
    python EDA/bloat_before_target.py --at_k 20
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

# The v2 pair: 2 x 8192 codes, one dump per framework.
V2_DATA_DIR = "local/2026-27-10-1-pre/digr_data"
V2_BEAM = "local/2026-02-11-full-dumps/beam_prefix_w20.npz"
V2_DIGR = "local/2026-02-11-full-dumps/digr_val.npz"

OUT_NAME = "bloat_before_target.png"

C_BEAM = "#1f77b4"
C_DIGR = "#d1704f"
MUTED = "#666666"
GRID = "#e8e8e8"

# The dumps record a miss as kmax + 1, so anything above kmax is not a hit.
KMAX = 10_000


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
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def pack(codes: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Mixed-radix key per row, so a tuple of codes becomes one integer."""
    codes = np.asarray(codes, dtype=np.int64)
    if codes.shape[1] != len(sizes):
        raise SystemExit(f"{codes.shape[1]} codes against {len(sizes)} sizes")
    key = np.zeros(codes.shape[0], dtype=np.int64)
    for level in range(codes.shape[1]):
        if codes[:, level].max() >= sizes[level] or codes[:, level].min() < 0:
            raise SystemExit(f"level {level} holds a code outside [0, {sizes[level]})")
        key = key * np.int64(sizes[level]) + codes[:, level]
    return key


def load_catalogue(data_dir: Path) -> dict:
    """Per-item cell id, per-cell size, and the item's position inside its cell."""
    codes = np.load(data_dir / "catalog_sid_codes.npy").astype(np.int64)
    sizes = codes.max(axis=0) + 1
    keys = pack(codes, sizes)

    order = np.argsort(keys, kind="stable")          # catalogue order inside a cell
    sorted_keys = keys[order]
    starts_in_order = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    counts = np.diff(np.r_[starts_in_order, len(order)])
    cell_ids_in_order = np.repeat(np.arange(len(starts_in_order), dtype=np.int64), counts)

    cell_of_item = np.empty(len(order), dtype=np.int64)
    cell_of_item[order] = cell_ids_in_order
    within = np.empty(len(order), dtype=np.int32)
    within[order] = np.arange(len(order), dtype=np.int64) - np.repeat(starts_in_order, counts) + 1

    return {
        "n_items": len(order),
        "sizes": sizes,
        "cell_keys": sorted_keys[starts_in_order],   # ascending, for searchsorted
        "cell_sizes": counts,
        "cell_of_item": cell_of_item,
        "within": within,
    }


def beam_bloat(path: Path, cat: dict) -> tuple[np.ndarray, np.ndarray]:
    """Bloat per row and the slot the target's cell landed in, for a tuple list."""
    z = np.load(path)
    if "tuples" not in z.files:
        raise SystemExit(f"{path} carries no tuples; that is not a beam dump")
    tuples = z["tuples"].astype(np.int64)
    targets = z["targets"].astype(np.int64)
    n_rows, width, n_levels = tuples.shape
    if n_levels != len(cat["sizes"]):
        raise SystemExit(f"{path} has {n_levels} codes against {len(cat['sizes'])} in the catalogue")

    slot_cell = np.searchsorted(cat["cell_keys"], pack(tuples.reshape(-1, n_levels), cat["sizes"]))
    slot_cell = slot_cell.reshape(n_rows, width)
    slot_size = cat["cell_sizes"][slot_cell]

    target_cell = cat["cell_of_item"][targets]
    hit = slot_cell == target_cell[:, None]
    found = hit.any(axis=1)
    slot = hit.argmax(axis=1)                        # first slot holding the target's cell

    above = np.zeros((n_rows, width), dtype=np.int64)
    above[:, 1:] = np.cumsum(slot_size, axis=1)[:, :-1]
    bloat = above[np.arange(n_rows), slot]
    return bloat[found], slot[found] + 1


def digr_bloat(path: Path, cat: dict, kmax: int = KMAX) -> tuple[np.ndarray, np.ndarray]:
    """Bloat per row and the item rank, for an item-ranked dump."""
    z = np.load(path)
    targets = z["targets"].astype(np.int64)
    rank = z["rank"].astype(np.int64)

    found = rank <= kmax
    bloat = rank - cat["within"][targets]            # items above, since rank = above + within
    if (bloat[found] < 0).any():
        raise SystemExit(f"{path} yields a negative bloat; that dump is not aligned to this catalogue")
    return bloat[found], rank[found]


def digr_from_cells(path: Path, cat: dict) -> tuple[np.ndarray, np.ndarray]:
    """Bloat per row and the SID rank, from a region_rank.py row dump."""
    z = np.load(path)
    missing = [k for k in ("targets", "item_rank", "region_rank") if k not in z.files]
    if missing:
        raise SystemExit(f"{path} is missing {missing}; it is not a region_rank row dump")
    targets = z["targets"].astype(np.int64)
    item_rank = z["item_rank"].astype(np.int64)
    region_rank = z["region_rank"].astype(np.int64)
    if targets.size != cat["n_items"] and targets.max() >= cat["n_items"]:
        raise SystemExit(f"{path} holds a target index past {cat['n_items']:,}")

    bloat = item_rank - cat["within"][targets]
    keep = region_rank <= KMAX
    if (bloat[keep] < 0).any():
        raise SystemExit(f"{path} yields a negative bloat; that dump is not aligned to this catalogue")
    return bloat[keep], region_rank[keep]


def describe(name: str, bloat: np.ndarray) -> None:
    print(
        f"{name:<12} n={bloat.size:>5}  median {np.median(bloat):6.0f}  "
        f"mean {bloat.mean():7.1f}  p90 {np.percentile(bloat, 90):5.0f}  "
        f"max {bloat.max():5.0f}  zero {100.0 * (bloat == 0).mean():4.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default=V2_DATA_DIR, help="catalogue dir holding catalog_sid_codes.npy")
    parser.add_argument("--beam", default=V2_BEAM, help="beam dump carrying tuples")
    parser.add_argument("--digr", default=V2_DIGR, help="DiGR dump carrying item ranks")
    parser.add_argument("--digr_cells", default=None,
                        help="region_rank.py --dump_path file; gives the SID rank per row")
    parser.add_argument("--at_k", type=int, default=10, help="cut-off whose hits are plotted")
    parser.add_argument("--out", default=str(REPO / "EDA" / OUT_NAME))
    args = parser.parse_args()

    data_dir = (REPO / args.data_dir).resolve()
    cat = load_catalogue(data_dir)
    singletons = float((cat["cell_sizes"] == 1).mean())
    print(f"catalogue {cat['n_items']:,} items in {len(cat['cell_sizes']):,} cells, "
          f"mean {cat['cell_sizes'].mean():.2f} items per cell, {100.0 * singletons:.1f}% singletons")

    beam_bl, beam_slot = beam_bloat((REPO / args.beam).resolve(), cat)
    if args.digr_cells:
        digr_bl, digr_sid = digr_from_cells((REPO / args.digr_cells).resolve(), cat)
        digr_axis = "SIDs"
    else:
        digr_bl, digr_sid = digr_bloat((REPO / args.digr).resolve(), cat)
        digr_axis = "items"

    keep_beam = beam_slot <= args.at_k
    keep_digr = digr_sid <= args.at_k
    b = beam_bl[keep_beam]
    d = digr_bl[keep_digr]
    if b.size < 2 or d.size < 2:
        raise SystemExit(f"cut-off {args.at_k} leaves too few hits to plot")

    n_rows = int(np.load(REPO / args.beam)["targets"].shape[0])
    print(f"hits at k={args.at_k}: beam {b.size:,} of {n_rows:,} rows, DiGR {d.size:,} of {n_rows:,}")
    describe("TIGER", b)
    describe("DiGR", d)
    print(f"TIGER's ten positions are ten SIDs; DiGR's are ten {digr_axis}.")

    _style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.boxplot(
        [np.log1p(b), np.log1p(d)],
        positions=[1, 2],
        widths=0.52,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "none", "edgecolor": "black", "linewidth": 1.1},
        medianprops={"color": "black", "linewidth": 1.8},
        whiskerprops={"color": "black", "linewidth": 1.0},
        capprops={"color": "black", "linewidth": 1.0},
    )
    for patch, colour in zip(ax.patches, (C_BEAM, C_DIGR)):
        patch.set_facecolor(colour)
        patch.set_alpha(0.30)
        patch.set_edgecolor(colour)

    top = int(max(b.max(), d.max()))
    ticks = [t for t in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500) if t <= top * 1.05] or [0, 1]
    ax.yaxis.set_major_locator(FixedLocator([np.log1p(t) for t in ticks]))
    ax.set_yticklabels([f"{t:,}" for t in ticks])
    ax.set_ylabel("items above the target's SID")
    ax.set_title(f"Bloat before the target's SID at $k={args.at_k}$")
    ax.set_xlabel("model")
    ax.set_xticks([1, 2])
    ax.set_xticklabels([
        f"TIGER beam ({b.size:,} hits)",
        f"DiGR ({d.size:,} hits)",
    ])
    ax.set_xlim(0.5, 2.5)
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
