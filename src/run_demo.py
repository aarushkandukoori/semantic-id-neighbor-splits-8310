"""Toy illustration on synthetic data: uniqueness versus local structure in
top-down Semantic IDs.

Inspired by Woldemariam et al., Exploring Bottom-Up Clustering for Creating
Semantic IDs (arXiv:2609.08310).

This script builds Semantic IDs with plain residual k-means (residual
quantization is named in the paper's abstract as the usual way to build the
hierarchy) on synthetic embeddings, sweeps the codebook size K, and reports:
  * collision rate: share of items whose full ID is shared with another item
  * neighbor prefix rate: share of items whose nearest neighbor in embedding
    space has the same first codewords
It does not implement the paper's method and makes no claim about it.

Run from the repo root:  python3 src/run_demo.py
Needs only the Python 3 standard library. If matplotlib is installed it draws
the figure. Otherwise a small built-in PNG writer is used.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import png_plot  # noqa: E402
import sid_toy as st  # noqa: E402

# Toy settings. All of these are choices of this toy, not of the paper.
SEED = 7
N_ITEMS = 1500
DIM = 8
N_TOP = 6       # coarse synthetic groups
N_SUB = 8       # fine groups inside each coarse group
LEVELS = 3      # codewords per Semantic ID
KS = [4, 8, 16, 32]
HASH_K = 16     # codebook size for the random unique ID reference


def run_sweep(items, nn):
    """Build residual k-means IDs for each K and compute the diagnostics."""
    rows = []
    for k in KS:
        ids = st.residual_kmeans_ids(items, k, LEVELS, seed=SEED + k)
        rows.append({
            "k": k,
            "coll": st.collision_rate(ids),
            "maxgrp": st.largest_group(ids),
            "used1": st.codes_used(ids, 0) / float(k),
            "nn1": st.nn_prefix_rate(ids, nn, 1),
            "nn2": st.nn_prefix_rate(ids, nn, LEVELS - 1),
        })
    return rows


def plot_matplotlib(path, rows, hash_nn2):
    """Two-panel black and white figure with matplotlib (Agg backend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = list(range(len(rows)))
    labels = [str(r["k"]) for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)

    ax1.plot(xs, [r["coll"] for r in rows], "k-s", label="items with a shared full ID")
    ax1.set_title("(a) full ID collisions", fontsize=10)
    ax1.set_ylabel("share of items")

    ax2.plot(xs, [r["nn1"] for r in rows], "k-s", label="neighbor shares codeword 1")
    ax2.plot(xs, [r["nn2"] for r in rows], "k--o", mfc="white",
             label="neighbor shares codewords 1 to %d" % (LEVELS - 1))
    ax2.axhline(hash_nn2, color="0.4", ls=":",
                label="random unique IDs, K=%d" % HASH_K)
    ax2.set_title("(b) nearest neighbor keeps ID prefix", fontsize=10)

    for ax in (ax1, ax2):
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlabel("codebook size K per level")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, color="0.85", lw=0.6)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Residual k-means Semantic IDs, toy on synthetic data (%d items)"
                 % N_ITEMS, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fallback(path, rows, hash_nn2):
    """Same figure drawn with the standard library only."""
    labels = [str(r["k"]) for r in rows]
    panels = [
        {"ylabel": "(A) SHARE OF ITEMS, FULL ID COLLIDES",
         "xlabel": "CODEBOOK SIZE K PER LEVEL", "xticks": labels,
         "series": [{"label": "ITEMS WITH A SHARED FULL ID",
                     "ys": [r["coll"] for r in rows], "marker": "square", "dash": 0}]},
        {"ylabel": "(B) NEAREST NEIGHBOR KEEPS PREFIX",
         "xlabel": "CODEBOOK SIZE K PER LEVEL", "xticks": labels,
         "series": [
             {"label": "SHARES CODEWORD 1", "ys": [r["nn1"] for r in rows],
              "marker": "square", "dash": 0},
             {"label": "SHARES CODEWORDS 1 TO %d" % (LEVELS - 1),
              "ys": [r["nn2"] for r in rows], "marker": "open", "dash": 6},
             {"label": "RANDOM UNIQUE IDS, K=%d" % HASH_K,
              "ys": [hash_nn2] * len(rows), "marker": None, "dash": 3}]},
    ]
    png_plot.draw_figure(path, "TOY ON SYNTHETIC DATA. RESIDUAL K-MEANS SEMANTIC IDS",
                         panels)


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(out_dir, exist_ok=True)

    items = st.make_items(N_ITEMS, DIM, N_TOP, N_SUB, SEED)
    nn = st.nearest_neighbors(items)
    rows = run_sweep(items, nn)
    hash_ids = st.random_unique_ids(N_ITEMS, HASH_K, LEVELS, SEED)
    hash_coll = st.collision_rate(hash_ids)
    hash_nn2 = st.nn_prefix_rate(hash_ids, nn, LEVELS - 1)

    print("Toy illustration on synthetic data: %d items, dim %d, %d codewords per ID"
          % (N_ITEMS, DIM, LEVELS))
    print("Residual k-means Semantic IDs, sweep of codebook size K")
    print("   K  collision  max_group  level1_used  nn_shares_1  nn_shares_1to%d"
          % (LEVELS - 1))
    for r in rows:
        print("%4d  %9.3f  %9d  %11.2f  %11.3f  %15.3f"
              % (r["k"], r["coll"], r["maxgrp"], r["used1"], r["nn1"], r["nn2"]))
    print("Random unique IDs (K=%d): collision %.3f, nn_shares_1to%d %.3f"
          % (HASH_K, hash_coll, LEVELS - 1, hash_nn2))

    row16 = next(r for r in rows if r["k"] == 16)
    results = {"n_items": N_ITEMS}
    for r in rows:
        results["coll_K%d" % r["k"]] = round(r["coll"], 4)
    for r in rows:
        results["nn2_K%d" % r["k"]] = round(r["nn2"], 4)
    results["nn1_K16"] = round(row16["nn1"], 4)
    results["maxgrp_K16"] = row16["maxgrp"]
    results["nn2_hash_K16"] = round(hash_nn2, 4)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_path = os.path.join(out_dir, "figure.png")
    try:
        plot_matplotlib(fig_path, rows, hash_nn2)
        how = "matplotlib"
    except Exception as exc:  # matplotlib or numpy missing, or a plotting error
        print("matplotlib not usable (%s). Using built-in PNG writer." % type(exc).__name__)
        plot_fallback(fig_path, rows, hash_nn2)
        how = "built-in writer"
    print("Wrote results/results.json and results/figure.png (%s) in %.1f s"
          % (how, time.time() - t0))


if __name__ == "__main__":
    main()
