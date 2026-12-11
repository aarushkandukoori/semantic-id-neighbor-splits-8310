"""Toy illustration on synthetic data: top-down Semantic IDs by residual k-means.

Inspired by Woldemariam et al., Exploring Bottom-Up Clustering for Creating
Semantic IDs (arXiv:2609.08310).

This module does not implement the paper's method. It builds Semantic IDs with
plain residual k-means, a common top-down construction, and provides simple
diagnostics for two issues named in the paper's abstract: identifiers that are
not unique, and loss of local structure from the embedding space.

Everything here is pure Python standard library, so it runs without installs.
"""

import random
from collections import Counter


def make_items(n_items, dim, n_top, n_sub, seed):
    """Make synthetic item embeddings with a two-level cluster structure.

    There are n_top coarse groups. Each has n_sub fine groups around it, and
    each item is a small Gaussian perturbation of one fine group center.
    All scales are toy choices.
    """
    rng = random.Random(seed)
    tops = [[rng.gauss(0.0, 4.0) for _ in range(dim)] for _ in range(n_top)]
    subs = []
    for t in tops:
        for _ in range(n_sub):
            subs.append([v + rng.gauss(0.0, 1.5) for v in t])
    items = []
    for _ in range(n_items):
        center = subs[rng.randrange(len(subs))]
        items.append([v + rng.gauss(0.0, 0.5) for v in center])
    return items


def sqdist(a, b):
    """Squared Euclidean distance between two equal-length lists."""
    s = 0.0
    for x, y in zip(a, b):
        d = x - y
        s += d * d
    return s


def _kmeans_pp_init(points, k, rng):
    """k-means++ seeding with a seeded random generator."""
    n = len(points)
    centers = [list(points[rng.randrange(n)])]
    d2 = [sqdist(p, centers[0]) for p in points]
    while len(centers) < k:
        total = sum(d2)
        if total <= 0.0:
            idx = rng.randrange(n)
        else:
            r = rng.random() * total
            acc = 0.0
            idx = n - 1
            for i, w in enumerate(d2):
                acc += w
                if acc >= r:
                    idx = i
                    break
        c = list(points[idx])
        centers.append(c)
        d2 = [min(old, sqdist(p, c)) for old, p in zip(d2, points)]
    return centers


def kmeans(points, k, rng, iters=20):
    """Plain Lloyd k-means. Returns (centers, assignment list)."""
    n = len(points)
    dim = len(points[0])
    k = min(k, n)
    centers = _kmeans_pp_init(points, k, rng)
    assign = [-1] * n
    for _ in range(iters):
        changed = 0
        for i, p in enumerate(points):
            best_j = 0
            best_d = float("inf")
            for j, c in enumerate(centers):
                d = sqdist(p, c)
                if d < best_d:
                    best_j = j
                    best_d = d
            if assign[i] != best_j:
                assign[i] = best_j
                changed += 1
        if changed == 0:
            break
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for p, a in zip(points, assign):
            counts[a] += 1
            s = sums[a]
            for t in range(dim):
                s[t] += p[t]
        for j in range(k):
            if counts[j]:
                centers[j] = [v / counts[j] for v in sums[j]]
            # an empty cluster keeps its old center
    return centers, assign


def residual_kmeans_ids(items, k, levels, seed):
    """Top-down Semantic IDs: k-means on the vectors, then on the residuals.

    Level 1 clusters the embeddings. Each later level clusters what is left
    after subtracting the chosen center at the previous level. The ID of an
    item is the tuple of chosen center indices, one per level.
    """
    rng = random.Random(seed)
    resid = [list(p) for p in items]
    codes = [[] for _ in items]
    for _ in range(levels):
        centers, assign = kmeans(resid, k, rng)
        for i, a in enumerate(assign):
            codes[i].append(a)
            c = centers[a]
            resid[i] = [x - y for x, y in zip(resid[i], c)]
    return [tuple(c) for c in codes]


def random_unique_ids(n, k, levels, seed):
    """Unique but arbitrary IDs (like a hash): distinct random integers in
    base k, written as `levels` digits. Used only as a reference point."""
    if k ** levels < n:
        raise ValueError("k ** levels must be at least n for unique IDs")
    rng = random.Random(seed)
    nums = rng.sample(range(k ** levels), n)
    ids = []
    for v in nums:
        digits = []
        for _ in range(levels):
            digits.append(v % k)
            v //= k
        ids.append(tuple(reversed(digits)))
    return ids


def nearest_neighbors(items):
    """Index of each item's nearest other item (exact, O(n^2))."""
    n = len(items)
    best_d = [float("inf")] * n
    best_j = [-1] * n
    for i in range(n):
        a = items[i]
        for j in range(i + 1, n):
            d = sqdist(a, items[j])
            if d < best_d[i]:
                best_d[i] = d
                best_j[i] = j
            if d < best_d[j]:
                best_d[j] = d
                best_j[j] = i
    return best_j


def collision_rate(ids):
    """Share of items whose full ID is also held by some other item."""
    counts = Counter(ids)
    return sum(1 for s in ids if counts[s] > 1) / len(ids)


def largest_group(ids):
    """Size of the biggest set of items sharing one full ID. An appended
    dedup codeword would need at least this many values."""
    return max(Counter(ids).values())


def codes_used(ids, level):
    """Number of distinct codewords used at one level (0-based)."""
    return len(set(s[level] for s in ids))


def nn_prefix_rate(ids, nn, depth):
    """Share of items whose nearest embedding neighbor has the same first
    `depth` codewords. A simple measure of local structure kept by the IDs."""
    hits = sum(1 for i, j in enumerate(nn) if ids[i][:depth] == ids[j][:depth])
    return hits / len(ids)
