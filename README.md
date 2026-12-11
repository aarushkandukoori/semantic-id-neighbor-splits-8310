# Collisions and Neighbor Splits in Top-Down Semantic IDs

A toy sweep on synthetic embeddings showing how the codebook size of residual k-means Semantic IDs trades full-ID collisions against how often nearest neighbors keep the same ID prefix.

Inspired by Woldemariam et al., Exploring Bottom-Up Clustering for Creating Semantic IDs (arXiv:2609.08310). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/semantic-id-neighbor-splits-8310/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of synthetic items (count) | 1500 |
| Share of items with a colliding full ID, K = 4 (fraction) | 0.9993 |
| Share of items with a colliding full ID, K = 8 (fraction) | 0.972 |
| Share of items with a colliding full ID, K = 16 (fraction) | 0.8827 |
| Share of items with a colliding full ID, K = 32 (fraction) | 0.4027 |
| Nearest neighbor shares first two codewords, K = 4 (fraction) | 0.9867 |
| Nearest neighbor shares first two codewords, K = 8 (fraction) | 0.944 |
| Nearest neighbor shares first two codewords, K = 16 (fraction) | 0.8807 |
| Nearest neighbor shares first two codewords, K = 32 (fraction) | 0.6907 |
| Nearest neighbor shares first codeword, K = 16 (fraction) | 0.9987 |
| Largest collision group, K = 16 (items) | 36 |
| Random unique IDs: neighbor shares two codewords (fraction) | 0.002 |

- In this toy run on 1500 synthetic items, a small codebook (K = 4) left almost every item colliding: 0.999 of items shared their full ID with another item, and the largest collision group held 139 items.
- Raising the codebook size to K = 32 cut the collision share to 0.403 and the largest group to 10, but an item and its nearest neighbor then shared the first two codewords only 0.691 of the time, down from 0.987 at K = 4.
- The first codeword stayed shared with the nearest neighbor almost always across the sweep, from 1.000 at K = 4 to 0.995 at K = 32. So most of the neighbor splits in this run happened at the second level.
- As a reference, random unique IDs at K = 16 never collided (0.000), but an item and its nearest neighbor shared the first two codewords only 0.002 of the time, against 0.881 for residual k-means IDs at K = 16.

## Limits

- This is a toy illustration on synthetic embeddings (1500 items, dimension 8, a two-level cluster structure) that the script generates itself, not real item data or the paper's data.
- It uses one fixed seed and plain residual k-means, so the numbers could shift with other seeds, data or clustering settings.
- It does not implement or test the paper's method, and its numbers should not be compared to any published result.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
