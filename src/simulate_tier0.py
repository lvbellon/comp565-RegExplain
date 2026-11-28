#!/usr/bin/env python3
"""Tier 0 simulation: background DNA with embedded GATA1 motifs (PDF Section 3).

    python src/simulate_tier0.py --seed 0 --out data/tier0.npz      # main dataset
    python src/simulate_tier0.py --seed 1 --out data/tier0_sim1.npz # independent dataset for the seed-2 model

Each run writes
    <out>              seqs int8 (N, 101) A,C,G,T = 0,1,2,3
                       y    float32 (N,)   1 if any GATA1 instance was embedded
                       split <U5 (N,)      "train" / "val" / "test" (80/10/10, stratified)
                       mask int8 (N, 101)  1 at embedded motif positions (E2 ground truth)
                       starts int16 (N, 3) start of each embedded instance, -1 if unused
    data/gata1_tier0.meme   the same matrix in MEME format, for FIMO (evaluation only)
    results/e1/tier0_checks_seed<seed>.json   information content and PWM-scan ceiling

Instances are embedded on the forward strand only. The model never sees the
matrix; it only sees the sampled sequences and the labels.
"""
import argparse, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

L = 101
BACKGROUND = np.array([0.3, 0.2, 0.2, 0.3])  # A, C, G, T
# 7-position GATA1 matrix from PDF Section 3, rows = positions, columns = ACGT.
# Consensus TGATAAG, about 8.5 bits against the background above.
GATA1 = np.array([
    [0.10, 0.05, 0.05, 0.80],
    [0.03, 0.03, 0.91, 0.03],
    [0.91, 0.03, 0.03, 0.03],
    [0.03, 0.03, 0.03, 0.91],
    [0.91, 0.03, 0.03, 0.03],
    [0.88, 0.04, 0.04, 0.04],
    [0.05, 0.05, 0.85, 0.05],
])
W = GATA1.shape[0]


def information_content(pfm=GATA1, bg=BACKGROUND):
    """sum over positions and bases of P * log2(P / background)."""
    return float(np.sum(pfm * np.log2(pfm / bg[None, :])))


def log_odds(pfm=GATA1, bg=BACKGROUND):
    return np.log2(pfm / bg[None, :])


def best_window_score(seqs, pfm=GATA1, bg=BACKGROUND):
    """Max log-odds score over all W-mer windows, per sequence (forward strand)."""
    lo = log_odds(pfm, bg)                       # (W, 4)
    n, Ls = seqs.shape
    scores = np.zeros((n, Ls - W + 1))
    for j in range(W):
        scores += lo[j][seqs[:, j:Ls - W + 1 + j]]
    return scores.max(axis=1)


def sample_positions(rng, k):
    """k non-overlapping start positions for a W-wide motif in a length-L sequence."""
    while True:
        starts = np.sort(rng.choice(L - W + 1, size=k, replace=False))
        if k == 1 or np.all(np.diff(starts) >= W):
            return starts


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    seqs = rng.choice(4, size=(n, L), p=BACKGROUND).astype(np.int8)
    y = np.zeros(n, dtype=np.float32)
    y[rng.permutation(n)[: n // 2]] = 1.0
    mask = np.zeros((n, L), dtype=np.int8)
    starts_out = np.full((n, 3), -1, dtype=np.int16)
    for i in np.flatnonzero(y):
        k = rng.integers(1, 4)  # 1, 2 or 3 instances
        for m, s in enumerate(sample_positions(rng, k)):
            inst = np.array([rng.choice(4, p=GATA1[j]) for j in range(W)], dtype=np.int8)
            seqs[i, s:s + W] = inst
            mask[i, s:s + W] = 1
            starts_out[i, m] = s
    # Stratified 80/10/10 split.
    split = np.empty(n, dtype="<U5")
    for label in (0.0, 1.0):
        idx = rng.permutation(np.flatnonzero(y == label))
        a, b = int(0.8 * len(idx)), int(0.9 * len(idx))
        split[idx[:a]], split[idx[a:b]], split[idx[b:]] = "train", "val", "test"
    return seqs, y, split, mask, starts_out


def write_meme(path, pfm=GATA1, bg=BACKGROUND):
    with open(path, "w") as f:
        f.write("MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n")
        f.write("Background letter frequencies\n")
        f.write(" ".join(f"{b} {p:.2f}" for b, p in zip("ACGT", bg)) + "\n\n")
        f.write(f"MOTIF GATA1_tier0 GATA1\n")
        f.write(f"letter-probability matrix: alength= 4 w= {len(pfm)} nsites= 100 E= 0\n")
        for row in pfm:
            f.write(" " + "  ".join(f"{p:.6f}" for p in row) + "\n")
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", default="data/tier0.npz")
    ap.add_argument("--meme", default="data/gata1_tier0.meme")
    ap.add_argument("--checks-dir", default="results/e1")
    args = ap.parse_args()

    ic = information_content()
    print(f"GATA1 information content: {ic:.2f} bits (spec: about 8.5, must be >= 8)")
    assert ic >= 8.0, "motif too degenerate; fix the matrix, not the model"

    seqs, y, split, mask, starts = simulate(args.n, args.seed)
    score = best_window_score(seqs)
    ceiling = {s: float(roc_auc_score(y[split == s], score[split == s]))
               for s in ("train", "val", "test")}
    ceiling["all"] = float(roc_auc_score(y, score))
    print(f"PWM-scan ceiling AUROC: all {ceiling['all']:.3f}, test {ceiling['test']:.3f} (must be >= 0.9)")
    assert ceiling["all"] >= 0.9, "ceiling below 0.9; fix the matrix, not the model"

    for d in (os.path.dirname(args.out), os.path.dirname(args.meme), args.checks_dir):
        if d:
            os.makedirs(d, exist_ok=True)
    np.savez_compressed(args.out, seqs=seqs, y=y, split=split, mask=mask, starts=starts)
    write_meme(args.meme)

    counts = {s: {"n": int((split == s).sum()), "positives": int(y[split == s].sum())}
              for s in ("train", "val", "test")}
    n_inst = (starts >= 0).sum(1)[y == 1]
    checks = {
        "seed": args.seed, "n": args.n, "L": L, "background_ACGT": BACKGROUND.tolist(),
        "information_content_bits": ic, "pwm_scan_ceiling_auroc": ceiling,
        "splits": counts,
        "instances_per_positive": {str(k): int((n_inst == k).sum()) for k in (1, 2, 3)},
        "gc_positives": float(np.isin(seqs[y == 1], [1, 2]).mean()),
        "gc_negatives": float(np.isin(seqs[y == 0], [1, 2]).mean()),
    }
    path = os.path.join(args.checks_dir, f"tier0_checks_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump(checks, f, indent=2)
    for s, c in counts.items():
        print(f"{s:6s} n={c['n']:6d}  positives={c['positives']:6d}")
    print(f"wrote {args.out}, {args.meme}, {path}")


if __name__ == "__main__":
    main()
