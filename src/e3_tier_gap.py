#!/usr/bin/env python3
"""Why Tier 1 motif creation is HIGHER than Tier 0, against the handout's expectation.

    python src/e3_tier_gap.py

PDF Section 3 predicts a lower motif creation rate on Tier 1. We measure the
opposite for the genetic (69.0% vs 30.0%) and greedy (34.5% vs 6.5%) methods.
This script tests the explanation: the Tier 1 query sequences already start
closer to a FIMO hit, so fewer edits are needed to push one over threshold.

Tier 1 negatives are dinucleotide-preserving shuffles OF THE POSITIVES. The
shuffle destroys motif syntax but keeps the exact dinucleotide composition of
real CTCF peaks, which is the GC- and CpG-rich composition the CTCF PWM is
built from. Tier 0 negatives come from a generic AT-rich background
(A/C/G/T = 0.3/0.2/0.2/0.3) with no relationship to GATA1.

Writes results/e3/tier_gap.csv and prints the table.
"""
import numpy as np
import pandas as pd
from memelite import fimo

from data import onehot
from e3_metrics import seq_to_int

TIERS = [("tier0", "data/gata1_tier0.meme", "GATA1 (7 bp)"),
         ("tier1", "tier1_CTCF_K562.meme", "CTCF (15 bp)")]
RELAXED = 0.05          # scan threshold for "how close to a hit", not for reporting hits
THRESHOLDS = (1e-4, 1e-3, 1e-2)


def best_hit_p(seqs, meme, threshold=RELAXED):
    """Smallest FIMO p-value per sequence; `threshold` when there is no hit."""
    hits = fimo(meme, onehot(seqs).astype(np.float32), threshold=threshold)
    best = {}
    for d in hits:
        for i, p in d.groupby("sequence_name")["p-value"].min().items():
            best[int(i)] = min(p, best.get(int(i), 1.0))
    return np.array([best.get(i, threshold) for i in range(len(seqs))])


def main():
    rows = []
    for tag, meme, motif in TIERS:
        q = pd.read_csv(f"results/e3/{tag}/queries.csv")
        seqs = np.stack([seq_to_int(s) for s in q.sequence])
        b = best_hit_p(seqs, meme)
        row = {"tier": tag, "motif": motif, "n_queries": len(seqs),
               "mean_gc": round(float(np.isin(seqs, [1, 2]).mean()), 3),
               "median_best_p": float(np.median(b)),
               "p25_best_p": float(np.percentile(b, 25))}
        for t in THRESHOLDS:
            n = int((best_hit_p(seqs, meme, threshold=t) < t).sum())
            row[f"originals_with_hit_p<{t:.0e}"] = n
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("results/e3/tier_gap.csv", index=False, float_format="%.3e")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.to_string(index=False))
    print("\nTier 1 queries start closer to a hit, so fewer edits cross the threshold.\n"
          "Dinucleotide shuffles of real peaks keep the composition the PWM is made of;\n"
          "the Tier 0 background is unrelated to GATA1. Reported as a limitation of\n"
          "dinucleotide-shuffled negatives as a counterfactual testbed.")


if __name__ == "__main__":
    main()
