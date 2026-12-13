#!/usr/bin/env python3
"""E4.1: edit-attribution overlap, precision@k with a random-position control.

    python src/overlap.py            # needs results/e4/pos_*_queries.npy (e4_attributions.py)

Definition (state this in the report). For one counterfactual with edited set E:
    precision@k = |E intersect TopK| / min(k, |E|)
where TopK is the k positions inside the 41 bp window with the largest |attribution|
of the ORIGINAL sequence. Normalising by min(k, |E|) keeps the score in [0, 1] for
sparse counterfactuals: a 2-edit greedy counterfactual cannot reach 5/5.

Random control: a uniformly random k-subset of the window. Its expectation is exact:
    E[precision@k] = max(k, |E|) / 41
so no sampling noise. A dense method (26 of 41 positions edited) has control 0.63 and
a precision near it carries no signal. ALWAYS read precision next to the control, and
read the difference (precision - control), which is what the figure shows.

Counterfactuals: only valid (P(bound) >= 0.5) and unique ones by default, matching Table 3 of the
report; --all-cfs reproduces the earlier run over every returned row.

Per-input averages are taken first (the 4 CFs of one input are not independent), then
the mean and a 95% bootstrap CI are taken over inputs.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from e4_common import (E3_DIR, E4_DIR, METHODS, ATTRS, WINDOW, W, load_cfs, load_pos_scores,
                       topk_window, boot_ci)

KS = (5, 10)


def per_cf_rows(method, cfs, scores, attr, k, valid_only=True):
    """One row per counterfactual. By default only VALID (P(bound) >= 0.5 under the seed-1
    model) and UNIQUE (per input) counterfactuals are used, the same ones Table 3 of the
    report counts as valid. --all-cfs keeps every returned row, including CFs that did not
    flip the label (greedy stops when no substitution helps) and duplicates."""
    if valid_only:
        cfs = cfs[cfs.p_seed1 >= 0.5].drop_duplicates(subset=["input_id", "sequence"])
    rows = []
    for _, r in cfs.iterrows():
        E = r["edited"]
        if not E:
            continue
        assert all(WINDOW[0] <= p < WINDOW[1] for p in E), "edit outside the editable window"
        top = set(topk_window(scores[int(r["input_id"])], k).tolist())
        # DISTINCT positions. Greedy can revisit a position in a later round (A->C, then
        # C->G), so edited_positions reads e.g. "67;67" for 4 of the 200 greedy CFs while
        # the counterfactual differs from its input at one position. len() of the list
        # would inflate min(k, n) and understate precision for exactly those CFs.
        n = len(set(E))
        rows.append(dict(method=method, attribution=attr, k=k, input_id=int(r["input_id"]),
                         cf_id=int(r["cf_id"]), n_edits=n,
                         precision=len(top & set(E)) / min(k, n),
                         control=max(k, n) / W))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3", default=E3_DIR)
    ap.add_argument("--e4", default=E4_DIR)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--all-cfs", action="store_true",
                    help="use every returned counterfactual, valid or not, duplicates included")
    args = ap.parse_args()
    os.makedirs(args.e4, exist_ok=True)
    pos = load_pos_scores(args.e4)

    rows = []
    for m in args.methods:
        cfs = load_cfs(m, args.e3)
        for a in ATTRS:
            for k in KS:
                rows += per_cf_rows(m, cfs, pos[a], a, k, valid_only=not args.all_cfs)
    per_cf = pd.DataFrame(rows)
    per_cf.to_csv(f"{args.e4}/overlap_per_cf.csv", index=False, float_format="%.6f")

    summ = []
    for (m, a, k), g in per_cf.groupby(["method", "attribution", "k"], sort=False):
        inp = g.groupby("input_id").agg(p=("precision", "mean"), c=("control", "mean"))
        pm, plo, phi = boot_ci(inp.p)
        cm = float(inp.c.mean())
        dm, dlo, dhi = boot_ci(inp.p - inp.c)
        summ.append(dict(method=m, attribution=a, k=k, n_inputs=len(inp), n_cfs=len(g),
                         median_edits=float(g.n_edits.median()),
                         precision=pm, ci_lo=plo, ci_hi=phi, control=cm,
                         diff=dm, diff_ci_lo=dlo, diff_ci_hi=dhi))
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{args.e4}/overlap_summary.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ.round(3).to_string(index=False))

    # figure: precision@k (solid) next to its control (hatched), one panel per attribution
    fig, axes = plt.subplots(1, len(ATTRS), figsize=(10, 3.6), sharey=True)
    methods = [m for m in args.methods if m in set(summ.method)]
    x = np.arange(len(methods))
    for ax, a in zip(np.atleast_1d(axes), ATTRS):
        for j, k in enumerate(KS):
            s = summ[(summ.attribution == a) & (summ.k == k)].set_index("method").reindex(methods)
            off = (j - 0.5) * 0.38
            col = f"C{j}"
            err = np.vstack([s.precision - s.ci_lo, s.ci_hi - s.precision])
            ax.bar(x + off - 0.09, s.precision, 0.17, yerr=err, color=col, label=f"precision@{k}", capsize=2)
            ax.bar(x + off + 0.09, s.control, 0.17, color="white", edgecolor=col, hatch="//",
                   label=f"random control @{k}")
        ax.set_xticks(x); ax.set_xticklabels(methods)
        ax.set_title(f"edits vs top-k by {a.upper() if a == 'ism' else 'DeepLIFT'}")
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("precision@k")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{args.e4}/overlap_precision.png", dpi=200)
    print(f"wrote {args.e4}/overlap_summary.csv, overlap_per_cf.csv, overlap_precision.png")


if __name__ == "__main__":
    main()