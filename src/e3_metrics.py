#!/usr/bin/env python3
"""E3 metrics (PDF Section 7.2) and the alignment figure.

    python src/e3_metrics.py --tier 0
    python src/e3_metrics.py --tier 1 --metrics motif_creation transferability

The scoring functions are importable so the Ledidi extension is scored with
exactly this code (handoff: "share the metric code"):

    from e3_metrics import score_method
    row = score_method(cf_seqs, orig_seqs, p_seed1, p_seed2, meme_path)

Definitions follow Section 7.2:
  % valid          fraction of the k returned CFs that are unique AND in the target class
  sparsity         Hamming distance to the original; median, IQR, and d_H / L
  proximity        1 - d_H / L, plus the change in GC content
  diversity        mean pairwise Hamming distance among the k CFs for one input
  motif creation   fraction of VALID CFs where FIMO reports a hit absent in the original
  transferability  fraction of valid CFs also called positive by the second-seed model

FIMO is thresholded on p-values at 1e-4 (memelite's default). memelite does not
compute q-values; we do not apply Benjamini-Hochberg, and the report says so.
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from memelite import fimo

from data import load_splits, onehot
from counterfactuals import BASES, WINDOW, L

P_THRESH = 1e-4
COLORS = {"gradient": "#257de0", "genetic": "#f47230", "greedy": "#00b894"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888"})


def seq_to_int(s):
    idx = {b: i for i, b in enumerate(BASES)}
    return np.array([idx[c] for c in s], dtype=np.int8)


def gc_content(seqs):
    """Fraction of G or C, per sequence."""
    return np.isin(seqs, [1, 2]).mean(axis=1)


def fimo_best_p(seqs, meme_path):
    """Best (smallest) FIMO p-value per sequence; np.nan when there is no hit.

    Returns (best_p, n_hits) each of length len(seqs).
    """
    X = onehot(seqs).astype(np.float32)
    hits = fimo(meme_path, X, threshold=P_THRESH)
    best = np.full(len(seqs), np.nan)
    n = np.zeros(len(seqs), dtype=int)
    for dfm in hits:                      # one frame per motif
        if not len(dfm):
            continue
        g = dfm.groupby("sequence_name")["p-value"]
        for i, p in g.min().items():
            i = int(i)
            best[i] = p if np.isnan(best[i]) else min(best[i], p)
        for i, c in g.count().items():
            n[int(i)] += int(c)
    return best, n


def hamming(a, b):
    return int((a != b).sum())


def score_method(cf_seqs, cf_input_id, orig_seqs, p1, p2, meme_path, n_inputs, k):
    """The full Section 7.2 row for one method.

    cf_seqs      (m, L) int8 counterfactuals
    cf_input_id  (m,)   which query each came from
    orig_seqs    (n_inputs, L) int8 originals, indexed by input id
    p1, p2       (m,) P(bound) under the generating model and the second-seed model
    Returns (summary dict, per-CF DataFrame).
    """
    orig_for_cf = orig_seqs[cf_input_id]
    d_h = (cf_seqs != orig_for_cf).sum(axis=1)

    # Valid = in the target class AND unique among that input's counterfactuals.
    in_class = p1 >= 0.5
    seen, unique = set(), np.zeros(len(cf_seqs), dtype=bool)
    for j, (i, s) in enumerate(zip(cf_input_id, cf_seqs)):
        key = (int(i), s.tobytes())
        unique[j] = key not in seen
        seen.add(key)
    valid = in_class & unique

    # FIMO on originals and counterfactuals.
    p_orig_all, n_orig_all = fimo_best_p(orig_seqs, meme_path)
    p_cf, n_cf = fimo_best_p(cf_seqs, meme_path)
    orig_had_hit = n_orig_all[cf_input_id] > 0
    created = (n_cf > 0) & ~orig_had_hit

    per_cf = pd.DataFrame({
        "input_id": cf_input_id, "n_edits": d_h, "valid": valid, "in_class": in_class,
        "unique": unique, "p_seed1": p1, "p_seed2": p2,
        "gc_change": gc_content(cf_seqs) - gc_content(orig_for_cf),
        "fimo_hits": n_cf, "fimo_best_p": p_cf,
        "fimo_best_p_original": p_orig_all[cf_input_id],
        "motif_created": created, "transfers": p2 >= 0.5,
    })
    v = per_cf[per_cf.valid]

    # Diversity: mean pairwise Hamming among one input's valid counterfactuals.
    div = []
    for i, grp in v.groupby("input_id"):
        s = cf_seqs[grp.index.to_numpy()]
        if len(s) > 1:
            div.append(np.mean([hamming(s[a], s[b])
                                for a in range(len(s)) for b in range(a + 1, len(s))]))
    # Drop in best-hit p-value, on the log10 scale; originals with no hit get the
    # threshold as a floor, so the drop is a conservative lower bound.
    po = np.where(np.isnan(v.fimo_best_p_original), P_THRESH, v.fimo_best_p_original)
    pc = np.where(np.isnan(v.fimo_best_p), P_THRESH, v.fimo_best_p)
    log_drop = np.log10(po) - np.log10(pc)
    # Over all valid CFs the median drop is 0 whenever most of them create nothing,
    # which says more about the creation rate than about the hits. Report it again
    # over just the CFs that did create a motif, where it measures hit strength.
    created_mask = v.motif_created.to_numpy()
    drop_created = log_drop[created_mask]
    # A CF whose original ALREADY had a hit can never count as "created", so it
    # dilutes the rate. Report the eligible-only rate beside it.
    eligible = ~orig_had_hit[valid]

    summary = {
        "n_inputs": int(n_inputs), "k": int(k), "n_returned": int(len(per_cf)),
        "pct_valid": round(100 * valid.sum() / (n_inputs * k), 1),
        "pct_in_class": round(100 * in_class.mean(), 1),
        "pct_unique": round(100 * unique.mean(), 1),
        "sparsity_median_edits": float(v.n_edits.median()),
        "sparsity_iqr": [float(v.n_edits.quantile(.25)), float(v.n_edits.quantile(.75))],
        "window_fraction_rewritten": round(float(v.n_edits.median()) / (WINDOW[1] - WINDOW[0]), 3),
        "proximity_1_minus_dh_over_L": round(1 - float(v.n_edits.median()) / L, 3),
        "gc_change_median": round(float(v.gc_change.median()), 4),
        "gc_change_iqr": [round(float(v.gc_change.quantile(.25)), 4),
                          round(float(v.gc_change.quantile(.75)), 4)],
        "diversity_mean_pairwise_hamming": round(float(np.mean(div)), 2) if div else None,
        "motif_creation_rate_pct": round(100 * float(v.motif_created.mean()), 1),
        "motif_creation_rate_eligible_pct": round(
            100 * float(v.motif_created.to_numpy()[eligible].mean()), 1) if eligible.any() else None,
        "originals_with_existing_hit_pct": round(100 * float(orig_had_hit[valid].mean()), 1),
        "log10_pvalue_drop_median": round(float(np.median(log_drop)), 2),
        "log10_pvalue_drop_median_when_created": round(float(np.median(drop_created)), 2)
                                                 if created_mask.any() else None,
        "transferability_pct": round(100 * float(v.transfers.mean()), 1),
    }
    return summary, per_cf


def alignment_figure(path, orig, cfs, edited, p1, fimo_rows, title, window=WINDOW):
    """Original above its counterfactuals, edits marked, FIMO hits annotated."""
    lo, hi = window
    view = slice(max(0, lo - 4), min(L, hi + 4))
    n = len(cfs) + 1
    fig, ax = plt.subplots(figsize=(8.4, 0.52 * n + 1.3))
    xs = np.arange(view.start, view.stop)
    rows = [("original", orig, None, None)] + [
        (f"CF {i}  P={p:.2f}", c, e, f) for i, (c, e, p, f) in enumerate(zip(cfs, edited, p1, fimo_rows))]
    for r, (label, seq, ed, fr) in enumerate(rows):
        y = n - 1 - r
        for x in xs:
            changed = ed is not None and x in ed
            ax.text(x, y, BASES[seq[x]], ha="center", va="center", fontsize=6.5,
                    family="monospace", weight="bold" if changed else "normal",
                    color="#ffffff" if changed else "#444")
            if changed:
                ax.add_patch(plt.Rectangle((x - .5, y - .42), 1, .84, color="#257de0", zorder=-1))
        ax.text(view.start - 1.5, y, label, ha="right", va="center", fontsize=7.5)
        if fr is not None and fr:
            for (s, e, strand, pv) in fr:
                ax.add_patch(plt.Rectangle((s - .5, y - .5), e - s, 1.0, fill=False,
                                           edgecolor="#00b894", lw=1.4, zorder=3))
            # Label in the right margin, not above the box: above would collide
            # with the row overhead once two adjacent rows both have a hit.
            s, e, strand, pv = min(fr, key=lambda h: h[3])
            ax.text(view.stop + .5, y, f"FIMO {strand} p={pv:.0e}",
                    ha="left", va="center", fontsize=6.5, color="#00896f")
    ax.axvline(lo - .5, color="#bbb", lw=1, ls="--")
    ax.axvline(hi - .5, color="#bbb", lw=1, ls="--")
    ax.set_xlim(view.start - 9, view.stop + 11)
    ax.set_ylim(-.8, n - .2)
    ax.set_yticks([]); ax.set_xlabel("position (dashed lines mark the editable window)")
    ax.set_title(title, fontsize=9, loc="left")
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, choices=(0, 1), default=0)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--meme", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--metrics", nargs="+", default=None,
                    help="subset of columns to keep (Tier 1 reports only two)")
    ap.add_argument("--fig-seed", type=int, default=0, help="seed for the random example figure")
    args = ap.parse_args()

    tag = f"tier{args.tier}"
    d = args.dir or f"results/e3/{tag}"
    meme = args.meme or ("data/gata1_tier0.meme" if args.tier == 0 else "tier1_CTCF_K562.meme")
    data = args.data or ("data/tier0.npz" if args.tier == 0 else None)
    cfg = json.load(open(f"{d}/run_config.json"))

    queries = pd.read_csv(f"{d}/queries.csv")
    orig_seqs = np.stack([seq_to_int(s) for s in queries.sequence])

    table, per_cf_all = {}, {}
    for method in ("gradient", "genetic", "greedy"):
        path = f"{d}/cfs_{method}.csv"
        if not os.path.exists(path):
            continue
        cf = pd.read_csv(path)
        cf_seqs = np.stack([seq_to_int(s) for s in cf.sequence])
        summary, per_cf = score_method(
            cf_seqs, cf.input_id.to_numpy(), orig_seqs,
            cf.p_seed1.to_numpy(), cf.p_seed2.to_numpy(), meme,
            n_inputs=cfg["n_inputs"], k=cfg["total_CFs"])
        summary["seconds_per_query"] = cfg["timings"][method]["seconds_per_query"]
        table[method] = summary
        per_cf_all[method] = per_cf
        per_cf.to_csv(f"{d}/per_cf_{method}.csv", index=False, float_format="%.6g")
        print(f"{method:9s} valid {summary['pct_valid']:5.1f}%  "
              f"edits {summary['sparsity_median_edits']:.0f}  "
              f"div {summary['diversity_mean_pairwise_hamming']}  "
              f"motif {summary['motif_creation_rate_pct']:5.1f}%  "
              f"transfer {summary['transferability_pct']:5.1f}%  "
              f"{summary['seconds_per_query']:.2f}s")

    tb = pd.DataFrame(table).T
    if args.metrics:
        tb = tb[[c for c in args.metrics if c in tb.columns]]
    tb.to_csv(f"{d}/e3_metrics.csv", float_format="%.4g")
    json.dump(table, open(f"{d}/e3_metrics.json", "w"), indent=2)

    # Alignment figure for one RANDOMLY chosen input (not cherry-picked), per method.
    rng = np.random.default_rng(args.fig_seed)
    for method, per_cf in per_cf_all.items():
        v = per_cf[per_cf.valid]
        if not len(v):
            continue
        iid = int(rng.choice(v.input_id.unique()))
        grp = v[v.input_id == iid]
        cf = pd.read_csv(f"{d}/cfs_{method}.csv").loc[grp.index]
        cfs = np.stack([seq_to_int(s) for s in cf.sequence])
        edited = [set(map(int, str(e).split(";"))) if str(e) and str(e) != "nan" else set()
                  for e in cf.edited_positions]
        rows = []
        for s in cfs:
            hits = fimo(meme, onehot(s[None]).astype(np.float32), threshold=P_THRESH)
            # iterrows, not itertuples: pandas renames "p-value" to a positional
            # field in a namedtuple, so attribute access would silently break.
            rows.append([(int(r["start"]), int(r["end"]), r["strand"], r["p-value"])
                         for dfm in hits for _, r in dfm.iterrows()])
        alignment_figure(f"{d}/alignment_{method}.png", orig_seqs[iid], cfs, edited,
                         grp.p_seed1.to_numpy(), rows,
                         f"{tag} {method}: input {iid} (randomly chosen, seed {args.fig_seed}) "
                         f"and its {len(cfs)} counterfactuals")
    print(f"wrote {d}/e3_metrics.csv, e3_metrics.json, per_cf_*.csv, alignment_*.png")


if __name__ == "__main__":
    main()
