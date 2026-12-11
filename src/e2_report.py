#!/usr/bin/env python3
"""E2 tables and figures: ISM versus DeepLIFT (PDF Sections 5 and 7.1).

    python src/attributions.py      # first, writes results/e2/attr_*.npy
    python src/e2_report.py         # then, this

Writes to results/e2/:
    e2_summary.csv            every metric as median and IQR, one row per method
    e2_per_sequence.csv       the per-sequence values behind that table
    deletion_curves.csv       mean P(bound) against fraction of positions replaced
    motif_auprc.png           ground-truth recovery, with the random control
    agreement.png             per-sequence Spearman, ISM vs DeepLIFT, as a distribution
    deletion.png              deletion curves with the random-position control
    reference_sensitivity.png shuffled vs uniform DeepLIFT reference
    attribution_logo.png      one randomly chosen sequence, motif location marked
    e2_summary.json           the same numbers, plus timings and settings

The four metrics are the PDF Section 7.1 set. Every one of them is reported as a
distribution over sequences, and the two that need a baseline (motif AUPRC and
the deletion curve) are always printed next to their random control.
"""
import json, os, sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logomaker
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import average_precision_score

from data import onehot, load_tier0
from model import load_model
from attributions import dinuc_shuffle, _probs

OUT = "results/e2"
L = 101
COLORS = {"ISM": "#257de0", "DeepLIFT": "#f47230", "DeepLIFT (uniform)": "#8e7cc3", "Random": "#9aa0a6"}
DELETION_FRACTIONS = np.linspace(0.0, 1.0, 21)
DELETION_REPEATS = 10
SEEDS = {"random_control": 566, "deletion_background": 566, "tie_break": 567, "example": 569}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.labelcolor": "#222"})


# ---------------------------------------------------------------- metrics

def motif_auprc(score, mask):
    """Per-sequence average precision of |score| against the ground-truth motif mask."""
    return np.array([average_precision_score(m, np.abs(s)) for s, m in zip(score, mask)])


def per_sequence_spearman(a, b): #correlates the two score vectors within each sequence
    return np.array([spearmanr(x, y).statistic for x, y in zip(a, b)]) #1 means identical rankings, and 0 means unrelated


def auprc_top_copy(score, mask, starts, w=7):
    """Motif AUPRC scored against only the single instance carrying the most attribution.

    The network ends in a global max pool, so its output is driven by the single
    best motif match; an attribution that marks that one copy and ignores the
    others is describing the model correctly. The mask, however, marks every
    embedded instance, so the standard motif AUPRC charges a correct explanation
    for the copies the model never used. This re-scores against the copy the
    attribution actually picked, dropping the other copies from the comparison,
    and separates "the attribution is wrong" from "the metric expects too much".
    """
    out = np.zeros(len(score))
    for i, (sc, mk, st) in enumerate(zip(score, mask, starts)):
        st = st[st >= 0]
        best = st[int(np.argmax([np.abs(sc[s:s + w]).sum() for s in st]))]
        one = np.zeros_like(mk) # create a binary mask for the best instance
        one[best:best + w] = 1
        keep = np.ones(len(mk), dtype=bool) # create a boolean mask to keep only the best instance
        for s in st:
            if s != best: #The other copies are dropped from scoring entirely, so they count neither for nor against.
                keep[s:s + w] = False          # the unused copies are not scored either way
        out[i] = average_precision_score(one[keep], np.abs(sc)[keep]) #AUPRC over the remaining positions.
    return out


def ranked_positions(score, rng):
    """Positions ordered by descending |score|, ties broken at random (not by index).

    Background positions often score exactly 0, and argsort would then delete them
    left to right, which quietly turns the control into a positional effect.
    """
    jitter = rng.random(score.shape) # add a small random value to break ties randomly
    order = np.lexsort((jitter, -np.abs(score)), axis=-1)
    return order


def deletion_curve(model, seqs, score, fractions=DELETION_FRACTIONS,
                   repeats=DELETION_REPEATS, random_order=False, seed=0):
    """Replace the top k fraction of positions with letters from a dinucleotide shuffle.

    Returns (n_seqs, n_fractions) mean P(bound) over `repeats` shuffles. The
    replacement background is a dinucleotide shuffle of the sequence itself, so
    composition is held fixed and only the arrangement is destroyed.
    """
    rng = np.random.default_rng(seed) # random number generator for shuffling the sequences and breaking ties
    n = len(seqs)
    curves = np.zeros((n, len(fractions), repeats), dtype=np.float32) # initialize the array to store the deletion curves
    for r in range(repeats):
        bg = np.stack([dinuc_shuffle(s, rng) for s in seqs])            # (n, L)
        order = (np.stack([rng.permutation(L) for _ in range(n)]) if random_order
                 else ranked_positions(score, rng)) # order the positions by descending |score|, ties broken at random
        for j, f in enumerate(fractions):
            k = int(round(f * L)) # number of positions to replace based on the fraction
            mutated = seqs.copy() # create a copy of the original sequences to mutate
            if k:
                sel = order[:, :k] # select the top k positions to replace
                rows = np.repeat(np.arange(n), k) # repeat the row indices for each sequence
                mutated[rows, sel.ravel()] = bg[rows, sel.ravel()] # replace the selected positions with the shuffled background
            curves[:, j, r] = _probs(model, onehot(mutated)) # compute the mean P(bound) for the mutated sequences
    return curves.mean(axis=2)


def auc(curve, fractions=DELETION_FRACTIONS):
    """Area under the per-sequence deletion curve. Lower is better."""
    return np.trapezoid(curve, fractions, axis=-1)


def iqr(v): # interquartile range, as a list of [25th percentile, 75th percentile]
    return [float(np.percentile(v, 25)), float(np.percentile(v, 75))]


def stat(v): # statistical summary of a vector
    return {"median": float(np.median(v)), "iqr": iqr(v), "mean": float(np.mean(v))}


# ---------------------------------------------------------------- figures

def fig_distribution(path, series, xlabel, title, controls=()): 
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    names = list(series)
    for i, name in enumerate(names):
        v = series[name]
        ax.scatter(v, np.full(len(v), i) + (np.random.default_rng(0).random(len(v)) - 0.5) * 0.28,
                   s=4, alpha=0.35, color=COLORS.get(name, "#555"), linewidths=0) #one row per method. Each sequence is a faint dot with vertical jitter.
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color="#111", lw=1.6, zorder=3)
        ax.plot(iqr(v), [i, i], color="#111", lw=1.0, zorder=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n + ("  (control)" if n in controls else "") for n in names])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_deletion(path, curves, fractions=DELETION_FRACTIONS): # mean curve per method with a shaded 25th-75th percentile band. The legend shows each AUC.
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for name, c in curves.items():
        m = c.mean(axis=0)
        lo, hi = np.percentile(c, 25, axis=0), np.percentile(c, 75, axis=0)
        ax.fill_between(fractions, lo, hi, color=COLORS.get(name, "#555"), alpha=0.12, linewidth=0)
        ax.plot(fractions, m, color=COLORS.get(name, "#555"), lw=1.8,
                label=f"{name}  (AUC {np.trapezoid(m, fractions):.3f})")
    ax.set_xlabel("fraction of positions replaced by shuffled background")
    ax.set_ylabel("mean P(bound)")
    ax.set_title("Deletion curve (lower is better)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_logo(path, seq, score_ism, score_dl, mask, idx, p_bound): # the letter you see is the real base, scaled by importance. Negative scores hang below the axis.
    """A randomly chosen sequence as a logo scaled by attribution, true motif marked."""
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 3.2), sharex=True)
    for ax, score, name in zip(axes, (score_ism, score_dl), ("ISM", "DeepLIFT")):
        m = np.zeros((L, 4))
        m[np.arange(L), seq.astype(int)] = score          # height = attribution at the observed base
        logomaker.Logo(pd.DataFrame(m, columns=list("ACGT")), ax=ax, color_scheme="classic")
        ax.set_ylabel(f"{name}\nattribution", fontsize=8)
        ax.tick_params(labelsize=7)
        lo, hi = ax.get_ylim()
        for s, e in motif_spans(mask):                    # true embedded motif, from the mask
            ax.add_patch(plt.Rectangle((s - 0.5, lo), e - s, hi - lo, color="#00b894",
                                       alpha=0.13, linewidth=0, zorder=0))
    axes[0].set_title(f"test sequence {idx}, P(bound) = {p_bound:.3f}; "
                      f"green = embedded GATA1 instance (ground truth)", loc="left", fontsize=9)
    axes[1].set_xlabel("position (bp)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_copies(path, copies): #plots grouped bars of median AUPRC by number of embedded copies, comparing "all copies" with "top copy only".
    """Motif AUPRC against all embedded copies vs against the one the model used."""
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ks = sorted(copies.n_instances.unique())
    width = 0.2
    for i, (col, label, hatch) in enumerate([
            ("auprc_all_copies_ISM", "ISM, all copies", ""),
            ("auprc_top_copy_ISM", "ISM, top copy only", "//"),
            ("auprc_all_copies_DeepLIFT", "DeepLIFT, all copies", ""),
            ("auprc_top_copy_DeepLIFT", "DeepLIFT, top copy only", "//")]):
        vals = [copies.loc[copies.n_instances == k, col].median() for k in ks]
        ax.bar(np.arange(len(ks)) + (i - 1.5) * width, vals, width,
               color=COLORS["ISM" if "ISM" in label else "DeepLIFT"],
               alpha=1.0 if not hatch else 0.45, hatch=hatch, edgecolor="white", label=label)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"{k} cop{'y' if k == 1 else 'ies'}" for k in ks])
    ax.set_ylabel("median motif AUPRC")
    ax.set_ylim(0, 1.05)
    ax.set_title("The multi-copy loss is the metric, not the attribution", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def motif_spans(mask):
    """Contiguous runs of 1s in the ground-truth mask, as (start, end) pairs."""
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ---------------------------------------------------------------- main

def main():
    settings = json.load(open(f"{OUT}/attr_settings.json")) #load the settings used for the attribution calculations
    seqs = np.load(f"{OUT}/seqs.npy")
    mask = np.load(f"{OUT}/mask.npy")
    pos = {"ISM": np.load(f"{OUT}/pos_ism.npy"),
           "DeepLIFT": np.load(f"{OUT}/pos_deeplift.npy"),
           "DeepLIFT (uniform)": np.load(f"{OUT}/pos_deeplift_uniform.npy")}
    idx = pd.read_csv(f"{OUT}/e2_indices.csv")
    model = load_model(settings["model"])
    n = len(seqs)
    rng_ctrl = np.random.default_rng(SEEDS["random_control"])
    pos["Random"] = rng_ctrl.standard_normal((n, L)).astype(np.float32)

    # 1. Ground-truth recovery.
    ap = {k: motif_auprc(v, mask) for k, v in pos.items()} # compute the motif AUPRC for each method, comparing the absolute value of the attribution scores to the ground-truth motif mask

    # 1b. Where the multi-copy AUPRC loss actually comes from.
    _, d0 = load_tier0(settings["data"])
    starts = d0["starts"][d0["split"] == "test"][idx["test_index"].to_numpy()] # get the starting positions of the embedded motifs for the sampled test sequences
    n_copies = (starts >= 0).sum(1)
    # compute the AUPRC for the top copy of each motif, for each method
    ap_top = {k: auprc_top_copy(pos[k], mask, starts) for k in ("ISM", "DeepLIFT")} # compute the AUPRC for the top copy of each motif, for each method
    copies = pd.DataFrame({"n_instances": n_copies, "p_bound": idx["p_bound"],
                           **{f"auprc_all_copies_{k}": ap[k] for k in ap_top},
                           **{f"auprc_top_copy_{k}": v for k, v in ap_top.items()}})
    copies.groupby("n_instances").median(numeric_only=True).round(4).reset_index() \
          .to_csv(f"{OUT}/motif_copies.csv", index=False)

    # 2. Agreement between the two methods, and 4. reference sensitivity.
    agree = per_sequence_spearman(pos["ISM"], pos["DeepLIFT"]) # compute the Spearman correlation between the ISM and DeepLIFT attribution scores for each sequence
    agree_unif = per_sequence_spearman(pos["ISM"], pos["DeepLIFT (uniform)"]) #now compute for the uniform reference DeepLIFT
    ref_sens = per_sequence_spearman(pos["DeepLIFT"], pos["DeepLIFT (uniform)"]) #and now for the shuffled reference DeepLIFT vs the uniform reference DeepLIFT
    ap_shift = ap["DeepLIFT (uniform)"] - ap["DeepLIFT"]

    # 3. Deletion curves (ISM, DeepLIFT, and a random-position control).
    print("deletion curves ...", flush=True)
    curves = {}
    for name in ("ISM", "DeepLIFT"):
        curves[name] = deletion_curve(model, seqs, pos[name], seed=SEEDS["deletion_background"])
    curves["Random"] = deletion_curve(model, seqs, pos["ISM"], random_order=True,
                                      seed=SEEDS["deletion_background"])
    del_auc = {k: auc(v) for k, v in curves.items()}

    # ---- tables
    rows = []
    for name in ("ISM", "DeepLIFT", "DeepLIFT (uniform)", "Random"): #this table is the main summary of the results, with median and IQR for each metric, and timing information for ISM and DeepLIFT.
        row = {"method": name, "n": n}
        a = ap[name]
        row["motif_auprc_median"] = np.median(a)
        row["motif_auprc_iqr"] = f"[{np.percentile(a, 25):.3f}, {np.percentile(a, 75):.3f}]"
        if name in del_auc:
            d = del_auc[name]
            row["deletion_auc_median"] = np.median(d)
            row["deletion_auc_iqr"] = f"[{np.percentile(d, 25):.3f}, {np.percentile(d, 75):.3f}]"
        if name in ("ISM", "DeepLIFT"):
            row["seconds_per_sequence"] = settings["seconds_per_sequence"][
                "ism" if name == "ISM" else "deeplift"]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT}/e2_summary.csv", index=False, float_format="%.4f")

    per_seq = pd.DataFrame({"test_index": idx["test_index"], "p_bound": idx["p_bound"],
                            "n_motif_positions": mask.sum(1)}) # create a DataFrame to store the per-sequence metrics, including the test index, P(bound), and number of motif positions
    for k, v in ap.items():
        per_seq[f"motif_auprc_{k}"] = v
    for k, v in del_auc.items():
        per_seq[f"deletion_auc_{k}"] = v
    per_seq["spearman_ism_vs_deeplift"] = agree
    per_seq["spearman_ism_vs_deeplift_uniform"] = agree_unif
    per_seq["spearman_shuffled_vs_uniform_reference"] = ref_sens
    per_seq.to_csv(f"{OUT}/e2_per_sequence.csv", index=False, float_format="%.6f")

    pd.DataFrame({"fraction_replaced": DELETION_FRACTIONS,
                  **{f"mean_p_{k}": v.mean(axis=0) for k, v in curves.items()}}
                 ).to_csv(f"{OUT}/deletion_curves.csv", index=False, float_format="%.6f")

    # ---- figures
    fig_distribution(f"{OUT}/motif_auprc.png", {k: ap[k] for k in
                     ("ISM", "DeepLIFT", "DeepLIFT (uniform)", "Random")},
                     "per-sequence motif AUPRC", "Ground-truth motif recovery (Tier 0)",
                     controls=("Random",))
    fig_distribution(f"{OUT}/agreement.png", {"ISM": agree},
                     "Spearman, ISM vs DeepLIFT (signed scores)",
                     "Per-sequence agreement between the two methods")
    fig_deletion(f"{OUT}/deletion.png", curves)
    fig_distribution(f"{OUT}/reference_sensitivity.png",
                     {"DeepLIFT": ref_sens},
                     "Spearman, shuffled reference vs uniform 0.25 reference",
                     "Does the DeepLIFT reference choice matter here?")
    fig_copies(f"{OUT}/motif_copies.png", copies)

    ex = int(np.random.default_rng(SEEDS["example"]).integers(n))   # not cherry-picked
    fig_logo(f"{OUT}/attribution_logo.png", seqs[ex], pos["ISM"][ex], pos["DeepLIFT"][ex],
             mask[ex], int(idx["test_index"][ex]), float(idx["p_bound"][ex]))

    out = {
        "n": n, "model": settings["model"], "seeds": {**settings["seeds"], **SEEDS},
        "motif_auprc": {k: stat(v) for k, v in ap.items()},
        "deletion_auc": {k: stat(v) for k, v in del_auc.items()},
        # Paired across the same sequences: is the ISM/DeepLIFT motif-AUPRC gap real?
        # PDF 7.4 reports DeepLIFT well ahead (0.68 vs 0.47); we report this p in the
        # README, so it is computed here rather than by hand.
        "motif_auprc_ism_vs_deeplift_wilcoxon": {
            "statistic": float(wilcoxon(ap["ISM"], ap["DeepLIFT"]).statistic),
            "p_value": float(wilcoxon(ap["ISM"], ap["DeepLIFT"]).pvalue),
            "n_pairs": int(len(ap["ISM"])),
        },
        "agreement_ism_vs_deeplift": stat(agree),
        "agreement_ism_vs_deeplift_uniform": stat(agree_unif),
        "reference_sensitivity_spearman": stat(ref_sens),
        "reference_motif_auprc_shift_uniform_minus_shuffled": stat(ap_shift),
        "motif_auprc_top_copy_only": {k: stat(v) for k, v in ap_top.items()},
        "motif_auprc_by_n_instances": {
            str(k): {c: float(g[c].median()) for c in g.columns if c.startswith("auprc_")}
            for k, g in copies.groupby("n_instances")},
        "seconds_per_sequence": settings["seconds_per_sequence"],
        "deletion": {"fractions": DELETION_FRACTIONS.tolist(), "repeats": DELETION_REPEATS,
                     "background": "dinucleotide shuffle of the sequence itself",
                     "tie_break": "random, seeded"},
        "example_figure_row": ex,
    }
    json.dump(out, open(f"{OUT}/e2_summary.json", "w"), indent=2)

    # ---- console
    pd.set_option("display.width", 200)
    print("\n" + summary.to_string(index=False))
    print(f"\nagreement ISM vs DeepLIFT      median {np.median(agree):.3f} "
          f"IQR [{np.percentile(agree, 25):.3f}, {np.percentile(agree, 75):.3f}]")
    print(f"reference sensitivity          median {np.median(ref_sens):.3f} "
          f"IQR [{np.percentile(ref_sens, 25):.3f}, {np.percentile(ref_sens, 75):.3f}]")
    print(f"motif AUPRC shift, uniform - shuffled   median {np.median(ap_shift):+.4f}")
    print("\nmotif AUPRC against all embedded copies, vs against the copy the model used:")
    print(copies.groupby("n_instances").median(numeric_only=True).round(3).to_string())
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
