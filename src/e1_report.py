#!/usr/bin/env python3
"""E1 tables and figures from the trained models (run after src/train.py).

    python src/e1_report.py

Writes to results/e1/:
    e1_metrics.csv          AUROC / AUPRC per model, next to the Tier 0 PWM-scan ceiling
    calibration.png         reliability curves on each model's held-out test split
    filters_<model>.png     the first-layer filters closest to the known motif, as logos
    filter_match_<model>.csv  per-filter match to the known motif (Pearson r, offset, strand)
    e1_summary.json         everything above in one place, incl. how much motif layer 1 recovered

Filter -> PFM follows the standard activation approach (Basset / DeepBind): for each
filter, collect every 15-mer whose activation exceeds half that filter's maximum over
the test positives, and count bases. The known motif (GATA1 matrix for Tier 0, JASPAR
CTCF for Tier 1) is used only here, for evaluation, never for training.
"""
import json, os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logomaker
from sklearn.calibration import calibration_curve

from data import load_splits, onehot, ROOT
from model import load_model
from simulate_tier0 import GATA1, BACKGROUND

OUT = "results/e1"
MODELS = [
    # name, tier, data, known motif label
    ("tier0_seed1", 0, "data/tier0.npz", "GATA1"),
    ("tier0_seed2", 0, "data/tier0_sim1.npz", "GATA1"),
    ("tier1_seed1", 1, None, "CTCF (JASPAR MA0139.2)"),
]
COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
MATCH_R = 0.75  # Pearson r above which a filter counts as recovering the motif
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.labelcolor": "#222"})


def read_meme(path):
    rows, on = [], False
    for line in open(path):
        if line.startswith("letter-probability"):
            on = True
            continue
        if on:
            parts = line.split()
            if len(parts) != 4:
                if rows:
                    break
                continue
            rows.append([float(v) for v in parts])
    return np.array(rows)


def filter_pfms(model, X, frac=0.5, pseudo=0.01):
    """X one-hot (n, 4, L). Returns PFMs (F, k, 4) and number of sites per filter."""
    with torch.no_grad():
        act = model.relu1(model.conv1(torch.from_numpy(X))).numpy()  # (n, F, L-k+1)
    F, k = act.shape[1], model.conv1.kernel_size[0]
    pfms, nsites = np.zeros((F, k, 4)), np.zeros(F, dtype=int)
    for f in range(F):
        a = act[:, f, :]
        if a.max() <= 0:
            pfms[f] = 0.25
            continue
        seq_i, pos = np.nonzero(a > frac * a.max())
        win = np.stack([X[s, :, p:p + k] for s, p in zip(seq_i, pos)])  # (m, 4, k)
        counts = win.sum(0).T + pseudo
        pfms[f], nsites[f] = counts / counts.sum(1, keepdims=True), len(seq_i)
    return pfms, nsites


def best_match(pfm, motif):
    """Best Pearson r between motif (w, 4) and any w-window of pfm (k, 4), either strand."""
    w, best = len(motif), (-1.0, 0, "+")
    for strand, m in (("+", motif), ("-", motif[::-1, ::-1])):  # reverse complement
        for off in range(-(w // 2), len(pfm) - w + w // 2 + 1):  # allow half the motif to hang off
            lo, hi = max(0, off), min(len(pfm), off + w)
            if hi - lo < max(5, w // 2):
                continue
            a, b = pfm[lo:hi].ravel(), m[lo - off:hi - off].ravel()
            with np.errstate(invalid="ignore", divide="ignore"):  # dead filter -> constant PFM -> NaN
                r = float(np.corrcoef(a, b)[0, 1])
            if r > best[0]:
                best = (r, off, strand)
    return best


def info_content(pfm, bg=np.full(4, 0.25)):
    return float(np.sum(pfm * np.log2(pfm / bg)))


def logo(ax, pfm, bg, title):
    # Letter height = probability x column relative entropy (bits); 0 log 0 = 0.
    rel = np.where(pfm > 0, pfm * np.log2(np.maximum(pfm, 1e-12) / bg), 0.0)
    ic = np.clip(pfm * rel.sum(axis=1, keepdims=True), 0, None)
    logomaker.Logo(pd.DataFrame(ic, columns=list("ACGT")), ax=ax, color_scheme="classic")
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xticks([]); ax.set_ylim(0, 2.0); ax.tick_params(labelsize=7)


def main():
    os.makedirs(OUT, exist_ok=True)
    ctcf = read_meme(os.path.join(ROOT, "tier1_CTCF_K562.meme"))
    rows, summary, cal, r_dist = [], {}, [], []
    for name, tier, data, motif_name in MODELS:
        model = load_model(f"models/{name}.pt")
        meta = json.load(open(f"{OUT}/{name}_metrics.json"))
        preds = np.load(f"{OUT}/{name}_preds.npz")
        row = {"model": name, "tier": tier, "seed": meta["seed"], "data": data or "tier1_CTCF_K562.npz",
               "test_auroc": round(meta["test_auroc"], 4), "test_auprc": round(meta["test_auprc"], 4),
               "best_epoch": meta["best_epoch"], "train_seconds": round(meta["train_seconds"], 1)}
        if tier == 0:
            sim_seed = 0 if data.endswith("tier0.npz") else 1
            chk = json.load(open(f"{OUT}/tier0_checks_seed{sim_seed}.json"))
            row["pwm_ceiling_test_auroc"] = round(chk["pwm_scan_ceiling_auroc"]["test"], 4)
            row["motif_information_bits"] = round(chk["information_content_bits"], 2)
        rows.append(row)
        cal.append((name, *calibration_curve(preds["y"], preds["p"], n_bins=10, strategy="quantile")))
        # Calibration as two numbers, on the same quantile bins as the curve above.
        y_t, p_t = preds["y"], preds["p"]
        edges = np.quantile(p_t, np.linspace(0, 1, 11))
        b = np.clip(np.digitize(p_t, edges[1:-1]), 0, 9)
        row["brier"] = round(float(np.mean((p_t - y_t) ** 2)), 4)
        row["calibration_gap"] = round(float(sum(
            abs(p_t[b == i].mean() - y_t[b == i].mean()) * (b == i).sum()
            for i in range(10) if (b == i).sum()) / len(p_t)), 4)

        # Layer-1 filters vs the known motif.
        _, _, (Xte, yte) = load_splits(tier, data)
        X = onehot(Xte[yte == 1])
        pfms, nsites = filter_pfms(model, X)
        motif, bg = (GATA1, BACKGROUND) if tier == 0 else (ctcf, np.full(4, 0.25))
        m = [best_match(p, motif) for p in pfms]
        df = pd.DataFrame({"filter": range(len(pfms)), "pearson_r": [x[0] for x in m],
                           "offset": [x[1] for x in m], "strand": [x[2] for x in m],
                           "information_bits": [info_content(p, bg) for p in pfms], "n_sites": nsites})
        df = df.sort_values("pearson_r", ascending=False)
        df.to_csv(f"{OUT}/filter_match_{name}.csv", index=False, float_format="%.4f")
        # Report the distribution, not just a count above a threshold: the count is
        # sensitive to MATCH_R, the median and IQR are not. (PDF: show distributions.)
        q25, med, q75 = (float(df.pearson_r.quantile(q)) for q in (0.25, 0.5, 0.75))
        n_match = int((df.pearson_r >= MATCH_R).sum())
        r_dist.append((name, df.pearson_r.to_numpy(), motif_name, med))
        summary[name] = {**row, "known_motif": motif_name, "filters_total": len(pfms),
                         "median_filter_r": round(med, 3),
                         "iqr_filter_r": [round(q25, 3), round(q75, 3)],
                         "best_filter_r": round(float(df.pearson_r.iloc[0]), 3),
                         "match_threshold": MATCH_R,
                         f"filters_matching_r>={MATCH_R}": n_match,
                         "note": "the threshold count is secondary; MATCH_R is arbitrary, so quote the median and IQR"}
        print(f"{name}: AUROC {row['test_auroc']}  AUPRC {row['test_auprc']}  "
              f"filter r vs {motif_name}: median {med:.3f} (IQR {q25:.3f}-{q75:.3f}), "
              f"best {df.pearson_r.iloc[0]:.3f}, {n_match}/{len(pfms)} at r>={MATCH_R}")

        # Figure: known motif + top 8 filters by match.
        top = df.head(8)
        fig, axes = plt.subplots(3, 3, figsize=(7.2, 4.2))
        axes = axes.ravel()
        logo(axes[0], motif, bg, f"Known motif: {motif_name}")
        for ax, (_, r) in zip(axes[1:], top.iterrows()):
            logo(ax, pfms[int(r["filter"])], bg, f"filter {int(r['filter'])}  r={r.pearson_r:.2f} ({r.strand})")
        for ax in axes[1 + len(top):]:
            ax.axis("off")
        fig.suptitle(f"{name}: first-layer filters closest to {motif_name.split()[0]} "
                     f"(median r over all {len(pfms)} filters = {med:.2f})", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(f"{OUT}/filters_{name}.png", dpi=200)
        plt.close(fig)

    pd.DataFrame(rows).to_csv(f"{OUT}/e1_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color="#bbb", lw=1, ls="--", label="perfect calibration")
    for (name, frac_pos, mean_pred), c in zip(cal, COLORS):
        ax.plot(mean_pred, frac_pos, color=c, lw=2, marker="o", ms=4, label=name)
    ax.set_xlabel("Mean predicted P(bound)"); ax.set_ylabel("Fraction bound")
    ax.set_title("Calibration on held-out test splits (10 quantile bins)", fontsize=9, loc="left")
    ax.grid(color="#eee", lw=0.6); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/calibration.png", dpi=200); plt.close(fig)

    # How well layer 1 recovered the motif, as a distribution over all 64 filters.
    # Small multiples rather than overlaid histograms: the three distributions
    # differ in shape, and the Tier 0 / Tier 1 contrast is the point of the figure.
    fig, axes = plt.subplots(len(r_dist), 1, figsize=(4.6, 4.2), sharex=True)
    lo = min(0.4, float(min(r.min() for _, r, _, _ in r_dist)))
    bins = np.linspace(np.floor(lo * 10) / 10, 1.0, 25)
    for ax, (name, r, motif_name, med), c in zip(axes, r_dist, COLORS):
        ax.hist(r, bins=bins, color=c, edgecolor="white", linewidth=0.5)
        ax.axvline(med, color="#222", lw=1.5, ls="--")
        # Label inside the axes: to the left of the line when the median sits near the edge.
        right = med < 0.75
        ax.annotate(f"median {med:.2f}", xy=(med, ax.get_ylim()[1] * 0.86),
                    xytext=(4 if right else -4, 0), textcoords="offset points",
                    ha="left" if right else "right", fontsize=7.5, color="#222")
        ax.set_title(f"{name}  vs {motif_name}", fontsize=8, loc="left")
        ax.set_ylabel("filters"); ax.grid(axis="y", color="#eee", lw=0.6)
    axes[-1].set_xlabel("Pearson r between filter PFM and the known motif (best offset and strand)")
    fig.suptitle("Layer-1 motif recovery: all 64 filters per model", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/filter_match_distribution.png", dpi=200); plt.close(fig)

    json.dump(summary, open(f"{OUT}/e1_summary.json", "w"), indent=2)
    print(f"wrote {OUT}/e1_metrics.csv, calibration.png, filters_*.png, "
          f"filter_match_distribution.png, e1_summary.json")


if __name__ == "__main__":
    main()
