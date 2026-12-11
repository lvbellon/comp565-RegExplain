"""Shared helpers for E4 (attribution vs counterfactual overlap, necessity, sufficiency).

Conventions, stated once because every E4 script depends on them:

* Editable window: positions 30..70 (WINDOW = (30, 71), half-open), the same 41 bp
  that E3 used. Top-k positions are chosen INSIDE the window, because nothing outside
  it can be edited. The random control also samples from the window.
* Position score: the same per-position scores E2 uses (ISM: mean over the three
  alternative bases of P(orig) - P(mut); DeepLIFT: sum of the four channel
  contributions), both on P(bound). Ranking uses |score|, as in E2 and PDF 7.1.
* Positions are 0-based everywhere (p030 is position 30).
"""
import numpy as np
import pandas as pd

WINDOW = (30, 71)
W = WINDOW[1] - WINDOW[0]            # 41 editable positions
E3_DIR = "results/e3/tier0"
E4_DIR = "results/e4"
METHODS = ("gradient", "genetic", "greedy")
ATTRS = ("ism", "deeplift")
BASES = "ACGT"
SEED = 565


def load_queries(e3_dir=E3_DIR):
    """queries.csv and its sequences as (N, 101) int8, in file order (= handoff H11 order)."""
    q = pd.read_csv(f"{e3_dir}/queries.csv")
    seqs = np.array([[BASES.index(c) for c in s] for s in q.sequence], dtype=np.int8)
    return q, seqs


def parse_positions(s):
    if pd.isna(s) or str(s).strip() == "":
        return []
    return [int(x) for x in str(s).split(";")]


def load_cfs(method, e3_dir=E3_DIR):
    # edited_positions must be read as text: "68" alone would otherwise become an int
    df = pd.read_csv(f"{e3_dir}/cfs_{method}.csv", dtype={"edited_positions": str})
    df["edited"] = df["edited_positions"].map(parse_positions)
    return df


def load_pos_scores(e4_dir=E4_DIR):
    """{'ism': (N, 101), 'deeplift': (N, 101)} written by e4_attributions.py."""
    return {a: np.load(f"{e4_dir}/pos_{a}_queries.npy") for a in ATTRS}


def topk_window(score, k, window=WINDOW):
    """The k positions inside the window with the largest |score| (stable on ties)."""
    lo, hi = window
    pos = np.arange(lo, hi)
    order = np.argsort(-np.abs(np.asarray(score)[lo:hi]), kind="stable")
    return pos[order[:k]]


def boot_ci(values, B=2000, seed=SEED, alpha=0.05):
    """Mean and percentile bootstrap CI over INPUTS (the CFs of one input are correlated)."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (B, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
