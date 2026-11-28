#!/usr/bin/env python3
"""E3: counterfactual sequences by DiCE gradient, DiCE genetic and a greedy baseline.

The DiCE-on-DNA encoding follows PDF Section 6 exactly. Every detail in
`build_data` and `FlatWrapper` is load-bearing; read the warnings before changing
anything. Smoke test the whole setup with:

    python src/counterfactuals.py --smoke --method gradient --n 2

Each position is one categorical feature with levels A/C/G/T. Column names are
ZERO-PADDED (p000 ... p100) because DiCE groups one-hot columns by string prefix:
with p0 ... p100, the feature "p1" also captures p10_A ... p19_T and p100_A ...
p100_T, which silently produces 48-column groups, a regularization loss in the
tens of thousands, an empty features_to_vary index set, and zeroed gradients.

The editable window is the central 41 bp (p030 to p070). That is a modelling
choice and the report must say so: a motif in a summit-centred window lives
near the middle, and 41 mutable positions keep the gradient search tractable.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import dice_ml
from dice_ml.utils.helpers import DataTransfomer

from data import load_splits, onehot
from model import load_model, predict_proba

BASES = "ACGT"
L = 101
COLS = [f"p{i:03d}" for i in range(L)]      # zero-padded; see the module docstring
OUTCOME = "bound"
WINDOW = (30, 71)                            # central 41 bp, half-open
MUTABLE = [f"p{i:03d}" for i in range(*WINDOW)]


# --------------------------------------------------------------- encoding
def seqs_to_frame(seqs, labels=None):
    """(n, 101) int8 with A,C,G,T = 0,1,2,3 -> DataFrame of single-character strings."""
    chars = np.asarray(list(BASES))[np.asarray(seqs, dtype=int)]
    df = pd.DataFrame(chars, columns=COLS)
    if labels is not None:
        df[OUTCOME] = np.asarray(labels, dtype=int)
    return df


def frame_to_seqs(df):
    """Inverse of seqs_to_frame: DataFrame -> (n, 101) int8."""
    idx = {b: i for i, b in enumerate(BASES)}
    return np.vectorize(idx.get)(df[COLS].to_numpy()).astype(np.int8)


def build_data(seqs, labels):
    """The dice_ml.Data interface over the categorical sequence frame."""
    df = seqs_to_frame(seqs, labels)
    d = dice_ml.Data(dataframe=df, continuous_features=[], outcome_name=OUTCOME)
    return d, df


def encoded_columns(d, df):
    """The 404 one-hot column names in DiCE's own order. Read, never assume."""
    t = DataTransfomer("ohe-min-max")
    t.feed_data_params(d)
    t.initialize_transform_func()
    return [c for c in t.transform(df.iloc[[0]]).columns if c != OUTCOME]


class FlatWrapper(nn.Module):
    """Maps DiCE's 404 flat one-hot columns onto the CNN's (N, 4, 101) input.

    The column order comes from the transformer, not from an assumption. The
    dim() == 1 branch is required: DiCE calls the model with a flat vector in
    some code paths and a batch in others.
    """

    def __init__(self, cnn, enc):
        super().__init__()
        self.cnn = cnn
        idx = {}
        for j, c in enumerate(enc):                 # "p053_G" -> (53, 2)
            pos, base = c.rsplit("_", 1)
            idx[(int(pos[1:]), BASES.index(base))] = j
        perm = np.array([[idx[(p, b)] for p in range(L)] for b in range(4)])
        self.register_buffer("perm", torch.tensor(perm.ravel()))

    def forward(self, x):
        x = x.float()
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        z = x[:, self.perm].reshape(-1, 4, L)
        out = torch.sigmoid(self.cnn(z)).reshape(-1, 1)
        return out[0] if squeeze else out


class SklearnWrapper:
    """predict_proba over the raw categorical frame, for the genetic method."""

    def __init__(self, cnn):
        self.cnn = cnn

    def predict_proba(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=COLS)
        p = predict_proba(self.cnn, onehot(frame_to_seqs(df)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------- explainers
def make_explainer(cnn, d, df, method):
    """A dice_ml.Dice for "gradient" or "genetic", wired per PDF Section 6."""
    if method == "gradient":
        enc = encoded_columns(d, df)
        m = dice_ml.Model(model=FlatWrapper(cnn, enc), backend="PYT", func="ohe-min-max")
    elif method == "genetic":
        # Model-agnostic: nothing needs to be differentiable, the model is only queried.
        m = dice_ml.Model(model=SklearnWrapper(cnn), backend="sklearn")
    else:
        raise ValueError(method)
    return dice_ml.Dice(d, m, method=method)


def generate_cfs(exp, query_df, method, total_CFs=4, features_to_vary=None):
    """Counterfactuals towards class 1. Returns the DiCE explanation object.

    features_to_vary defaults to the central 41 bp window, and E4 passes its own
    list to restrict or freeze positions (handoff H9).
    """
    kw = dict(total_CFs=total_CFs, desired_class=1,
              features_to_vary=features_to_vary or MUTABLE)
    if method == "genetic":
        # Its proximity term is computed over continuous features only and raises
        # "cannot reshape array of size 0" when there are none (PDF Section 4).
        kw["proximity_weight"] = 0.0
    return exp.generate_counterfactuals(query_df.drop(columns=[OUTCOME], errors="ignore"), **kw)


# --------------------------------------------------------------- greedy baseline
def greedy_cf(cnn, seq, window=WINDOW, max_edits=None, threshold=0.5, rank=0):
    """Repeatedly make the single substitution that most raises P(bound).

    Returns (edited sequence, list of (position, old base, new base), P(bound)).
    Stops when the label flips or no substitution helps.

    `rank` picks the rank-th best substitution for the FIRST edit only and then
    continues greedily. Plain greedy is deterministic and yields one
    counterfactual per input, so rank=0..k-1 is how we obtain k of them for the
    diversity metric. It is a restart strategy, not a different algorithm;
    the report says so.
    """
    seq = np.array(seq, dtype=np.int8)
    lo, hi = window
    max_edits = max_edits or (hi - lo)
    edits = []
    p = float(predict_proba(cnn, onehot(seq[None]))[0])
    first = True
    while p < threshold and len(edits) < max_edits:
        cands, meta = [], []
        for pos in range(lo, hi):
            for b in range(4):
                if b == seq[pos]:
                    continue
                alt = seq.copy()
                alt[pos] = b
                cands.append(alt)
                meta.append((pos, int(seq[pos]), b))
        scores = predict_proba(cnn, onehot(np.stack(cands)))
        order = np.argsort(-scores)
        best = int(order[min(rank, len(order) - 1)] if first else order[0])
        first = False
        if scores[best] <= p:
            break                                   # no single edit improves it
        pos, old, new = meta[best]
        seq[pos], p = new, float(scores[best])
        edits.append((pos, BASES[old], BASES[new]))
    return seq, edits, p


# --------------------------------------------------------------- instrumentation
def attach_loss_probe():
    """Print DiCE's loss components per iteration (PDF Section 6).

    Use this BEFORE touching any hyperparameter when the gradient method returns
    nothing. If the regularization term is orders of magnitude above the y-loss,
    the column names are colliding; if every number is frozen, gradients are
    being zeroed.
    """
    from dice_ml.explainer_interfaces.dice_pytorch import DicePyTorch
    if getattr(DicePyTorch.compute_loss, "_is_probe", False):
        return
    orig = DicePyTorch.compute_loss

    def probe(self):
        out = orig(self)                            # must return it: the caller uses the value
        print(f"[dice] loss={float(self.loss):.4f}  yloss={float(self.yloss):.4f}  "
              f"reg={float(self.regularization_loss):.4f}", flush=True)
        return out

    probe._is_probe = True
    DicePyTorch.compute_loss = probe


def check_encoding(d, df):
    """Fail loudly if the one-hot grouping is wrong. Cheap insurance against the
    zero-padding bug, which otherwise shows up as a hyperparameter problem."""
    enc = encoded_columns(d, df)
    assert len(enc) == 4 * L, f"expected {4 * L} one-hot columns, got {len(enc)}"
    for c in MUTABLE:
        group = [e for e in enc if e.rsplit("_", 1)[0] == c]
        assert len(group) == 4, f"feature {c} groups {len(group)} columns, expected 4"
    return enc


# --------------------------------------------------------------- smoke test
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="run a tiny end-to-end check")
    ap.add_argument("--method", default="gradient", choices=("gradient", "genetic", "greedy"))
    ap.add_argument("--n", type=int, default=2, help="query sequences")
    ap.add_argument("--total-cfs", type=int, default=4)
    ap.add_argument("--model", default="models/tier0_seed1.pt")
    ap.add_argument("--data", default="data/tier0.npz")
    ap.add_argument("--tier", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="print DiCE loss components")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cnn = load_model(args.model)
    (Xtr, ytr), _, (Xte, yte) = load_splits(args.tier, args.data)

    # DiCE needs the training distribution to build its feature ranges.
    d, df = build_data(Xtr, ytr)
    enc = check_encoding(d, df)
    print(f"encoding ok: {len(enc)} one-hot columns, {len(MUTABLE)} mutable positions "
          f"(p{WINDOW[0]:03d}-p{WINDOW[1] - 1:03d})")

    # Queries: test sequences the model scores as negative (PDF Section 5, E3).
    p_te = predict_proba(cnn, onehot(Xte))
    neg = np.flatnonzero(p_te < 0.5)
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(neg, size=min(args.n, len(neg)), replace=False)
    print(f"{len(neg)} test sequences scored negative; using {len(pick)}")
    if not args.smoke:
        print("nothing to do without --smoke (the full E3 run lands in a later commit)")
        return

    query_df = seqs_to_frame(Xte[pick])
    if args.probe:
        attach_loss_probe()

    t0 = time.time()
    if args.method == "greedy":
        for i, q in enumerate(pick):
            seq, edits, p = greedy_cf(cnn, Xte[q])
            print(f"  query {i}: {len(edits)} edits, P(bound) {p_te[q]:.3f} -> {p:.3f}, {edits[:5]}")
    else:
        exp = make_explainer(cnn, d, df, args.method)
        res = generate_cfs(exp, query_df, args.method, total_CFs=args.total_cfs)
        for i, cf in enumerate(res.cf_examples_list):
            got = cf.final_cfs_df
            if got is None or not len(got):
                print(f"  query {i}: NO counterfactual returned -- rerun with --probe before tuning")
                continue
            orig = frame_to_seqs(query_df.iloc[[i]])[0]
            cfs = frame_to_seqs(got)
            edits = (cfs != orig[None]).sum(1)
            p = predict_proba(cnn, onehot(cfs))
            print(f"  query {i}: {len(cfs)} cfs, edits {list(edits)}, "
                  f"P(bound) {p_te[pick[i]]:.3f} -> {np.round(p, 3).tolist()}")
    dt = time.time() - t0
    print(f"{args.method}: {dt:.1f}s total, {dt / len(pick):.1f}s per query")


if __name__ == "__main__":
    main()
