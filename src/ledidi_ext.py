#!/usr/bin/env python3
"""Extension: Ledidi on the same E3 inputs, scored with the same E3 metric code.

    pip install ledidi                       # pulls tangermeme and figwig; pinned versions untouched
    python src/ledidi_ext.py                 # all 50 E3 inputs, k = 4, l = 0.1
    python src/ledidi_ext.py --l 0.01        # a second edit-penalty setting
    python src/ledidi_ext.py --n 2 --out /tmp/smoke --allow-model-mismatch --model2 models/tier0_seed1.pt

What this compares (PDF Section 8, "More cAI methods"). Ledidi is the same idea
as DiCE gradient but not the same algorithm, and the two differences are what
this file measures:

  * Sparsity.   Ledidi's loss is output_loss + l * (number of edits), so minimality
                is optimized directly. DiCE gradient has no sparsity term.
  * Discreteness. Ledidi scores a HARD one-hot sample (Gumbel-softmax with a
                straight-through gradient) at every step; DiCE scores a soft mixture
                and only takes the arg max at the end.
  * Diversity.  DiCE has a diversity term; Ledidi does not. One Ledidi run draws all
                its samples from a single weight matrix, so they are correlated.
                Alternative edit sets therefore come from re-running with a
                different seed (PDF Section 8), which is what `--k` runs do here.

Fairness to the DiCE rows, which were produced by e3_run.py and must not be redone:
  * the inputs are read from results/e3/<tier>/queries.csv, not resampled;
  * the editable window is the same central 41 bp (Ledidi's input_mask is True
    where a position CANNOT change, so everything outside the window is masked);
  * the same model (models/tier0_seed1.pt) generates and the same second-seed
    model measures transferability;
  * scoring is e3_metrics.score_method itself, imported, not reimplemented.

Modelling choices the report must state:
  * The oracle is P(bound) (sigmoid of the CNN's logit), shape (N, 1), because
    Ledidi indexes model(X)[:, target] and the CNN returns a flat (N,) of logits.
  * The target y_bar is --target (default 0.9). MSE pulls toward the target, not
    just over 0.5, so a target of 1.0 would buy extra edits the label flip does not
    need, and a target of 0.5 would leave half the samples on the wrong side.
  * Each run returns a batch of 16 hard samples. From each run we keep the one valid
    sample (P >= 0.5) with the fewest edits, else the highest-P sample. Choosing
    among samples with the oracle is how Ledidi is normally used, but it is a
    selection step the DiCE rows do not have, so it is stated, not hidden.
  * Ledidi returns the unedited template if no step improves on it (very large l,
    or a window the model cannot exploit). Those runs are dropped, not scored as
    counterfactuals, and show up as a lower % valid, exactly as for greedy.

Writes to results/ext/<tag>/:
    cfs_ledidi.csv        handoff H8 format: input_id, cf_id, sequence, p_seed1,
                          p_seed2, n_edits, edited_positions
    per_cf_ledidi.csv     the per-counterfactual metric table from score_method
    ledidi_metrics.csv/json   one Section 7.2 row
    comparison.csv        the three DiCE/greedy rows from E3 plus the Ledidi row
    alignment_ledidi.png  one randomly chosen input (not cherry-picked)
    run_config.json       every setting and seed
"""
import argparse, copy, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import onehot
from model import load_model, predict_proba
from counterfactuals import BASES, WINDOW, L
from e3_metrics import score_method, seq_to_int, alignment_figure, P_THRESH

SEEDS = {"ledidi": 700, "figure": 701}


def to_string(seq):
    return "".join(BASES[b] for b in seq)


class LedidiOracle(nn.Module):
    """The CNN with a sigmoid and a trailing output axis: (N, 4, L) -> (N, 1) P(bound).

    Ledidi calls model(X)[:, target], so a flat (N,) of logits would fail on the
    slice. The sigmoid is inside the oracle so the output loss is on probabilities.
    """

    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn

    def forward(self, x):
        return torch.sigmoid(self.cnn(x)).unsqueeze(-1)


def make_input_mask(window=WINDOW, length=L):
    """Ledidi's convention: True marks positions that CANNOT be edited."""
    mask = torch.ones(length, dtype=torch.bool)
    mask[window[0]:window[1]] = False
    return mask


def ledidi_cfs(cnn, oracle, seq, k, mask, target, l, tau, seed, batch_size, max_iter, patience, lr,
               device="cpu"):
    """Up to k counterfactuals for one sequence: k independent Ledidi runs, one kept per run.

    Returns a list of (sequence (L,) int8, edited positions list).
    """
    from ledidi import ledidi                      # imported here so --help works without it
    X = torch.as_tensor(onehot(seq[None]), dtype=torch.float32)          # (1, 4, L)
    y_bar = torch.full((1, 1), float(target))
    lo, hi = WINDOW
    out = []
    for r in range(k):
        X_bar = ledidi(oracle, X, y_bar, device=device, input_mask=mask, l=l, tau=tau,
                       batch_size=batch_size, max_iter=max_iter, early_stopping_iter=patience,
                       lr=lr, random_state=seed + r, verbose=False)
        cand = X_bar.detach().cpu().argmax(dim=1).numpy().astype(np.int8)       # (batch, L)
        p = predict_proba(cnn, onehot(cand))
        n_edit = (cand != seq).sum(axis=1)
        pool = np.flatnonzero(n_edit > 0)
        if not len(pool):
            continue                                # Ledidi returned only the template
        good = pool[p[pool] >= 0.5]
        if len(good):                               # fewest edits among valid, ties by P
            j = good[np.lexsort((-p[good], n_edit[good]))[0]]
        else:                                       # nothing flipped: keep the closest attempt
            j = pool[np.argmax(p[pool])]
        edited = np.flatnonzero(cand[j] != seq)
        if edited.min() < lo or edited.max() >= hi:
            raise RuntimeError(f"Ledidi edited outside the window: {edited.tolist()}")
        out.append((cand[j], edited.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3-dir", default="results/e3/tier0", help="where E3 wrote queries.csv")
    ap.add_argument("--meme", default="data/gata1_tier0.meme")
    ap.add_argument("--model", default="models/tier0_seed1.pt")
    ap.add_argument("--model2", default="models/tier0_seed2.pt", help="second-seed model")
    ap.add_argument("--n", type=int, default=None, help="use only the first n E3 inputs (smoke test)")
    ap.add_argument("--k", type=int, default=4, help="counterfactuals per input (E3 used 4)")
    ap.add_argument("--l", type=float, default=0.1, help="edit penalty: total = output_loss + l * edits")
    ap.add_argument("--target", type=float, default=0.9, help="desired P(bound)")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=100, help="early-stopping iterations")
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda; cuda needs a CUDA build of torch")
    ap.add_argument("--seed", type=int, default=SEEDS["ledidi"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-model-mismatch", action="store_true",
                    help="run even if the local model does not reproduce E3's p_seed1")
    args = ap.parse_args()

    tag = args.tag or f"ledidi_l{args.l:g}"
    out = args.out or f"results/ext/{tag}"
    os.makedirs(out, exist_ok=True)

    for path in (args.model, args.model2, f"{args.e3_dir}/queries.csv", args.meme):
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}. Transferability needs the second-seed model; "
                             f"get it from run_e1.sh or from the team's shared weights.")

    cnn, cnn2 = load_model(args.model), load_model(args.model2)
    queries = pd.read_csv(f"{args.e3_dir}/queries.csv")
    if args.n:
        queries = queries.iloc[:args.n]
    orig = np.stack([seq_to_int(s) for s in queries.sequence])
    n = len(orig)

    # The DiCE rows were generated against one specific set of weights. Weights
    # retrained on another machine are close but not identical, so check.
    gap = float(np.abs(predict_proba(cnn, onehot(orig)) - queries.p_seed1.to_numpy()).max())
    if gap > 1e-3:
        msg = (f"{args.model} does not reproduce E3's p_seed1 (max |diff| = {gap:.4f}). The E3 "
               f"counterfactuals were found against different weights, so a comparison with "
               f"them would not be like for like. Use the team's models/tier0_seed1.pt.")
        if not args.allow_model_mismatch:
            raise SystemExit(msg + " Pass --allow-model-mismatch for a smoke test only.")
        print("WARNING:", msg)

    oracle = LedidiOracle(copy.deepcopy(cnn)).eval()   # Ledidi freezes the model it is given
    mask = make_input_mask()

    rows, t0 = [], time.time()
    for i in range(n):
        cfs = ledidi_cfs(cnn, oracle, orig[i], args.k, mask, args.target, args.l, args.tau,
                         args.seed + i * args.k, args.batch_size, args.max_iter, args.patience,
                         args.lr, args.device)
        rows += [(i, r, s, e) for r, (s, e) in enumerate(cfs)]
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n} inputs, {len(rows)} counterfactuals, "
                  f"{(time.time() - t0) / (i + 1):.1f}s per query", flush=True)
    seconds_per_query = (time.time() - t0) / n
    if not rows:
        raise SystemExit("Ledidi returned no edited sequence for any input; lower --l.")

    seqs = np.stack([r[2] for r in rows])
    ids = np.array([r[0] for r in rows])
    p1, p2 = predict_proba(cnn, onehot(seqs)), predict_proba(cnn2, onehot(seqs))
    pd.DataFrame({
        "input_id": ids, "cf_id": [r[1] for r in rows],
        "sequence": [to_string(s) for s in seqs], "p_seed1": p1, "p_seed2": p2,
        "n_edits": [len(r[3]) for r in rows],
        "edited_positions": [";".join(map(str, r[3])) for r in rows],
    }).to_csv(f"{out}/cfs_ledidi.csv", index=False, float_format="%.6f")

    summary, per_cf = score_method(seqs, ids, orig, p1, p2, args.meme, n_inputs=n, k=args.k)
    summary["seconds_per_query"] = round(seconds_per_query, 3)
    per_cf.to_csv(f"{out}/per_cf_ledidi.csv", index=False, float_format="%.6g")
    pd.DataFrame({"ledidi": summary}).T.to_csv(f"{out}/ledidi_metrics.csv", float_format="%.4g")
    json.dump({"ledidi": summary}, open(f"{out}/ledidi_metrics.json", "w"), indent=2)

    e3_table = f"{args.e3_dir}/e3_metrics.csv"
    if os.path.exists(e3_table):                    # the three E3 rows, untouched, beside Ledidi
        comp = pd.concat([pd.read_csv(e3_table, index_col=0), pd.DataFrame({"ledidi": summary}).T])
        comp.to_csv(f"{out}/comparison.csv", float_format="%.4g")

    # One randomly chosen input with at least one valid counterfactual, as in E3.
    from memelite import fimo
    v = per_cf[per_cf.valid]
    if len(v):
        rng = np.random.default_rng(SEEDS["figure"])
        iid = int(rng.choice(v.input_id.unique()))
        pick = np.flatnonzero((ids == iid) & per_cf.valid.to_numpy())
        cfs = seqs[pick]
        edited = [set(rows[j][3]) for j in pick]
        fimo_rows = []
        for s in cfs:
            hits = fimo(args.meme, onehot(s[None]).astype(np.float32), threshold=P_THRESH)
            fimo_rows.append([(int(r["start"]), int(r["end"]), r["strand"], r["p-value"])
                              for dfm in hits for _, r in dfm.iterrows()])
        alignment_figure(f"{out}/alignment_ledidi.png", orig[iid], cfs, edited, p1[pick], fimo_rows,
                         f"ledidi (l={args.l:g}): input {iid} (randomly chosen, seed "
                         f"{SEEDS['figure']}) and its {len(cfs)} counterfactuals")

    json.dump({"e3_dir": args.e3_dir, "n_inputs": n, "k": args.k, "l": args.l,
               "target": args.target, "tau": args.tau, "batch_size": args.batch_size,
               "max_iter": args.max_iter, "early_stopping_iter": args.patience, "lr": args.lr,
               "window": list(WINDOW), "seed": args.seed, "device": args.device, "model": args.model,
               "model2": args.model2, "model_gap_vs_e3_p_seed1": gap,
               "seconds_per_query": seconds_per_query, "seeds": SEEDS},
              open(f"{out}/run_config.json", "w"), indent=2)

    print(f"\nledidi  valid {summary['pct_valid']}%  edits {summary['sparsity_median_edits']:.0f}  "
          f"div {summary['diversity_mean_pairwise_hamming']}  "
          f"motif {summary['motif_creation_rate_pct']}%  transfer {summary['transferability_pct']}%  "
          f"{seconds_per_query:.1f}s/query")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
