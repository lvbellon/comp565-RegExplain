#!/usr/bin/env python3
"""E3: generate counterfactuals with all three methods on the same inputs.

    python src/e3_run.py --tier 0 --n 50          # Tier 0, all three methods
    python src/e3_run.py --tier 1 --n 50          # Tier 1 transfer check

Query inputs are test sequences the model scores as negative (P(bound) < 0.5),
sampled with a fixed seed. All methods see the same inputs and the same
editable window (central 41 bp), which is what makes the table comparable.

Writes, per method, results/e3/<tag>/cfs_<method>.csv in the handoff H8 format:
    input_id, cf_id, sequence, p_seed1, p_seed2, n_edits, edited_positions
plus results/e3/<tag>/queries.csv and timings.json.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

from data import load_splits, onehot
from model import load_model, predict_proba
from counterfactuals import (BASES, MUTABLE, WINDOW, build_data, seqs_to_frame,
                             frame_to_seqs, make_explainer, generate_cfs, greedy_cf,
                             check_encoding, attach_loss_probe)

METHODS = ("gradient", "genetic", "greedy")


def to_string(seq):
    return "".join(BASES[b] for b in seq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, choices=(0, 1), default=0)
    ap.add_argument("--n", type=int, default=50, help="query sequences (>=30 required)")
    ap.add_argument("--total-cfs", type=int, default=4, help="k counterfactuals per input")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--data", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--model2", default=None, help="second-seed model, for transferability")
    ap.add_argument("--seed", type=int, default=0, help="seed for choosing the query inputs")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = f"tier{args.tier}"
    data = args.data or ("data/tier0.npz" if args.tier == 0 else None)
    model_path = args.model or f"models/{tag}_seed1.pt"
    model2_path = args.model2 or f"models/{tag}_seed2.pt"
    out = args.out or f"results/e3/{tag}"
    os.makedirs(out, exist_ok=True)

    cnn = load_model(model_path)
    cnn2 = load_model(model2_path)
    (Xtr, ytr), _, (Xte, yte) = load_splits(args.tier, data)

    d, df = build_data(Xtr, ytr)
    check_encoding(d, df)

    # Inputs: test sequences the model scores negative (PDF Section 5).
    p_te = predict_proba(cnn, onehot(Xte))
    neg = np.flatnonzero(p_te < 0.5)
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(neg, size=min(args.n, len(neg)), replace=False))
    print(f"{tag}: {len(neg)} negative-scored test sequences, using {len(pick)} "
          f"(seed {args.seed}); window p{WINDOW[0]:03d}-p{WINDOW[1] - 1:03d}, k={args.total_cfs}")

    pd.DataFrame({"input_id": np.arange(len(pick)), "test_index": pick,
                  "sequence": [to_string(s) for s in Xte[pick]],
                  "y_true": yte[pick], "p_seed1": p_te[pick],
                  "p_seed2": predict_proba(cnn2, onehot(Xte[pick]))}
                 ).to_csv(f"{out}/queries.csv", index=False, float_format="%.6f")

    query_df = seqs_to_frame(Xte[pick])
    if args.probe:
        attach_loss_probe()

    timings = {}
    for method in args.methods:
        t0 = time.time()
        rows, n_empty = [], 0
        if method == "greedy":
            for i, q in enumerate(pick):
                # k restarts: the r-th best first substitution, then greedy.
                for r in range(args.total_cfs):
                    seq, edits, _ = greedy_cf(cnn, Xte[q], rank=r)
                    if not edits:
                        continue
                    rows.append((i, r, seq, [e[0] for e in edits]))
        else:
            exp = make_explainer(cnn, d, df, method)
            res = generate_cfs(exp, query_df, method, total_CFs=args.total_cfs)
            for i, cf in enumerate(res.cf_examples_list):
                got = cf.final_cfs_df
                if got is None or not len(got):
                    n_empty += 1
                    print(f"  query {i}: NO counterfactual -- rerun with --probe before tuning")
                    continue
                orig = frame_to_seqs(query_df.iloc[[i]])[0]
                for r, seq in enumerate(frame_to_seqs(got)):
                    rows.append((i, r, seq, np.flatnonzero(seq != orig).tolist()))
        dt = time.time() - t0
        timings[method] = {"seconds_total": round(dt, 2),
                           "seconds_per_query": round(dt / len(pick), 3),
                           "queries_with_no_cf": n_empty}

        seqs = np.stack([r[2] for r in rows])
        frame = pd.DataFrame({
            "input_id": [r[0] for r in rows],
            "cf_id": [r[1] for r in rows],
            "sequence": [to_string(s) for s in seqs],
            "p_seed1": predict_proba(cnn, onehot(seqs)),
            "p_seed2": predict_proba(cnn2, onehot(seqs)),
            "n_edits": [len(r[3]) for r in rows],
            "edited_positions": [";".join(map(str, r[3])) for r in rows],
        })
        frame.to_csv(f"{out}/cfs_{method}.csv", index=False, float_format="%.6f")
        print(f"  {method}: {len(frame)} counterfactuals for {len(pick)} inputs, "
              f"{dt / len(pick):.2f}s per query, median edits {frame.n_edits.median():.0f}")

    json.dump({"tier": args.tier, "n_inputs": int(len(pick)), "total_CFs": args.total_cfs,
               "window": list(WINDOW), "mutable_positions": len(MUTABLE),
               "input_seed": args.seed, "model": model_path, "model2": model2_path,
               "timings": timings}, open(f"{out}/run_config.json", "w"), indent=2)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
