#!/usr/bin/env python3
"""E4 step 1 (handoff H11): ISM and DeepLIFT on the 50 E3 query sequences.

    python src/e4_attributions.py

The E2 maps cover random test POSITIVES; E3 queries are test sequences the model
scores NEGATIVE, and the two sets share only 4 of 50 sequences (see the handoff).
So E4 needs its own attribution run on results/e3/tier0/queries.csv.

Reuses the E2 functions unchanged (src/attributions.py), so the conventions are
identical: P(bound) not logit, ISM position score = mean over the 3 alternative bases
of P(orig) - P(mut), DeepLIFT = Captum Rescale with the average of 10
dinucleotide-shuffled references (seed 565), position score = sum of the 4 channels.

Writes to results/e4/ (rows follow queries.csv order):
    attr_ism_queries.npy, attr_deeplift_queries.npy     (N, 4, 101)   handoff H11
    pos_ism_queries.npy,  pos_deeplift_queries.npy      (N, 101)
    e4_attr_settings.json
"""
import argparse, json, os
import numpy as np

from attributions import ism, ism_position, deeplift, deeplift_position, shuffle_reference, SEEDS
from model import load_model
from e4_common import E3_DIR, E4_DIR, load_queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/tier0_seed1.pt")
    ap.add_argument("--e3", default=E3_DIR)
    ap.add_argument("--out", default=E4_DIR)
    ap.add_argument("--n-shuffles", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    q, seqs = load_queries(args.e3)
    model = load_model(args.model)
    print(f"{len(seqs)} E3 query sequences, model {args.model}")

    delta, p0 = ism(model, seqs)
    # Sanity: same checkpoint as E3 means the same P(bound) as queries.csv (6 decimals).
    diff = float(np.abs(p0 - q["p_seed1"].to_numpy()).max())
    assert diff < 1e-4, (f"P(bound) differs from queries.csv by {diff:.2e}: "
                         "this is not the checkpoint E3 used")
    pos_ism = ism_position(delta, seqs)

    rng = np.random.default_rng(SEEDS["reference"])
    base = np.stack([shuffle_reference(s, rng, args.n_shuffles) for s in seqs])
    attr_dl = deeplift(model, seqs, base)
    pos_dl = deeplift_position(attr_dl)

    np.save(f"{args.out}/attr_ism_queries.npy", delta)
    np.save(f"{args.out}/attr_deeplift_queries.npy", attr_dl)
    np.save(f"{args.out}/pos_ism_queries.npy", pos_ism)
    np.save(f"{args.out}/pos_deeplift_queries.npy", pos_dl)
    json.dump({"model": args.model, "queries": f"{args.e3}/queries.csv", "n": int(len(seqs)),
               "max_abs_p_diff_vs_queries_csv": diff, "seeds": SEEDS,
               "reference_shuffles": args.n_shuffles,
               "conventions": "identical to results/e2/attr_settings.json"},
              open(f"{args.out}/e4_attr_settings.json", "w"), indent=2)
    print(f"max |P(bound) - queries.csv| = {diff:.2e}; wrote {args.out}/")


if __name__ == "__main__":
    main()
