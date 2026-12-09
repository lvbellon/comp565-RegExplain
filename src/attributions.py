#!/usr/bin/env python3
"""E2 attributions: ISM and DeepLIFT on the Tier 0 model (PDF Sections 4 and 5).

    python src/attributions.py                 # 200 random Tier 0 test positives, seed 565
    python src/attributions.py --n 50          # smaller run while developing

Writes to results/e2/:
    e2_indices.csv      the sampled test indices and their P(bound)   (handoff H6)
    attr_ism.npy        (N, 4, L) change in P(bound) for every substitution
    attr_deeplift.npy   (N, 4, L) DeepLIFT contributions, shuffled reference
    attr_deeplift_uniform.npy   same with the uniform 0.25 reference
    pos_*.npy           (N, L) the per-position score derived from each of the above
    attr_settings.json  every seed and scoring convention used here

Conventions, stated once because both E2 and E4 depend on them:

* Everything is computed on P(bound), not the logit, so that ISM and DeepLIFT are
  on the same scale. ISM is defined as a change in predicted probability, so the
  comparison is only meaningful if DeepLIFT is too.
* ISM position score: the mean over the three alternative bases of
  P(original) - P(mutant). Positive means "mutating here lowers the prediction".
* DeepLIFT position score: the sum of the contributions of all four channels at
  that position. With a non-zero reference the three unobserved channels also
  carry difference-from-reference, so dropping them would discard signal.
* Ranking uses |score| for motif AUPRC and the deletion curve, and the signed
  score for the Spearman agreement. The PDF asks for AUPRC of |attribution|.
* DeepLIFT reference: the average of 10 dinucleotide-preserving shuffles of the
  input itself (PDF Section 4). Never an all-zero one-hot, which is not a sequence.

Only sequences that actually contain an embedded motif are sampled: the motif
AUPRC is undefined when the ground-truth mask is empty, and the deletion curve
needs a prediction that has somewhere to fall. This is recorded in the settings
file and must be stated in the report.
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import load_tier0, onehot
from model import load_model
from captum.attr import DeepLift

OUT = "results/e2"
L = 101
N_DEFAULT = 200
SEEDS = {"sample": 565, "reference": 565, "shuffle_selftest": 7}


# ---------------------------------------------------------------- dinucleotide shuffle

def dinuc_shuffle(seq, rng):
    """Altschul-Erikson dinucleotide-preserving shuffle of an int array over {0,1,2,3}.

    Keeps the count of every two-letter pair identical, so GC and CpG content are
    preserved exactly while motif syntax is destroyed. Same construction as
    build_tier1.py, on integer arrays instead of strings.
    """
    n = len(seq)
    if n < 3:
        return np.array(seq, dtype=np.int8)
    last = int(seq[-1])
    edges = {}
    for a, b in zip(seq[:-1], seq[1:]): #pair each base w the one after it
        edges.setdefault(int(a), []).append(int(b)) #add the next base to the list of bases that follow the current base
    verts = list(edges) #outgoing edges
    for _ in range(100):
        # 1. One "last edge" per vertex; the last-edge graph must be a tree rooted at `last`.
        lastedge = {v: edges[v][int(rng.integers(len(edges[v])))] for v in verts if v != last}
        ok = True
        for v in verts:
            seen, cur = set(), v #keep track of visited vertices and current vertex
            while cur != last:
                if cur in seen or cur not in lastedge: #if we have already seen this vertex or if there is no outgoing edge from this vertex, then the last-edge graph is not a tree
                    ok = False
                    break
                seen.add(cur)
                cur = lastedge[cur]
            if not ok: #if the last-edge graph is not a tree, then we need to try again
                break
        if not ok: #now, if the last-edge graph is a tree, then we can proceed to the next step
            continue
        # 2. Shuffle the remaining out-edges of each vertex, with the last edge pinned last.
        pool = {} #hold the order of outgoing edges for each vertex, with the last edge pinned last
        for v in verts:
            rest = list(edges[v])
            if v in lastedge:
                rest.remove(lastedge[v]) #remove the last edge from the list of outgoing edges for this vertex
            rest = [rest[i] for i in rng.permutation(len(rest))] #randomly permute the remaining outgoing edges for this vertex
            pool[v] = rest + ([lastedge[v]] if v in lastedge else []) #add the last edge back to the end of the list of outgoing edges for this vertex
        # 3. Eulerian walk.
        out, cur = [int(seq[0])], int(seq[0]) #out is the new sequence, cur is the current vertex
        for _ in range(n - 1):
            nxt = pool[cur].pop(0) #take the first outgoing edge from the current vertex and remove it, so it cant be used twice
            out.append(nxt)
            cur = nxt
        return np.array(out, dtype=np.int8)
    return np.array(seq, dtype=np.int8)  # pathological sequence; leave it alone. fallback if the 100 attempts hit invalid draw


def dinuc_counts(seq):
    """4x4 matrix of dinucleotide counts, for the self-test."""
    c = np.zeros((4, 4), dtype=int) #[a, b] will be how many times base a is directly followed by base b.
    np.add.at(c, (seq[:-1].astype(int), seq[1:].astype(int)), 1) #add 1 to c[row, col] for each pair of consecutive bases in the sequence
    return c


def shuffle_reference(seq, rng, n_shuffles=10):
    """Average one-hot of n dinucleotide shuffles: (4, L) float32, the DeepLIFT reference."""
    acc = np.zeros((4, len(seq)), dtype=np.float32)
    for _ in range(n_shuffles):
        acc += onehot(dinuc_shuffle(seq, rng)[None, :])[0] #dinuc gives shuffled sequed. one hot gives one-hot encoding of the shuffled sequence. [0] takes the first (and only) sequence in the batch.
    return acc / n_shuffles #average the one-hot encodings of the shuffled sequences to get the final reference


# ---------------------------------------------------------------- ISM

@torch.no_grad() #no gradient tracking. save memory and time
def ism(model, seqs, batch_size=4096):
    """In-silico mutagenesis on P(bound).

    seqs: (N, L) int8. Returns delta (N, 4, L) float32 where
    delta[i, b, p] = P(sequence i with position p set to base b) - P(sequence i).
    The observed base has delta exactly 0.
    """
    n = len(seqs)
    X = onehot(seqs)                                           # (N, 4, L)
    p0 = _probs(model, X, batch_size)                          # (N,)
    delta = np.zeros((n, 4, L), dtype=np.float32)
    # One sequence's full mutation set is 4*L rows; batch whole sequences together.
    per_batch = max(1, batch_size // (4 * L))  #Each sequence needs 4×101 = 404 mutated copies. With batch_size = 4096, per_batch is 4096 // 404 = 10 sequences per chunk.
    for lo in range(0, n, per_batch):
        chunk = seqs[lo:lo + per_batch] #sequences in the current batch
        m = len(chunk)
        mut = np.repeat(chunk[:, None, :], 4 * L, axis=1).reshape(m * 4 * L, L)  # (m*4L, L) #repeat each sequence 4*L times, so that we can mutate each position to each of the 4 bases
        pos = np.tile(np.repeat(np.arange(L), 4), m) # (m*4L,) #position of the mutation for each mutated sequence
        base = np.tile(np.tile(np.arange(4), L), m)    # (m*4L,) #base to mutate to for each mutated sequence
        mut[np.arange(m * 4 * L), pos] = base.astype(np.int8) #mutate the sequences at the specified positions to the specified bases
        pm = _probs(model, onehot(mut), batch_size).reshape(m, L, 4) # (m, L, 4) #get the probabilities for each mutated sequence and reshape to (m, L, 4)
        delta[lo:lo + m] = (pm - p0[lo:lo + m, None, None]).transpose(0, 2, 1) # (m, 4, L) #calculate the change in probability for each mutated sequence and store in delta
    return delta, p0


def ism_position(delta, seqs):
    """(N, 4, L) -> (N, L): mean over the three alternative bases of P(orig) - P(mut)."""
    drop = -delta   # P(orig) - P(mut) A positive value means the mutation hurt the prediction.
    obs = np.zeros_like(drop, dtype=bool) #True/False array marking which of the four bases is the observed one at each position.
    i, p = np.meshgrid(np.arange(len(seqs)), np.arange(L), indexing="ij")  #i and p are two (N, 101) grids giving the sequence number and position number of every cell
    obs[i, seqs.astype(int), p] = True                         # the observed base, where delta is 0
    return np.where(obs, 0.0, drop).sum(axis=1) / 3.0 #mean over the three alternative bases of P(orig) - P(mut). This gives a per-position score for each sequence, where positive values indicate that mutating that position would decrease the predicted probability of binding.


# ---------------------------------------------------------------- DeepLIFT

class ProbModel(nn.Module):
    """The CNN with the sigmoid attached, so attributions are on P(bound).

    The sigmoid must be an nn.Module for Captum's DeepLIFT to hook it; applying
    torch.sigmoid outside would silently attribute the logit instead.
    """

    def __init__(self, cnn): 
        super().__init__()
        self.cnn = cnn
        self.sigmoid = nn.Sigmoid()

    def forward(self, x): #wrap the CNN with a sigmoid to get probabilities instead of logits
        return self.sigmoid(self.cnn(x))


def deeplift(model, seqs, baselines, batch_size=256):
    """Captum DeepLIFT (Rescale rule) on P(bound).

    seqs: (N, L) int8, baselines: (N, 4, L) float32. Returns (N, 4, L) float32.
    """
    
    pm = ProbModel(model).eval() #eval mode
    dl = DeepLift(pm)
    X = torch.from_numpy(onehot(seqs)) #inputs and baselines to tensors
    B = torch.from_numpy(np.ascontiguousarray(baselines, dtype=np.float32))
    out = []
    for lo in range(0, len(X), batch_size): #256 sequences per batch
        x = X[lo:lo + batch_size].clone().requires_grad_(True) #requiered for DeepLIFT to compute gradients through the network
        a = dl.attribute(x, baselines=B[lo:lo + batch_size]) #the contributions of each input feature to the output, relative to the baseline
        out.append(a.detach().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def deeplift_position(attr):
    """(N, 4, L) -> (N, L): sum of the four channel contributions at each position."""
    return attr.sum(axis=1)


# ---------------------------------------------------------------- helpers

@torch.no_grad()
def _probs(model, X, batch_size=4096):
    X = torch.as_tensor(X, dtype=torch.float32) #runs a model in batches
    out = [torch.sigmoid(model(X[i:i + batch_size])) for i in range(0, len(X), batch_size)] #sigmoid to get probabilities instead of logits
    return torch.cat(out).cpu().numpy().astype(np.float32)


def self_test(seqs, rng):
    """The shuffle must preserve dinucleotide counts exactly. Cheap, so always run it."""
    for s in seqs[:20]: #takes the first 20 sequences, shuffles each, and asserts the dinucleotide-count tables are identical
        a, b = dinuc_counts(np.asarray(s)), dinuc_counts(dinuc_shuffle(np.asarray(s), rng))
        assert (a == b).all(), "dinucleotide shuffle changed the dinucleotide counts"


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tier0.npz")
    ap.add_argument("--model", default="models/tier0_seed1.pt")
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--n-shuffles", type=int, default=10, help="shuffles averaged for the DeepLIFT reference")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    (_, _, (Xte, yte)), d = load_tier0(args.data)
    mask_te = d["mask"][d["split"] == "test"]
    model = load_model(args.model)

    # Sample from test sequences that carry at least one embedded motif: the motif
    # AUPRC has no ground truth without one, and the deletion curve needs a
    # prediction with somewhere to fall. Recorded in attr_settings.json.
    eligible = np.flatnonzero((yte == 1) & (mask_te.sum(1) > 0)) #eligible test sequences with at least one embedded motif
    rng = np.random.default_rng(SEEDS["sample"]) #random number generator for sampling
    idx = np.sort(rng.choice(eligible, size=min(args.n, len(eligible)), replace=False)) #sample indices of eligible test sequences without replacement
    seqs, mask = Xte[idx], mask_te[idx]
    print(f"{len(idx)} sequences sampled from {len(eligible)} eligible test positives")

    self_test(seqs, np.random.default_rng(SEEDS["shuffle_selftest"])) #run the self-test to ensure that the dinucleotide shuffle preserves dinucleotide counts exactly

    print("ISM ...", flush=True)
    t = __import__("time").perf_counter()
    delta, p0 = ism(model, seqs) #delta is the change in P(bound) for every substitution, p0 is the original P(bound) for each sequence
    ism_seconds = __import__("time").perf_counter() - t
    pos_ism = ism_position(delta, seqs) #mean over the three alternative bases of P(orig) - P(mut) for each position in each sequence

    print("DeepLIFT, shuffled reference ...", flush=True)
    rng_ref = np.random.default_rng(SEEDS["reference"]) #random number generator for shuffling the reference sequences
    base_shuf = np.stack([shuffle_reference(s, rng_ref, args.n_shuffles) for s in seqs]) #average one-hot of n dinucleotide shuffles for each sequence, shape (N, 4, L)
    t = __import__("time").perf_counter()
    attr_shuf = deeplift(model, seqs, base_shuf) #DeepLIFT contributions for each sequence with the shuffled reference
    dl_seconds = __import__("time").perf_counter() - t

    print("DeepLIFT, uniform 0.25 reference ...", flush=True)
    base_unif = np.full((len(seqs), 4, L), 0.25, dtype=np.float32) #uniform reference with 0.25 for each base at each position
    attr_unif = deeplift(model, seqs, base_unif) #DeepLIFT contributions for each sequence with the uniform reference

    np.save(f"{args.out}/attr_ism.npy", delta)
    np.save(f"{args.out}/attr_deeplift.npy", attr_shuf)
    np.save(f"{args.out}/attr_deeplift_uniform.npy", attr_unif)
    np.save(f"{args.out}/pos_ism.npy", pos_ism)
    np.save(f"{args.out}/pos_deeplift.npy", deeplift_position(attr_shuf))
    np.save(f"{args.out}/pos_deeplift_uniform.npy", deeplift_position(attr_unif))
    np.save(f"{args.out}/mask.npy", mask)
    np.save(f"{args.out}/seqs.npy", seqs)

    pd.DataFrame({"test_index": idx, "p_bound": p0,
                  "n_motif_positions": mask.sum(1),
                  "n_instances": (d["starts"][d["split"] == "test"][idx] >= 0).sum(1)}
                 ).to_csv(f"{args.out}/e2_indices.csv", index=False, float_format="%.6f")

    json.dump({
        "data": args.data, "model": args.model, "n": int(len(idx)),
        "selection": "random test sequences with at least one embedded GATA1 instance",
        "seeds": SEEDS, "reference_shuffles": args.n_shuffles,
        "output_attributed": "P(bound)",
        "ism_position_score": "mean over the 3 alternative bases of P(orig) - P(mut)",
        "deeplift_position_score": "sum of all four channel contributions",
        "deeplift_rule": "Captum DeepLift, Rescale",
        "seconds_per_sequence": {"ism": ism_seconds / len(idx), "deeplift": dl_seconds / len(idx)},
        "mean_p_bound": float(p0.mean()),
    }, open(f"{args.out}/attr_settings.json", "w"), indent=2)

    print(f"ISM {ism_seconds / len(idx):.4f} s/seq, DeepLIFT {dl_seconds / len(idx):.4f} s/seq")
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
