# Reproducibility pass

Run on **December 4, 2026** against `main` at commit `b1d1083`, which at that
point contained E1 (Tier 0 and Tier 1 models) and E3 (counterfactuals on both
tiers). E2 lived on the `xai` branch and was **not** covered then; E4 did not
exist yet. Both are covered by the December 11 addendum below, which is where
the one substantive problem this document records was found.

## Result

Every committed artifact regenerated **bit-for-bit**, including the model
weights. A reader who follows the commands below lands on the exact numbers in
our tables, not merely close ones.

| Check | Result |
| --- | --- |
| Pinned dependencies resolve and install | clean, no conflicts |
| Tier 0 simulation, seed 0 | all five arrays (`seqs`, `y`, `split`, `mask`, `starts`) identical |
| Tier 0 checks JSON (information content, PWM ceiling) | identical |
| `models/tier0_seed1.pt` retrained | max absolute weight difference **0.0**; test AUROC 0.93974 |
| `models/tier0_seed2.pt` retrained | **0.0**; test AUROC 0.93232 |
| `models/tier1_seed1.pt` retrained | **0.0**; test AUROC 0.98802 |
| `src/e1_report.py` rerun | every CSV, JSON and PNG byte-identical |
| `src/e3_metrics.py --tier 0` rerun | every CSV, JSON and PNG byte-identical |

`git status` after regenerating everything reported no modified files under
`results/`.

The only field that differs between a fresh run and the committed output is
`train_seconds` in the metrics JSONs, which is wall-clock timing (115 s here
against the 161 s recorded originally, on different hardware).

## Environment used

Deliberately **not** the machine the results were produced on. The original run
used the Windows virtualenv referred to in `.gitignore`; this pass ran on macOS
(Darwin 27.2, Apple silicon) with CPython 3.12.16 in an empty virtualenv. The
bit-identical outcome is therefore cross-platform, which is the property that
matters for a grader on unknown hardware.

## Data and model specification

Moved here from Section 2 of the report, which states the design rationale and
the properties that bound its interpretation; the exact parameters are below.
Everything here is produced by `src/simulate_tier0.py`, `src/data.py` and
`src/train.py`, and all of it is reproduced by the commands in the next section.

**Tier 0 generation.** 10,000 sequences of length 101, half positive. Background
bases drawn independently from (p_A, p_C, p_G, p_T) = (0.3, 0.2, 0.2, 0.3). Each
positive receives one, two or three GATA1 instances, the count drawn uniformly,
at non-overlapping random starts on the forward strand; each instance is sampled
from the seven-position matrix in Section 3 of the project PDF (consensus
TGATAAG). Negatives are background only. Exact start positions are retained and
are what the E2 motif mask and the E3 "motif genuinely absent before the edit"
claim rest on. Split 80/10/10, stratified by label.

**Tier 1 acquisition.** The 20,000 strongest peaks by signal from ENCODE
`ENCFF042WXA`, preferring the conservative IDR call, each taken as 101 bp of hg38
centred on the reported summit. Negatives are Altschul-Erikson
dinucleotide-preserving shuffles of the positives, one per positive.

**Tier 1 splits.** By chromosome, fixed for the whole project: chr1 and chr2 test
(7,438 sequences), chr8 and chr9 validation (3,174), the remainder train
(29,388). A shuffled negative inherits its source chromosome, so a peak and its
own shuffle are never separated.

**Training.** Adam at 1e-3, weight decay 0.01, no dropout, batch size 128, at
most 60 epochs, early stopping on validation AUROC after five epochs without
improvement, CPU only. Architecture is given in full in Section 2 of the report.

## Commands

```bash
git clone https://github.com/lvbellon/comp565-RegExplain
cd comp565-RegExplain

python3.12 -m venv .venv && source .venv/bin/activate   # Python >= 3.11 required
pip install -r requirements.txt

# Tier 1 data is not in the repository (project PDF, Section 10).
# Download tier1_CTCF_K562.npz from the course page into the repository root.

python src/simulate_tier0.py --seed 0 --out data/tier0.npz
python src/simulate_tier0.py --seed 1 --out data/tier0_sim1.npz
python src/train.py --tier 0 --data data/tier0.npz      --seed 1 --out models/tier0_seed1.pt
python src/train.py --tier 0 --data data/tier0_sim1.npz --seed 2 --out models/tier0_seed2.pt
python src/train.py --tier 1                            --seed 1 --out models/tier1_seed1.pt
python src/e1_report.py
python src/e3_metrics.py --tier 0
```

To verify rather than overwrite, train to a different `--out` name and compare:

```python
import torch
def sd(p):
    o = torch.load(p, map_location="cpu", weights_only=False)
    while isinstance(o, dict) and "state_dict" in o:
        o = o["state_dict"]
    return o
a, b = sd("models/tier0_seed1_fresh.pt"), sd("models/tier0_seed1.pt")
print(max(float((a[k] - b[k]).abs().max()) for k in a))   # 0.0
```

## Why the checkpoints are committed

`models/*.pt` is in the repository (about 140 KB each). E2's
`results/e2/attr_settings.json` and E3's `results/e3/tier0/run_config.json`
both name `models/tier0_seed1.pt`, and E4 needs the same weights again. Since
training is bit-reproducible this is a convenience rather than a necessity, but
it removes any doubt about which weights produced which table.

`data/` is not committed: Tier 0 regenerates exactly from its seed, and the
project description forbids committing the Tier 1 `.npz`.

## Fixed during this pass

- `tier1_CTCF_K562.npz` had been committed; removed from the tree and added to
  `.gitignore` (project PDF, Section 10).
- The README setup block did not state the minimum Python version. The pinned
  numpy, pandas, scikit-learn and scipy all require >= 3.11, so on an older
  interpreter the install fails during resolution with no obvious cause.
- The clone URL in our internal setup notes pointed at a different repository.

## Addendum, December 9: Ledidi does not reproduce across machines

Everything above concerns E1 and E3, which regenerate bit-for-bit. The Ledidi
extension does not, and the difference is worth recording because a grader
re-running it will see numbers that do not match the report.

Re-running `src/ledidi_ext.py` at both edit penalties on macOS (Darwin 27.2,
Apple silicon, CPython 3.12.16, a fresh virtualenv from `requirements.txt` plus
`pip install ledidi`, which brought ledidi 2.2.0, tangermeme 1.6.0 and figwig
0.3.2 without moving any pinned version) gave:

| Metric | Original run | This run |
| --- | --- | --- |
| Valid, `l = 0.1` | 30.5% | 31.0% |
| Valid, `l = 0.03` | 41.5% | 41.5% |
| Motif creation, `l = 0.1` | 13.1% | 12.9% |
| Motif creation, `l = 0.03` | 32.5% | 34.9% |
| Transferability, `l = 0.1` | 96.7% | 96.8% |
| Transferability, `l = 0.03` | 98.8% | 100.0% |
| Median edits, both | 2 | 2 |

The weights are not the variable: the run aborts unless the model reproduces
E3's recorded `p_seed1` within 1e-3, and the observed gap was 4.82e-07 against
5.96e-07 originally. The cause is that Ledidi optimizes a hard one-hot sample
drawn with Gumbel-softmax, and torch does not produce identical draws from a
fixed seed (700 here) across platform builds. Conclusions are unaffected:
median sparsity is identical at 2 edits, and the extension's claim — that at
matched sparsity Ledidi creates motifs roughly five times more often than the
greedy baseline — holds on both runs.

`seconds_per_query` roughly doubled, which is hardware rather than behaviour,
the same caveat that applies to `train_seconds` above. One oddity: the
`alignment_ledidi.png` figures came out byte-identical in both directories,
because the counterfactuals for the sequence they happen to draw did not change.

Anyone reproducing this should expect agreement to within about two percentage
points on rates, not exact equality.

## Addendum, December 11: E4 verifies, and E2 was off-model

Run against `main` at commit `0a9bdb1`, which added Andrea's E2 (pull request
\#3), Lu's E4 (\#6) and the Ledidi extension. Same machine and virtualenv as the
December 9 addendum.

### E4 reproduces

| Check | Result |
| --- | --- |
| `src/overlap.py` rerun | every CSV and `overlap_precision.png` byte-identical |
| `src/necsuf.py --report` rerun | `necsuf_summary.csv` byte-identical, `necsuf.png` pixel-identical |
| `src/necsuf.py --methods greedy --force`, 50 inputs x 12 configs | all six percentages exact (96 / 60 / 94 / 92 / 74 / 34); 10 of 12 per-input CSVs byte-identical |
| `selftest_greedy` (masked greedy must reproduce `cfs_greedy.csv`) | passes |
| precision@k recomputed from the raw counterfactual sequences, independent code | gradient and genetic agree to 1e-16 |
| necessity and sufficiency recomputed independently, 36 configs | all 72 percentages agree exactly |
| `n_allowed` equals k (necessity) and 41 - k (sufficiency) | correct in all 36 files |
| `edited_positions` against the actual sequence diff, 592 counterfactuals | no disagreement, no edit outside the window |

Three of the 600 greedy rows differ in `n_valid`, and the top-10 ISM position
set differs on 2 of the 50 inputs, both for the reason in the Ledidi addendum:
the attribution maps agree to about 4e-07 absolute (1e-06 relative) rather than
exactly, and greedy's strict-improvement test and `argsort` resolve near-ties
differently on either side of that. The clearest case is input 26 under the
random top-5 set, where the best allowed single substitution changes P(bound) by
**-3e-08**: none of those five positions touches the motif, so whether greedy
takes four pointless edits or stops immediately is decided by float noise. No
reported percentage moves. The maps are deterministic *within* a machine: two
runs here, one of them single-threaded, agree bit-for-bit.

### One bug, in `src/overlap.py`

`precision@k` divided by `min(k, n)` with `n` the *length of the
`edited_positions` list*. Greedy can revisit a position in a later round (A to
C, then C to G), so 4 of its 200 counterfactuals list one position twice
(`67;67`, `58;58`, `34;34`, `32;32`) while differing from the input at one
position. Those counterfactuals were scored out of 2 instead of 1. Fixed to
`len(set(E))`, which raises greedy's precision and leaves gradient and genetic
untouched (neither ever repeats a position):

| | before | after |
| --- | --- | --- |
| greedy, ISM, k=5 / k=10 | 0.8163 / 0.9032 | 0.8263 / 0.9132 |
| greedy, DeepLIFT, k=5 / k=10 | 0.1767 / 0.3690 | 0.1792 / 0.3740 |

The error understated greedy, so E4's conclusion was conservative, not
overstated. E3's own sparsity metric is unaffected: `e3_metrics.py` measures a
real Hamming distance rather than parsing the column.

### E2's committed results were not produced by the committed checkpoint

E2's 200 sampled sequences regenerate exactly: `seqs.npy`, `mask.npy` and the
`test_index` column of `e2_indices.csv` are byte-identical. But `p_bound`
differed by up to **0.246**, and mean P(bound) by 0.7848 against 0.7785.
Evaluating the committed `models/tier0_seed1.pt` over the committed
`results/e2/seqs.npy` reproduces the fresh run to 5e-07 and misses the committed
file by 0.246; `tier0_seed2.pt` and `tier1_seed1.pt` are further still. The
dates give it away: E2 was run on **November 30** and the shared checkpoints
landed on **December 4**, so E2 ran against a locally trained file at the same
path, and `attr_settings.json` has been naming a model it does not describe ever
since. E3 and E4 both use the committed checkpoint, so E2 was the only section
off-model.

E2 was therefore regenerated against the committed checkpoint. Every conclusion
survives and two get stronger, but the numbers move:

| | before | after |
| --- | --- | --- |
| Motif AUPRC median: ISM / DeepLIFT / uniform / random | 0.762 / 0.755 / 0.761 / 0.178 | 0.730 / 0.732 / 0.736 / 0.178 |
| Deletion AUC median: ISM / DeepLIFT / random | 0.311 / 0.281 / 0.433 | 0.304 / 0.276 / 0.424 |
| ISM vs DeepLIFT Spearman, median | 0.741 | 0.743 |
| Reference sensitivity Spearman, median | 0.9469 | 0.9471 |
| Median motif-AUPRC shift, uniform minus shuffled | exactly 0.0000 | exactly 0.0000 |
| Paired Wilcoxon, ISM vs DeepLIFT AUPRC | p = 0.035 | p = 0.040 |
| Multi-copy AUPRC, 2 copies: ISM / DeepLIFT | 0.646 / 0.612 | 0.634 / 0.612 |
| Multi-copy AUPRC, 3 copies: ISM / DeepLIFT | 0.704 / 0.726 | 0.688 / 0.678 |
| Top-copy-only AUPRC, both methods | exactly 1.000 | exactly 1.000 |

At three copies DeepLIFT no longer sits *above* ISM, so "both methods fall by
the same amount, the loss is not ISM-specific" is now visible in the table
instead of in spite of it.

### The Wilcoxon p in the README was wrong, for a separate reason

It was not computed by any script: it was worked out by hand and typed in, so it
could never be checked. It is now
`motif_auprc_ism_vs_deeplift_wilcoxon` in `e2_summary.json` — and computing it
properly changes the claim.

The README reported "a tie on AUPRC, p = 0.10". At full precision the test gives
**p = 0.035 on the old data and 0.040 on the new**, both favouring **ISM**. The
checkpoint is not the variable; the arithmetic was. `e2_per_sequence.csv` is
written with `float_format="%.6f"`, which turns 31 exact ties into 59, and
Wilcoxon drops ties, so a test computed from that file loses power and returns
0.073 (0.105 on the old data). `e2_report.py` now computes it from the
full-precision arrays, before any rounding.

The honest reading is not "a tie" but **negligible yet consistent**: the
per-sequence difference averages 0.004 AUPRC, ISM wins 102 of 200 sequences, and
on n = 200 paired samples that is detectable at p = 0.04 while meaning nothing
against an IQR spanning 0.57 to 1.00. Note also that DeepLIFT's *median* is
0.002 higher while the paired test favours ISM — median and signed-rank
disagree in direction, which is what tiny consistent differences look like. The
report should argue from the effect size, not the p-value.

This cuts the other way from the project description, which has DeepLIFT well
ahead (0.68 vs 0.47), so our departure from PDF 7.4 is larger than the README
claimed, not smaller.

Re-running E2 twice on this machine gave bit-identical metrics; only
`seconds_per_sequence` moved, the same wall-clock caveat as `train_seconds`.

## Still to verify

- **DiCE genetic and gradient *necessity*** cannot be verified by comparison:
  genetic is unseeded, and both depend on the wall-clock `--timeout`, so the
  numbers that discriminate between attributions are the ones least checkable.
  Only greedy, which is deterministic, was reproduced exactly.

  Genetic *sufficiency* was re-run independently and does reproduce: 0.0% in all
  six configurations, with 4 of 4 valid counterfactuals for every one of the 30
  inputs, no timeouts and no DiCE errors. Worth reading as confirmation but not
  as a demanding test -- with 31 to 36 positions left free there is so much
  headroom that the result is saturated, which is itself the finding: freezing
  the top-5 or top-10 attributed positions does not come close to destroying a
  counterfactual in a 41 bp window.
- **Ledidi** beyond the rate comparison above: the per-counterfactual CSVs and
  the comparison table were not checked file by file.
- `src/e3_run.py` end to end. The December 4 pass reran `e3_metrics.py` over the
  committed counterfactuals but did not regenerate them, since the gradient
  method costs about 22 s per query over 50 queries per tier.

E4's attribution step (`src/e4_attributions.py`) imports E2's functions
unchanged, so `src/attributions.py` is exercised by both sections, and the
assertion at its top refuses to run unless the model reproduces E3's recorded
`p_seed1` to 1e-04. That guard is what the November 30 E2 run lacked, and it is
worth copying into any script that reads a checkpoint.
