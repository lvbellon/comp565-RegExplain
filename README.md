# COMP 565 Fall 2026 Course Project: RegExplain

Everything in this folder supports the project described in
`COMP565_Fall2026_Course_Project_RegExplain.pdf`. **Read the PDF first.**
Deadline: 15 December 2026.

## What is here

| File | What it is |
|---|---|
| `COMP565_Fall2026_Course_Project_RegExplain.pdf` | The project description. Everything you need to do is in here. |
| `tier1_CTCF_K562.npz` | The Tier 1 dataset. Real CTCF ChIP-seq peaks in K562, already processed. |
| `tier1_CTCF_K562.meme` | The CTCF motif (JASPAR MA0139.2) in MEME format, for FIMO. |
| `tier1_CTCF_K562.json` | Provenance: ENCODE accession, source URLs, counts, GC statistics. |
| `tier1_loader.py` | Loads the dataset. Use this rather than opening the `.npz` yourself. |
| `build_tier1.py` | The script that produced the dataset. For reference. **You do not need to run it.** |
| `requirements.txt` | Pinned package versions. Use these. |

You write the Tier 0 simulation yourself; Section 3 of the PDF gives you the
motif matrix to use and tells you how to check it.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones the project description was
written and tested against. `dice-ml` in particular behaves differently across
releases, and Sections 4 and 6 of the PDF describe the pinned version. If you
upgrade it, you are on your own.

## Loading the Tier 1 data

```python
from tier1_loader import load_tier1, onehot

train, val, test = load_tier1("tier1_CTCF_K562.npz")
X, y = train                 # X is (n, 101) int8 with A,C,G,T = 0,1,2,3
Xoh = onehot(X)              # (n, 4, 101) float32, ready for a Conv1d
```

Running `python3 tier1_loader.py tier1_CTCF_K562.npz` prints the split sizes.

## What is in the dataset

40,000 sequences of 101 bp: 20,000 positives and 20,000 negatives.

- **Positives** are windows centred on the summits of the top 20,000 IDR
  thresholded CTCF peaks from ENCODE experiment file `ENCFF042WXA`, GRCh38.
- **Negatives** are dinucleotide-preserving shuffles of those same positives.
  This keeps GC and CpG content identical while destroying motif syntax. The
  mean GC of the positives and of the negatives agree to six decimal places
  (0.574395 both), which you can verify from the `.json`. Section 3 of the PDF
  explains why that matters more than it looks like it should.
- **Splits are fixed and held out by chromosome**: chr1 and chr2 are test,
  chr8 and chr9 are validation, the rest is train. 29,388 train, 3,174
  validation, 7,438 test. **Do not re-split.** A random split leaks through
  repeats and paralogous regions and will inflate your AUROC, and keeping the
  given split makes every group's numbers comparable.

A reasonable CNN reaches test AUROC around 0.99 on this dataset. CTCF has an
unusually long and information-rich motif, so a high number here is expected
and is not evidence that something is wrong. Your Tier 0 numbers will be lower.

## Our pipeline (team repo)

### Reproduce E1 and the shared models

```bash
source ~/venvs/regexplain/bin/activate      # see AGENT_SETUP.md
bash run_e1.sh                              # ~10 min on a laptop CPU
```

`run_e1.sh` runs, in order:

| Step | Command | Output |
|---|---|---|
| Tier 0 data (main) | `python src/simulate_tier0.py --seed 0 --out data/tier0.npz` | `data/tier0.npz`, `data/gata1_tier0.meme`, `results/e1/tier0_checks_seed0.json` |
| Tier 0 data (independent, for model 2) | `python src/simulate_tier0.py --seed 1 --out data/tier0_sim1.npz` | `data/tier0_sim1.npz`, `results/e1/tier0_checks_seed1.json` |
| Tier 0 model, seed 1 | `python src/train.py --tier 0 --data data/tier0.npz --seed 1 --out models/tier0_seed1.pt` | weights + `results/e1/tier0_seed1_{metrics.json,preds.npz}` |
| Tier 0 model, seed 2 | `python src/train.py --tier 0 --data data/tier0_sim1.npz --seed 2 --out models/tier0_seed2.pt` | same, `tier0_seed2` |
| Tier 1 model | `python src/train.py --tier 1 --seed 1 --out models/tier1_seed1.pt` | same, `tier1_seed1` |
| E1 tables and figures | `python src/e1_report.py` | `results/e1/e1_metrics.csv`, `calibration.png`, `filters_*.png`, `filter_match_*.csv`, `e1_summary.json` |

### Reproduce E2 (attributions)

Needs `data/tier0.npz` and `models/tier0_seed1.pt` from the E1 step above.

```bash
python src/attributions.py      # ISM + DeepLIFT on 200 sequences (~30 s)
python src/e2_report.py         # Section 7.1 metrics, controls and figures (~2 min)
```

`attributions.py` samples 200 Tier 0 test sequences **that contain at least one
embedded GATA1 instance** (seed 565) and writes `results/e2/attr_ism.npy` and
`attr_deeplift.npy`, both `(200, 4, 101)` — handoffs H6 and H7. `e2_report.py`
writes `e2_summary.csv`, `e2_per_sequence.csv`, `deletion_curves.csv`,
`motif_copies.csv` and five figures.

**Modelling choices to state in the report:**

- **Both methods are computed on P(bound), not the logit.** ISM is defined as a
  change in predicted probability, so DeepLIFT is attributed through the sigmoid
  to put the two on one scale.
- **ISM position score:** mean over the three alternative bases of
  P(original) − P(mutant). **DeepLIFT position score:** sum of all four channel
  contributions, since a non-zero reference gives the unobserved channels a
  difference-from-reference too.
- **DeepLIFT reference:** average of 10 dinucleotide-preserving shuffles of the
  input, never an all-zero one-hot. The uniform 0.25 reference is run as well.
- **Only sequences containing a motif are sampled.** The motif AUPRC has no
  ground truth when the mask is empty, and the deletion curve needs a prediction
  with somewhere to fall.
- **Deletion ties are broken at random, not by index.** Background positions
  often score exactly 0; `argsort` would delete them left to right and turn the
  control into a positional effect.
- **DeepLIFT Rescale satisfies completeness to within about 7%** on this
  architecture (`sum(attr)` vs `P(x) − P(reference)`). The residual is the two
  max operations, `MaxPool1d` and the global max pool, which Rescale handles by
  gradient.

**Two results that contradict the handout, and one that confirms it.**

| | ISM | DeepLIFT (shuffled) | DeepLIFT (uniform) | Random |
|---|---|---|---|---|
| Motif AUPRC, median | 0.762 | 0.755 | 0.761 | 0.178 |
| Deletion AUC, median (lower better) | 0.311 | 0.281 | — | 0.433 |
| Seconds per sequence | 0.050 | 0.020 | — | — |

PDF Section 7.4 reports DeepLIFT beating ISM on motif AUPRC (0.68 vs 0.47) and
ISM winning the deletion curve. We measure **a tie on AUPRC** (paired Wilcoxon
p = 0.10) and **DeepLIFT slightly ahead on the deletion curve**. Reference
sensitivity does reproduce: shuffled vs uniform agree at Spearman 0.947 and the
median change in motif AUPRC is exactly 0.0000, so the reference choice does not
matter here. ISM vs DeepLIFT agreement is Spearman 0.741 (IQR 0.664–0.792).

The handout attributes its gap to ISM saturating when several motif copies are
present. That is not what the data shows, and `python src/e2_report.py`
reproduces the table below (`results/e2/motif_copies.csv`):

| embedded copies | n | ISM, all copies | DeepLIFT, all copies | ISM, top copy only | DeepLIFT, top copy only |
|---|---|---|---|---|---|
| 1 | 73 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 65 | 0.646 | 0.612 | 1.000 | 1.000 |
| 3 | 62 | 0.704 | 0.726 | 1.000 | 1.000 |

Both methods are perfect on single-instance sequences and both fall by the same
amount on multi-instance ones, so the loss is not ISM-specific. Scoring each
sequence against only the instance carrying the most attribution restores both
methods to exactly 1.000. The network ends in a **global max pool**, so its
output is driven by the single best motif match; the attributions mark that copy
correctly while the ground-truth mask marks every copy. The multi-copy AUPRC
loss is the metric over-specifying, not the attribution failing — and it is
visible directly in `attribution_logo.png`, where the first of three embedded
instances receives no attribution from either method. This belongs in the
discussion section as a limitation of motif AUPRC as an attribution metric.

### Seeds

| What | Seed |
|---|---|
| Tier 0 simulation, main dataset (`data/tier0.npz`) | 0 |
| Tier 0 simulation, independent dataset for the second model (`data/tier0_sim1.npz`) | 1 |
| Tier 0 model 1 (`models/tier0_seed1.pt`, trained on `tier0.npz`) | 1 |
| Tier 0 model 2 (`models/tier0_seed2.pt`, trained on `tier0_sim1.npz`) | 2 |
| Tier 1 model (`models/tier1_seed1.pt`) | 1 |
| E2 sequence sample, and the DeepLIFT shuffled reference | 565 |
| E2 random-attribution control, and the deletion-curve background | 566 |
| E2 deletion tie-break | 567 |
| E2 example sequence for `attribution_logo.png` | 569 |

PDF Section 2 requires the second Tier 0 model to be trained on an
*independently simulated* dataset, so model 2 uses both a different simulation
seed and a different training seed. **All Tier 0 experiments (E2, E3, E4) use
`data/tier0.npz` and `models/tier0_seed1.pt`;** model 2 is only for transferability.

### Shared interfaces

```python
import sys; sys.path.insert(0, "src")
from model import load_model, predict_proba          # H1
from data import load_tier0, load_splits, onehot

model = load_model("models/tier0_seed1.pt")           # eval mode, CPU; model(x) returns logits (N,)
(train, val, test), d = load_tier0("data/tier0.npz")  # H2: d["seqs"], d["y"], d["split"], d["mask"], d["starts"]
p = predict_proba(model, onehot(test[0]))             # P(bound), shape (N,)
```

`data/tier0.npz` holds `seqs` int8 (N, 101), `y`, `split` ("train"/"val"/"test",
stratified 80/10/10), `mask` int8 (N, 101) with 1 at embedded GATA1 positions,
and `starts` (N, 3) with each instance's start position (-1 if unused).
`data/gata1_tier0.meme` is the GATA1 matrix for FIMO, with the simulation's
background (0.3/0.2/0.2/0.3). Motifs are embedded on the forward strand only.

### Model and training

The architecture is the one in PDF Section 2 (Conv 4→64 k15, ReLU, MaxPool 2,
Conv 64→64 k7, ReLU, global max pool, Linear 64→32, ReLU, Linear 32→1).
Training uses Adam (lr 1e-3, weight decay 1e-2), batch 128, at most 60
epochs, and early stopping on validation AUROC (patience 5, best epoch
restored). It runs on CPU and is deterministic. Weight decay was chosen
from {1e-4, 1e-3, 1e-2, 3e-2, 1e-1} (plus dropout 0.3) by validation AUROC
on Tier 0 seed 1 only. The test split was not used for that choice.

## Before you ask a question

Section 6 of the PDF documents three failure modes in DiCE that look like your
bug but are not. If a counterfactual method silently returns nothing, read that
section before changing any hyperparameter.
