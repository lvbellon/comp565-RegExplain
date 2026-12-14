# COMP 565 Fall 2026 Course Project: RegExplain

Everything in this folder supports the project described in
`COMP565_Fall2026_Course_Project_RegExplain.pdf`, the course handout, kept here as
distributed by the instructor at <https://github.com/yueliyl/RegExplain>.
**Read the PDF first.** Deadline: 15 December 2026.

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

**Python 3.11 or newer is required.** numpy, pandas, scikit-learn and scipy at
the pinned versions all declare `Requires-Python >=3.11`, so on a machine whose
`python3` is older the install below fails at dependency resolution rather than
at run time. Check with `python3 --version` first, and if it is older, name a
newer interpreter explicitly (`python3.12 -m venv .venv`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones the project description was
written and tested against. `dice-ml` in particular behaves differently across
releases, and Sections 4 and 6 of the PDF describe the pinned version. If you
upgrade it, you are on your own.

## Loading the Tier 1 data

`tier1_CTCF_K562.npz` is **not in this repository**: the project description,
Section 10, says to reference it by name rather than commit it. Download it
from the course page and drop it in the repository root; `.gitignore` keeps it
out. The `.meme` and `.json` that travel with it are small and are committed,
so only the `.npz` is missing.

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
source .venv/bin/activate                   # see REPRODUCIBILITY.md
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

`e1_report.py` covers the three models it needs the training data for, so
`e1_metrics.csv` holds three of the four rows of Table 1 in the report. The
Tier 1 seed 2 row comes from `results/e1/tier1_seed2_metrics.json`, written by
the `train.py` command above and committed here. `e1_summary.json` also gains
`brier` and `calibration_gap` per model, the two calibration numbers quoted in
the report, on any run that has `tier1_CTCF_K562.npz` present.

The report gives the calibration as two numbers and the filter recovery as
correlations, and points here for the plots behind them.

**Calibration on the held-out test splits**, ten quantile bins against the
diagonal. Brier score 0.094 on Tier 0 seed 1 and 0.040 on Tier 1; mean gap
between predicted and observed positive frequency 0.033 and 0.019.

![Calibration on the held-out test splits](results/e1/calibration.png)

**First-layer filters closest to GATA1**, Tier 0 seed 1, beside the matrix that
generated the data. Matching all 64 filters to it by Pearson correlation at the
best offset gives a median of 0.934 (IQR 0.813 to 0.988) with a best filter at
1.000. On Tier 1 against JASPAR MA0139.2 the median is 0.723 (IQR 0.588 to
0.874) with a best of 0.969, lower as expected since real peaks also contain
cofactor motifs and repeats a filter can spend itself on.

![First-layer filters closest to GATA1, Tier 0 seed 1](results/e1/filters_tier0_seed1.png)

The Tier 1 logos are in `results/e1/filters_tier1_seed1.png`, and the
distribution of all 64 correlations per model in `filter_match_distribution.png`.


### Reproduce E2 (attributions)

Needs `data/tier0.npz` and `models/tier0_seed1.pt` from the E1 step above. The
numbers below were regenerated on December 11 against the **committed**
checkpoint; the first E2 run (November 30) predated it and used a locally
trained file at the same path, so its tables were off by about 0.03 AUPRC.
See `REPRODUCIBILITY.md`.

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
| Motif AUPRC, median | 0.730 | 0.732 | 0.736 | 0.178 |
| Deletion AUC, median (lower better) | 0.304 | 0.276 | — | 0.424 |

PDF Section 7.4 reports DeepLIFT beating ISM on motif AUPRC (0.68 vs 0.47) and
ISM winning the deletion curve. We measure **neither**: the AUPRC gap is
**negligible but not a tie**, and it runs the other way from the handout.
DeepLIFT's median is 0.001 higher, yet on the paired signed-rank test ISM wins
102 of the 200 sequences and the test favours ISM at p = 0.040
(`motif_auprc_ism_vs_deeplift_wilcoxon` in `e2_summary.json`). The median and
the paired test disagree in direction because the per-sequence differences are
tiny: mean 0.004 AUPRC against an IQR spanning 0.57 to 1.00. Report the effect
size, not the p — at n = 200 a 0.004 difference is detectable and still means
nothing. **DeepLIFT is slightly ahead on the deletion curve.**

Do not compute this test from `e2_per_sequence.csv`: it is written at `%.6f`,
which turns 31 exact ties into 59, and Wilcoxon drops ties, so the CSV gives a
spuriously weak p = 0.073. `e2_report.py` computes it from the full-precision
arrays. Reference
sensitivity does reproduce: shuffled vs uniform agree at Spearman 0.947 and the
median change in motif AUPRC is exactly 0.0000, so the reference choice does not
matter here. ISM vs DeepLIFT agreement is Spearman 0.743 (IQR 0.674–0.789).

Timing is deliberately not tabulated. DeepLIFT is the cheaper method on any
machine — one backward pass per sequence against ISM's 303 forward passes, the
10 reference shuffles being averaged into a single baseline, not 10 passes —
but the ratio is not portable: 2.5x on the Windows machine E2 was first run on,
60x here. `seconds_per_sequence` in `attr_settings.json` is the measured value
and is the one field of E2 that does not reproduce.

The handout attributes its gap to ISM saturating when several motif copies are
present. That is not what the data shows, and `python src/e2_report.py`
reproduces the table below (`results/e2/motif_copies.csv`):

| embedded copies | n | ISM, all copies | DeepLIFT, all copies | ISM, top copy only | DeepLIFT, top copy only |
|---|---|---|---|---|---|
| 1 | 73 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 65 | 0.634 | 0.612 | 1.000 | 1.000 |
| 3 | 62 | 0.688 | 0.678 | 1.000 | 1.000 |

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
Figures in the report, plus the per-sequence distributions behind them.

**Deletion curve** (report Figure 2a) and **a bound Tier 0 sequence as a logo
scaled by attribution** with the planted GATA1 positions marked (Figure 2b).

![Deletion curve](results/e2/deletion.png)

![Attribution logo for a bound Tier 0 sequence](results/e2/attribution_logo.png)

Per-sequence distributions, not in the report: motif AUPRC, ISM/DeepLIFT
agreement, reference sensitivity, and AUPRC against the number of planted copies.

![Motif AUPRC per sequence](results/e2/motif_auprc.png)

![ISM versus DeepLIFT agreement](results/e2/agreement.png)

![Reference sensitivity](results/e2/reference_sensitivity.png)

![Motif AUPRC by number of planted copies](results/e2/motif_copies.png)

### Reproduce E3 (counterfactuals)

```bash
python src/e3_run.py     --tier 0 --n 50      # generate, all three methods (~10 min)
python src/e3_metrics.py --tier 0             # Section 7.2 table + alignment figures
python src/e3_run.py     --tier 1 --n 50      # Tier 1 transfer check
python src/e3_metrics.py --tier 1 --metrics motif_creation_rate_pct transferability_pct
```

Query inputs are test sequences the model scores negative (P(bound) < 0.5),
sampled with `--seed 0`. All three methods see the **same inputs and the same
editable window**, which is what makes the table comparable. Outputs land in
`results/e3/tier{0,1}/`: `cfs_<method>.csv` (handoff H8), `per_cf_<method>.csv`,
`e3_metrics.csv`, and `alignment_<method>.png`.

**Modelling choices to state in the report:**

- **Editable window: the central 41 bp (`p030`–`p070`).** A motif in a
  summit-centred window sits near the middle, and 41 mutable positions keep the
  gradient search tractable.
- **Greedy produces its k counterfactuals by restarts.** Plain greedy is
  deterministic and yields one counterfactual per input, so run *r* takes the
  *r*-th best first substitution and then continues greedily. It is a restart
  strategy, not a different algorithm.
- **FIMO is thresholded on p < 1e-4** (memelite's default). memelite
  deliberately does not compute q-values, and we do **not** apply
  Benjamini-Hochberg.
- **Tier 1's second model** (`models/tier1_seed2.pt`) differs only in training
  seed, since Tier 1 data is fixed and cannot be independently resimulated.
  Tier 0's second model is the stronger check: different data *and* seed.

If DiCE ever returns nothing, add `--probe` to print the loss components
**before** touching a hyperparameter (PDF Section 6).

**A result that contradicts the handout.** PDF Section 3 says to expect a
*lower* motif creation rate on Tier 1. We measure the opposite for two of the
three methods (genetic 69.0% vs 30.0%, greedy 34.5% vs 6.5%). The explanation
is measurable, and `python src/e3_tier_gap.py` reproduces it:

| | Tier 0 (GATA1) | Tier 1 (CTCF) |
|---|---|---|
| mean GC of query sequences | 0.395 | 0.567 |
| median best-hit p-value of the originals | 2.8e-03 | 1.8e-03 |
| originals already at p < 1e-3 | 10/50 | 18/50 |

Tier 1 negatives are dinucleotide shuffles **of the positives**. The shuffle
destroys motif syntax but preserves the exact GC- and CpG-rich composition of
real CTCF peaks, which is the composition the CTCF PWM is built from, so the
originals start closer to threshold and a couple of edits push them over. The
Tier 0 background (A/C/G/T = 0.3/0.2/0.2/0.3) has no relationship to GATA1.
This is a limitation of dinucleotide-shuffled negatives as a *counterfactual*
testbed, and belongs in the discussion section.

Report Figure 3: two Tier 0 inputs drawn at random (seed 0), each above its
valid counterfactuals, edits marked and FIMO hits annotated. The genetic panel
is not in the report.

![DiCE gradient alignment, Tier 0](results/e3/tier0/alignment_gradient.png)

![Greedy alignment, Tier 0](results/e3/tier0/alignment_greedy.png)

![DiCE genetic alignment, Tier 0](results/e3/tier0/alignment_genetic.png)

The Tier 1 equivalents are in `results/e3/tier1/`.

### Reproduce E4 (where attributions and counterfactuals meet)

E4 asks whether the positions a counterfactual edits are the positions an attribution ranks
highest (overlap), and whether those positions are needed or sufficient to flip the label
(necessity and sufficiency). Everything here runs on Tier 0, with `models/tier0_seed1.pt` and the
50 query sequences of E3 (`results/e3/tier0/queries.csv`).

**Why E4 has its own attribution run.** The E2 maps (`results/e2/`) cover 200 test *positives*
(sequences with an embedded motif). The E3 queries are test sequences the model scores
*negative*, and the two sets share only 4 of 50 sequences. Overlap computed from the E2 maps would
use 4 sequences, so `e4_attributions.py` recomputes ISM and DeepLIFT on the E3 queries (handoff
H11), with the same functions and conventions as E2.

**Needs:** E1 to E3 outputs in place: `data/tier0.npz`, `models/tier0_seed1.pt`, and
`results/e3/tier0/{queries.csv,cfs_gradient.csv,cfs_genetic.csv,cfs_greedy.csv}`.

**E4.1, overlap:**

```bash
python src/e4_attributions.py                  # ISM + DeepLIFT on the 50 E3 queries   (~1 min)
python src/overlap.py                          # precision@k + random control          (seconds)
```

**E4.2, necessity and sufficiency.** One CSV per configuration in `results/e4/ns_runs/`;
configurations that already exist are skipped, so every command can be interrupted and re-run.

```bash
python src/necsuf.py --methods greedy                                                      # 50 inputs, no time limit
python src/necsuf.py --methods genetic  --modes sufficiency --n 30
python src/necsuf.py --methods genetic  --modes necessity   --n 30 --timeout 60
python src/necsuf.py --methods gradient --modes sufficiency --n 30 --timeout 300
python src/necsuf.py --methods gradient --modes necessity   --n 30 --timeout 300
```

**Retries.** Some DiCE queries hit the time limit. `--retry-timeouts` re-runs only the inputs
whose saved result is a `TimeoutError`, with the (larger) `--timeout` given now, and updates the
CSV in place (column `rerun_timeout`). Limits in our run: genetic retries at 300 s, gradient
retries at 900 s.

**Retries applied in our run.** Our run retried only part of the timeouts of some cells, so that
the cost stayed bounded. The exact ids and limits are stored in the CSVs (column
`rerun_timeout`) and listed by:

```bash
python src/retry_log.py        # writes results/e4/retry_log.txt
```

The ids are the inputs that timed out in *our* run; DiCE genetic is unseeded and timeouts depend
on machine speed, so a fresh run can time out on different inputs. A retry command has this form
(one attribution per terminal in our run; `--ids` is optional and restricts the retry to those
inputs):

```bash
python src/necsuf.py --methods gradient --modes necessity --ks 5 --attrs ism --n 30 \
    --retry-timeouts --timeout 900 --ids <ids from retry_log.txt>
```

Do not run `--report` while another `necsuf.py` process is still writing CSVs.

**Report and figures.**

```bash
python src/necsuf.py --report                              # the figure used in the report
python src/necsuf.py --report --final-budget               # optional: both rows after retries
```

`--report` writes `results/e4/necsuf_summary.csv` and `results/e4/necsuf.png`. By default the
necessity row is drawn from `*_base_pct` (same time limit for every attribution) and the
sufficiency row from `*_pct` (after retries); the figure title says so. `--final-budget` draws
both rows from `*_pct` and overwrites `necsuf.png`, so copy the default figure first if you want
to keep both. The report uses the default figure (reasons under "Time limits").

Rough cost on a laptop CPU (our runs, approximate): greedy seconds; genetic sufficiency about
3 min per configuration; genetic necessity 5 to 25 min per configuration; DiCE gradient 40 min
or more per configuration, because one query takes about 80 s.

**Outputs**

| File | Content |
|---|---|
| `results/e4/attr_{ism,deeplift}_queries.npy` | (50, 4, 101) attribution maps, rows follow `queries.csv` (H11) |
| `results/e4/pos_{ism,deeplift}_queries.npy` | (50, 101) per-position scores used for the top-k |
| `results/e4/overlap_summary.csv`, `overlap_per_cf.csv` | precision@k, control, 95% intervals (valid and unique CFs) |
| `results/e4/overlap_summary_allcfs.csv` | same table over every returned CF (`--all-cfs`) |
| `results/e4/overlap_precision.png` | overlap figure |
| `results/e4/ns_runs/*.csv` | per input and configuration: allowed positions, CFs found, valid CFs, error, `rerun_timeout` |
| `results/e4/necsuf_summary.csv` | necessity and sufficiency table (both `*_pct` and `*_base_pct`) |
| `results/e4/retry_log.txt` | retries applied (ids and limits), from `src/retry_log.py` |
| `results/e4/necsuf.png` | necessity (base limit) and sufficiency (after retries) figure; the last `--report` run decides what it shows |

**Definitions (state these in the report)**

* **Editable window**: positions 30 to 70, the same 41 bp as E3. Top-k positions are chosen inside
  the window by `|score|` of the *original* sequence; random sets are drawn from the window too.
* **Position scores** are those of E2, on P(bound): ISM = mean over the three alternative bases of
  P(original) minus P(mutant); DeepLIFT (Captum, Rescale) = sum of the four channel contributions,
  reference = average of 10 dinucleotide shuffles.
* **precision@k** of a counterfactual with edited set E (distinct positions) = |E ∩ top-k| / min(k, |E|). By default
  only valid (P(bound) >= 0.5) and unique counterfactuals are used, the same ones Table 3 of the
  report counts as valid; `python src/overlap.py --all-cfs` uses every returned row instead
  (`results/e4/overlap_summary_allcfs.csv` holds that earlier run). The random
  control is exact, `max(k, |E|) / 41`, so it has no sampling noise. Means are taken per input
  first, then over inputs, with a 95% bootstrap interval over inputs.
* **Necessity of S**: only the positions in S may change; reported as the share of inputs that
  still get a valid counterfactual. **Sufficiency of S**: S is frozen, the rest of the window may
  change; reported, as the project PDF defines it, as the share of inputs whose counterfactual the
  freeze destroys. (These labels are the PDF's; they are the reverse of the usual causal usage.
  Use the PDF's terms in the report text.) S = top-5 or top-10 by ISM, by DeepLIFT, or k random
  positions.
* **Valid** = P(bound) >= 0.5 under the seed-1 model, as in E3. Only inputs that had a valid
  counterfactual in E3 are counted (`baseline_valid`); in our run that is every input.

**Time limits (needed to read the DiCE numbers)**

DiCE has no time limit and, when the editable set is too small to flip an input, can search for
hours. With `--timeout` each DiCE query runs in a child process that is killed at the limit, and
the input is recorded as "no counterfactual within the budget" (error column starts with
`TimeoutError`). Limits used: genetic 60 s, gradient 300 s; retries as above.

* A timeout is **not** a proof that no counterfactual exists. Necessity values for the DiCE
  methods are lower bounds, comparable across attributions within a method but not with greedy,
  which has no limit.
* Retries were not applied equally to every attribution. So `necsuf_summary.csv` has two versions
  of each percentage: `*_pct` (after retries) and `*_base_pct` (any input that needed a retry
  counts as unsolved, which is the base limit for every attribution). Necessity uses
  `*_base_pct`, because retries were uneven. Sufficiency uses `*_pct`, because in the base version
  every retried input would count as "destroyed", which is a clock artifact.
* **Not every failure is a time limit.** Some DiCE queries finish without a counterfactual
  (`UserConfigValidationException: No counterfactuals found`; the message is truncated in our
  count). Failures per configuration, from the saved CSVs (configurations not listed have none):

| Configuration | Time limit | DiCE "no counterfactuals" |
|---|---|---|
| genetic necessity, DeepLIFT k=5 | 15 | 3 |
| genetic necessity, DeepLIFT k=10 | 2 | 0 |
| genetic necessity, ISM k=5 / k=10 | 5 / 1 | 0 |
| genetic necessity, random k=5 / k=10 | 19 / 5 | 0 |
| gradient necessity, DeepLIFT k=5 | 14 | 7 |
| gradient necessity, DeepLIFT k=10 | 17 | 0 |
| gradient necessity, ISM k=5 | 2 | 3 |
| gradient necessity, ISM k=10 | 1 | 2 |
| gradient necessity, random k=5 | 14 | 6 |
| gradient necessity, random k=10 | 18 | 0 |
| gradient sufficiency, DeepLIFT k=10 | 0 | 3 |
| gradient sufficiency, ISM k=5 / k=10 | 0 / 0 | 1 / 1 |
| gradient sufficiency, random k=10 | 0 | 1 |

  To regenerate it, count the inputs with `n_valid == 0` in each `results/e4/ns_runs/*.csv` by the
  start of their `error` value (`TimeoutError` versus `RuntimeError: UserConfigValidation...`).
* **Sufficiency counts every input without a counterfactual as "destroyed"**, including DiCE "no
  counterfactuals found". The small DiCE-gradient values (3 to 10%) are therefore inputs where
  DiCE returned nothing with S frozen. DiCE does not show that none exists, and the random control
  gives the same order (0 to 1 input of 30), so we do not read them as an effect of freezing the
  top positions.
* **Sample sizes:** overlap uses all 50 inputs; necessity and sufficiency use 50 for greedy and
  the first 30 of the 50 for DiCE genetic and gradient.
* **Parallel runs.** The first gradient cells (ISM necessity, and sufficiency for all three
  attributions at k=10 and ISM and DeepLIFT at k=5) ran one at a time with default thread
  settings. The later gradient cells (DeepLIFT and random necessity at k=5 and k=10, random
  sufficiency at k=5) ran as five parallel processes with `OMP_NUM_THREADS=1` and
  `MKL_NUM_THREADS=1`, and so did the retries (up to eight at once). The time limit counts
  wall-clock seconds, so a loaded machine can turn slow queries into timeouts.

**Safety checks built into `necsuf.py`**

* A masked greedy must reproduce `results/e3/tier0/cfs_greedy.csv` when the whole window is
  allowed (`selftest ok` at the start of each run).
* Every counterfactual may differ from its input only at allowed positions; the run aborts
  otherwise, because the freeze would not have worked.
* DiCE errors are counted and printed, never hidden. If every query of a configuration fails, run
  `python src/counterfactuals.py --smoke --probe` before trusting anything (PDF Section 6).

**E4 seeds**

| What | Seed |
|---|---|
| E3 query inputs | `--seed 0` (E3) |
| DeepLIFT reference shuffles | 565 |
| Random-control position sets | `np.random.default_rng([565, input_id, k])` |
| Bootstrap intervals | 565 |
| DiCE genetic | not seeded by `generate_cfs`: numbers vary slightly between runs |

`e4_attributions.py`, `overlap.py` and greedy are deterministic. DiCE results also depend on
machine speed through the time limits, so re-running genetic or gradient can move individual cells
by a few inputs. The pattern we expect to hold: ISM above random at top-5 in all three methods;
DeepLIFT near random for the two DiCE methods, with greedy intermediate (60% vs 34% at top-5);
sufficiency near 0 for every set.

Report Figure 4: necessity (top row) and sufficiency (bottom row) of the top-k
positions by ISM, by DeepLIFT, and of k random positions. Error bars are 95%
Wilson intervals. The overlap precision plot is not in the report.

![Necessity and sufficiency](results/e4/necsuf.png)

![Edit-attribution overlap precision](results/e4/overlap_precision.png)

### Reproduce the Ledidi extension (Section 8)

Ledidi optimises an output loss plus a weight `l` times the number of edited positions, so
minimality sits in the loss rather than in a pruning step afterwards, and it samples hard one-hot
sequences through a Gumbel-softmax instead of scoring a soft relaxation. The two rows labelled
`Ledidi` in Table 3 of the report come from here. It runs on Tier 0 only, on the same 50 E3 query
sequences, the same central 41 bp window and the same two models, scored with the same code that
produced the DiCE rows (`e3_metrics.py`, imported rather than reimplemented).

**Needs:** E1 and E3 outputs in place: `models/tier0_seed1.pt`, `models/tier0_seed2.pt`,
`data/gata1_tier0.meme` (written by `simulate_tier0.py`) and
`results/e3/tier0/queries.csv`. The second-seed model is required: transferability is
measured against it. The run aborts if the local model does not reproduce E3's `p_seed1`,
which is the check that keeps both sections on the same weights; `--allow-model-mismatch`
overrides it, and the gap we measured was 5e-7.

```bash
python src/ledidi_ext.py --l 0.1     # Ledidi's default penalty
python src/ledidi_ext.py --l 0.03    # the lower penalty
```

Each run writes `results/ext/ledidi_l<l>/` (the directory name follows `--l`; `--tag` or `--out`
override it) containing `cfs_ledidi.csv`, `per_cf_ledidi.csv`, `ledidi_metrics.{csv,json}`,
`comparison.csv` against the DiCE rows, `alignment_ledidi.png` and `run_config.json`, which
records every parameter and the measured seconds per query.

Defaults match the reported runs and need no flags: target 0.9, tau 1.0, learning rate 1,
batch size 16, at most 1000 iterations, early stopping after 100 without improvement, k = 4,
CPU, seed 700 (701 for the figure). Budget roughly 9 minutes per setting on a laptop CPU
(10.6 and 9.1 seconds per query for `l = 0.1` and `l = 0.03`).

Report Figure 5: one Tier 0 input above its four Ledidi counterfactuals at
`l = 0.03`, edits marked and FIMO hits annotated. The input is drawn at random
(seed 701) from those that yielded a valid counterfactual. Failures are shown,
not filtered.

![Ledidi alignment, Tier 0, l = 0.03](results/ext/ledidi_l0.03/alignment_ledidi.png)

The same at `l = 0.1`, Ledidi's default penalty, where the lower validity rate
leaves a smaller pool to draw the example from.

![Ledidi alignment, Tier 0, l = 0.1](results/ext/ledidi_l0.1/alignment_ledidi.png)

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
| E3 query inputs | 0 |
| E4 (see the E4 seeds table above) | 565 |
| Ledidi extension, counterfactual generation | 700 |
| Ledidi extension, example sequence for `alignment_ledidi.png` | 701 |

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