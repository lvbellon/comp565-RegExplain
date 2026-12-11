# COMP 565 RegExplain: Team Handoff

Nov 25, 2026 · @Pedro

## Project at a glance

We are doing **Option A, RegExplain**, as a team of 3. The report is due **Dec 15, 2026** on MyCourses (Assignments → Final Project - RegExplain). Our internal target is a complete draft by **Dec 6**.

**The question we must answer:** when a counterfactual (a nearby sequence the model scores differently) turns an unbound sequence into a bound one, does it write the TF's (transcription factor's) real motif, or just noise the model happens to like?

| Item | What it is |
| --- | --- |
| Model | One small CNN (convolutional neural network) predicting TF binding from 101 bp (base pairs) of DNA |
| Tier 0 data | A simulation we write ourselves: background DNA with GATA1 motifs embedded, so we know exactly which positions matter |
| Tier 1 data | Real CTCF ChIP-seq peaks in K562 cells, supplied in the repo (`tier1_CTCF_K562.npz`) |
| xAI (explainable AI, attribution) methods | ISM (in-silico mutagenesis) and DeepLIFT |
| cAI (counterfactual AI) methods | DiCE gradient, DiCE genetic, greedy baseline |
| Experiments | E1 train, E2 attributions, E3 counterfactuals, E4 where attributions and counterfactuals meet |
| Extra for a team of 3 | **One optional extension is required**: we plan Ledidi (a published DNA-editing method) |
| Report | Up to 8 pages including figures, tables and references, 11 pt Arial or Times New Roman, 2 cm margins |
| Also submit | Code repository with README + `requirements.txt` + seeds, and a separate **contributions** file |

Source material: [RegExplain repository](https://github.com/yueliyl/RegExplain) and the PDF inside it (`COMP565_Fall2026_Course_Project_RegExplain.pdf`). Everyone reads the PDF first, especially Section 6 (Making DiCE work on DNA) and Section 12 (Pitfalls).

## Timeline

&#91;embedded content: team timeline · 3 people, Nov 25 to Dec 15\]

All models are ready by Nov 27, so Persons 2 and 3 work in parallel from then on. The DiCE checkpoint on Nov 30 decides whether Person 1 helps with DiCE before Ledidi. Everything after Dec 6 is review and buffer.

## Roles

Each person owns one part of the pipeline end to end, from code to figures to the report section. Names are placeholders until the group confirms who takes what.

| Role | Owner | Owns | Grading points tied to this role |
| --- | --- | --- | --- |
| **Person 1: Data & models** | *TBD* | Tier 0 simulation, all CNN training (2 seeds on Tier 0, 1 on Tier 1), E1, the **Ledidi extension**, repository and reproducibility | Data & model 20, Reproducibility 5, Extension +5 |
| **Person 2: Attributions (xAI)** | *TBD* | E2 (ISM vs DeepLIFT), E4 (overlap, necessity, sufficiency) | E2 25, E4 15 |
| **Person 3: Counterfactuals (cAI)** | *TBD* | E3 on Tier 0 and Tier 1 (DiCE gradient, DiCE genetic, greedy), FIMO motif scanning, transferability | E3 25 |
| **Everyone** | All | Their own report section, figures and contributions paragraph; review one other person's section | Report quality 10 |

**Load balancing rule:** Person 3 carries the hardest step (DiCE on DNA). If DiCE is not working by **Nov 30**, Person 1 joins Person 3 to instrument the loss (PDF Section 6) before starting Ledidi.

## Shared setup and conventions

Everyone uses the same environment, seeds and file names from day 1, so outputs plug into each other without fixes.

**Environment (everyone, on Nov 25 to 26):**

```bash
git clone https://github.com/lvbellon/comp565-RegExplain
cd comp565-RegExplain
python3 -m venv .venv && source .venv/bin/activate   # needs Python >= 3.11
pip install -r requirements.txt
pip install captum dice-ml memelite logomaker   # if not already pinned
python3 tier1_loader.py tier1_CTCF_K562.npz      # prints split sizes: 29,388 / 3,174 / 7,438
```

Pinned versions from the reference run: torch 2.14.1, captum 0.9.0, **dice-ml 0.12** (do not upgrade; its behaviour changes across releases), memelite 0.5.0, numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0.

**Suggested repository layout:**

| Folder / file | Contents | Owner |
| --- | --- | --- |
| `src/simulate_tier0.py` | Tier 0 simulation (must be a script, not a pasted data file) | Person 1 |
| `src/model.py` | The CNN class, shared by everyone | Person 1 |
| `src/train.py` | Training for Tier 0 (2 seeds) and Tier 1 | Person 1 |
| `src/attributions.py` | ISM, DeepLIFT, deletion curve | Person 2 |
| `src/counterfactuals.py` | DiCE gradient, DiCE genetic, greedy, FIMO scoring | Person 3 |
| `src/overlap.py` | E4 precision@k, necessity, sufficiency | Person 2 |
| `src/ledidi_ext.py` | Ledidi extension | Person 1 |
| `data/` | Generated Tier 0 data (git-ignored) | Person 1 |
| `models/` | Saved weights. **Committed** since Dec 4: the checkpoints are about 140 KB each, so `.gitignore` keeps `models/*` out but allows `*.pt`, and everyone runs against the same weights instead of passing a file around | Person 1 |
| `results/` | CSV tables and figures, one subfolder per experiment (`e1/`, `e2/`, `e3/`, `e4/`, `ext/`) | Each owner |
| `README.md` | Exact commands to reproduce every table and figure | Person 1, everyone adds their commands |

**Conventions:**

- **Seeds:** simulation seed 0; Tier 0 models seed 1 (main) and seed 2 (second model, for transferability); Tier 1 model seed 1. Record every seed in the README.
- **Encoding:** A, C, G, T = 0, 1, 2, 3 everywhere (same as `tier1_loader.py`). One-hot shape is (N, 4, 101).
- **Do not commit** the `.npz` file; reference it by name.
- **Branches:** one branch per person (`data-models`, `xai`, `cai`), merge to `main` through small pull requests; never push broken code to `main`.
- **Terms:** we use the PDF's words in code and report ("counterfactual", "attribution", "editable window", "motif creation rate") and do not switch to synonyms.

## Handoff interfaces

The one handoff that blocks everyone is **Person 1's trained models by Nov 26**; after that, Persons 2 and 3 work in parallel and meet again at E4.

| # | Artifact | From → To | Format | Needed by |
| --- | --- | --- | --- | --- |
| H1 | CNN class + loading function | P1 → P2, P3 | `src/model.py` with `load_model(path)` returning a model in eval mode that takes (N, 4, 101) and returns logits | Nov 26 |
| H2 | Tier 0 dataset + ground-truth mask | P1 → P2, P3 | `data/tier0.npz`: `seqs` int8 (N, 101), `y`, `split`, `mask` (N, 101) with 1 at embedded motif positions | Nov 26 |
| H3 | Tier 0 models, seed 1 and seed 2 | P1 → P2, P3 | `models/tier0_seed1.pt`, `models/tier0_seed2.pt`, on branch `data-models` since Dec 4 | Nov 26 |
| H4 | GATA1 motif in MEME format (for FIMO on Tier 0) | P1 → P3 | `data/gata1_tier0.meme`, built from the 7-position matrix in PDF Section 3 | Nov 26 |
| H5 | Tier 1 model | P1 → P3 | `models/tier1_seed1.pt`, same branch (`tier1_seed2.pt` is there too, since `results/e1/tier1_seed2_*` was computed from it) | Nov 28 |
| H6 | The 200 E2 test sequences | P2 → P3 | `results/e2/e2_indices.csv` (fixed, randomly sampled, seed recorded) | Nov 28 |
| H7 | Attribution maps (ISM and DeepLIFT) | P2 → P3, P1 | `results/e2/attr_ism.npy`, `results/e2/attr_deeplift.npy`, shape (N, 4, 101) or (N, 101) | Nov 30 |
| H8 | Counterfactuals for the E3 inputs, all 3 methods | P3 → P2, P1 | `results/e3/cfs_<method>.csv`: input id, cf id, sequence string, P(bound) on seed 1, P(bound) on seed 2 | Dec 1 |
| H9 | Counterfactual generation function with a position mask | P3 → P2 | `generate_cfs(seqs, method, features_to_vary)` so E4 can restrict or freeze positions | Dec 1 |
| H10 | Draft report section + figures | Everyone → everyone | Shared report document, one section per owner | Dec 4 |
| H11 | Attribution maps **on the E3 query sequences** | P2 → P2 (needed by E4) | `results/e4/attr_ism_queries.npy`, `results/e4/attr_deeplift_queries.npy`, one row per line of `results/e3/tier0/queries.csv`, in that order | before E4 overlap |

Rule: if an interface changes, the producer posts in the group chat before merging.

**H7 does not cover E4, and this is the trap to know about before starting it.** H6/H7 are the 200 sequences E2 sampled: random test sequences *with at least one embedded GATA1 instance*, mean P(bound) 0.78. E3 queries are the 50 test sequences the model scores *negative* (`results/e3/tier0/queries.csv`, `input_seed` 0). Those two sets were drawn for different purposes and barely intersect — **4 sequences out of 50**:

```
tail -n +2 results/e2/e2_indices.csv      | cut -d, -f1 | sort > /tmp/e2.txt
tail -n +2 results/e3/tier0/queries.csv  | cut -d, -f2 | sort > /tmp/e3.txt
comm -12 /tmp/e2.txt /tmp/e3.txt | wc -l     # 4  (tail -n +2 drops the
                                             # headers; without it the shared
                                             # "test_index" line counts as a
                                             # match and you get 5)
```

So E4's precision@k cannot be built from the committed `results/e2/attr_*.npy`. Doing it anyway produces a number over 4 sequences that looks like a weak or noisy result rather than a sampling mismatch, and the random control will look just as bad. Re-run ISM and DeepLIFT on the 50 E3 queries first (H11), using `models/tier0_seed1.pt` — the same checkpoint `results/e2/attr_settings.json` and `results/e3/tier0/run_config.json` both name, which is what keeps E2, E3 and E4 comparable.

**Naming the checkpoint was not enough, and this caught us.** E2 ran on Nov 30; the shared checkpoints landed on Dec 4 (H3). So until Dec 11 `results/e2/` held numbers produced by a *locally trained* `models/tier0_seed1.pt` — same path, different weights — while E3 and E4 used the committed one. P(bound) differed by up to 0.246 per sequence and motif AUPRC by about 0.03. E2 has been regenerated against the committed checkpoint and the README table updated; see the December 11 addendum in `REPRODUCIBILITY.md`. The lesson for anything still to run: assert that the model reproduces a recorded probability before trusting its output, the way `src/e4_attributions.py` does, rather than only recording the path.

## Task checklists

Tick items as you finish them; each list ends with the report pieces that person writes.

### Person 1: Data & models

- [ ] Write `simulate_tier0.py`: about 10,000 sequences of 101 bp, background probabilities A/C/G/T = 0.3/0.2/0.2/0.3, 1 to 3 GATA1 motifs at random non-overlapping positions in half of them, label 1 if any motif is present
- [ ] Use the 7-position GATA1 matrix from PDF Section 3 (consensus TGATAAG) and save the motif position mask
- [ ] Check information content: sum(P × log2(P / background)) ≈ 8.5 bits
- [ ] Check the ceiling: best log-odds window score per sequence gives AUROC ≥ 0.9 (if not, fix the matrix, not the model)
- [ ] Build the CNN exactly as in PDF Section 2 (Conv 4→64 k=15, ReLU, MaxPool, Conv 64→64 k=7, ReLU, GlobalMaxPool, Linear 64→32, ReLU, Linear 32→1)
- [ ] Train Tier 0 seed 1 and seed 2 (reference test AUROC about 0.95)
- [ ] Train the Tier 1 model on the fixed chromosome splits (expected test AUROC around 0.99 for CTCF; do not re-split)
- [ ] E1 outputs: AUROC, AUPRC (area under the precision-recall curve), calibration curve, first-layer filters as logos (logomaker), a sentence on how much of the motif layer 1 recovered
- [ ] Check GC content of Tier 1 positives vs negatives in the `.json` (0.574395 both) and write why dinucleotide-shuffled negatives matter
- [ ] Ledidi extension: run it on the same E3 inputs and editable window, predict beforehand which metrics it wins, score it with Person 3's metric code
- [ ] Reproducibility pass from a clean environment on Dec 5
- [ ] Write: Data and model section, Ledidi paragraph, README

### Person 2: Attributions (xAI)

- [ ] Sample 200 Tier 0 test sequences at random (record the seed) and share the indices (H6)
- [ ] ISM: for each position, substitute the 3 other bases, record the change in predicted probability (303 forward passes per sequence, batched)
- [ ] DeepLIFT with Captum, reference = average of 10 dinucleotide shuffles of the input (never all zeros)
- [ ] Rerun DeepLIFT with a uniform 0.25 reference and report the Spearman correlation between the two
- [ ] Motif AUPRC of |attribution| against the true mask (Tier 0 only), with a random control
- [ ] Per-sequence Spearman between ISM and DeepLIFT, reported as a distribution (median and IQR (interquartile range))
- [ ] Deletion curve: replace the top k% positions with shuffled background, plot predicted probability vs k, with a random-position control; report the area under the curve
- [ ] One figure: a bound sequence as a logo scaled by attribution, the true motif location marked underneath (randomly chosen example, not cherry-picked)
- [ ] Before any E4 number: re-run ISM and DeepLIFT on the 50 sequences in `results/e3/tier0/queries.csv` (H11). The E2 maps cover only 4 of them — see the note under the handoff table
- [ ] E4 overlap: precision@k of edited positions vs top-k ISM and top-k DeepLIFT, always next to a random control
- [ ] E4 necessity: only the top 5 / top 10 positions may change; fraction of inputs that still get a valid counterfactual
- [ ] E4 sufficiency: freeze the top 5 / top 10 positions; how many counterfactuals the freeze destroys
- [ ] Write: E2 and E4 results. **Note the handout's framing does not survive our data:** en motif AUPRC no hay ni lo uno ni lo otro: la diferencia es despreciable pero no es empate (mediana 0.730 ISM vs 0.732 DeepLIFT, pero el test apareado favorece a ISM, que gana en 102 de 200 secuencias, p = 0.040 a precisión completa; no calcular ese test desde `e2_per_sequence.csv`, que está redondeado a %.6f y da 0.073). DeepLIFT sí queda ligeramente *adelante* en la curva de deletion, and the multi-copy table shows the AUPRC loss is not ISM-specific saturation but the metric marking every embedded copy while the global max pool only uses one. Write what we measured, and say where it departs from PDF 7.4.

### Person 3: Counterfactuals (cAI)

- [ ] Set up DiCE exactly as in PDF Section 6: zero-padded column names `p000` to `p100`, `continuous_features=[]`, the `FlatWrapper`, `func="ohe-min-max"`
- [ ] Editable window: central 41 bp (`p030` to `p070`) via `features_to_vary`, and state this choice in the report
- [ ] DiCE gradient method (PyTorch backend), about 28 s per query
- [ ] DiCE genetic method (sklearn backend, `predict_proba` wrapper, `proximity_weight=0.0`)
- [ ] Greedy baseline: repeatedly make the single best substitution until the label flips (about 20 lines)
- [ ] Choose inputs: Tier 0 test sequences the model scores as negative; at least 30, aim for 50 since we are 3 people; k = 4 counterfactuals each; same inputs and window for all methods
- [ ] If DiCE returns nothing: print the loss components (probe in PDF Section 6) before changing any hyperparameter
- [ ] Metrics table (PDF Section 7.2): % valid, sparsity, proximity + GC change, diversity, motif creation rate (FIMO, p < 1e-4), drop in best-hit p-value, transferability to the seed 2 model, seconds per query
- [ ] Alignment figures: original vs counterfactuals, edited positions marked, FIMO hits annotated, including failures
- [ ] Tier 1: rerun E3 with the Tier 1 model and `tier1_CTCF_K562.meme`; report only motif creation rate and transferability; explain the gap vs Tier 0
- [ ] Share the metric code so Ledidi is scored the same way
- [ ] Write: E3 results and the main claim (sparsity and correctness are not the same thing)

## Reference numbers for sanity checks

These come from the instructor's reference run on Tier 0 (PDF Section 7.4). They are not targets: use them to tell a bug from a result. A motif AUPRC near 0.15, or DiCE returning nothing, means something is broken; a motif creation rate of 45% instead of 57% is just a different run.

**E1:** test AUROC 0.957 and 0.950 (two seeds), AUPRC 0.962 and 0.957. Below 0.85 → check the motif's information content first.

**E2:**

| Metric | ISM | DeepLIFT (shuffled reference) | Random control |
| --- | --- | --- | --- |
| Motif AUPRC | 0.47 | 0.68 | 0.14 |
| Deletion AUC (lower is better) | 0.35 | 0.40 | 0.62 |
| Spearman, DeepLIFT vs ISM |  | 0.57 (IQR 0.47 to 0.65) |  |
| Seconds per sequence | 0.014 | 0.007 |  |

Shuffled vs uniform reference agreed almost perfectly (Spearman 0.95), so "the reference choice does not matter here" may be our honest finding.

**E3:**

| Metric | DiCE gradient | DiCE genetic | Greedy |
| --- | --- | --- | --- |
| % valid counterfactuals | 100 | 100 | 100 |
| Sparsity, median edits | 7 | 26 | 2 |
| Fraction of the 41 bp window rewritten | 18% | 63% | 5% |
| Diversity, mean pairwise Hamming distance | 11.7 | 27.4 | 2.5 |
| Motif creation rate | 57% | 26% | 4% |
| Transferability to the second model | 86% | 83% | 73% |
| Seconds per query | 28.4 | 3.1 | 0.03 |

**E4:** precision@5 against ISM: gradient 0.48 (control 0.19), genetic 0.65 (control 0.61, meaning no signal), greedy 0.83 (control 0.15). Necessity of the top-5 ISM positions: 93%. Sufficiency: 0% in every setting, which is a property of the task, not a bug.

## Pitfalls and rules

Most lost points in this project come from a short list of known mistakes (PDF Sections 6 and 12); each row names who must watch for it.

| Pitfall | Rule | Watch |
| --- | --- | --- |
| Column names `p0` to `p100` in DiCE | Zero-pad to `p000` to `p100`; otherwise feature groups collide and DiCE silently returns nothing | P3 |
| `func=None` in `dice_ml.Model` | Use `func="ohe-min-max"` | P3 |
| DiCE genetic crashes with "cannot reshape array of size 0" | Call it with `proximity_weight=0.0` | P3 |
| Tuning hyperparameters when DiCE fails | Print the loss components first | P3 |
| Re-splitting Tier 1 | Never; use the fixed chromosome splits (chr1, chr2 test; chr8, chr9 validation) | P1 |
| Uniform-random negatives | Any negatives we build are dinucleotide shuffles | P1 |
| All-zero DeepLIFT reference | Use dinucleotide shuffles and say which reference we used | P2 |
| Motif AUPRC on Tier 1 | Tier 0 only; there is no ground-truth mask on real peaks | P2 |
| Reporting validity alone | Always next to sparsity, motif creation rate and transferability | P3 |
| Precision@k without its control | Always report the random control beside it | P2 |
| Cherry-picked example figures | Use a randomly selected example, or show the distribution | Everyone |
| JASPAR or the motif seen by the model or the generator | JASPAR is only for evaluation; otherwise motif creation becomes circular | P1, P3 |
| Long sequences | Keep L = 101 | P1 |
| Overclaiming | Say "the model's decision is consistent with the known motif", never "we found a new regulatory element" | Everyone |
| Two meanings of "counterfactual" | State once, early in the report, that we mean a constrained minimal-edit search that flips a classifier, not ISM-style virtual perturbation | P3 |

If we fall behind, cut in this order (PDF Section 9): the extension, then Tier 1, then the number of E3 inputs. Never cut transferability or the motif creation rate. As a team of 3, the extension is required, so cutting it costs points.

## Report and grading

The report has 8 pages in total, so most of the space goes to results; the page budget below is a suggestion we can adjust.

| Report section | Owner | Pages | Main content |
| --- | --- | --- | --- |
| Introduction and motivation | P3 (with P2) | 0.75 | The question, what the literature already does (PDF Section 1.1), which meaning of "counterfactual" we use |
| Data and model | P1 | 1 | Tier 0 simulation and its checks, Tier 1 construction, why dinucleotide-shuffled negatives, E1 results |
| Methods | P2 + P3 | 1 | ISM, DeepLIFT, references; DiCE setup on DNA, editable window, greedy; FIMO |
| Results: E2 | P2 | 1.25 | E2 table, deletion curve, attribution logo figure |
| Results: E3 | P3 | 1.5 | Section 7.2 table, alignment figure, Tier 1 transfer check |
| Results: E4 | P2 | 0.75 | Overlap with controls, necessity and sufficiency |
| Extension: Ledidi | P1 | 0.5 | Comparison with DiCE gradient, predicted vs observed |
| Discussion and limitations | Everyone | 0.75 | Sparsity vs correctness, FIMO hit is not function, Tier 0 vs Tier 1 gap, honest limits |
| Contributions + references | Everyone | 0.5 | Who did what |

**Grading (100 points + up to 5 bonus):** Data & model 20 · E2 25 · E3 25 · E4 15 · Report quality 10 · Reproducibility 5 · Extension up to +5. Groups of 3 are expected to do one extension.

**Final checklist (Dec 12):**

- [ ] Report PDF ≤ 8 pages, 11 pt Arial or Times New Roman, 2 cm margins
- [ ] All 3 names listed as authors
- [ ] Separate **contributions** file describing what each member did
- [ ] Repository runs from a clean environment; README has the exact command for every table and figure; seeds listed; `requirements.txt` pinned
- [ ] Tier 0 simulation generated by a script; `.npz` not committed
- [ ] Uploaded to MyCourses under Assignments → Final Project - RegExplain

## Open decisions for the group

- [ ] Who takes Person 1, Person 2 and Person 3?
- [ ] Where does the code live (one GitHub repository, who creates it) and where do we write the report (Overleaf, Google Docs, other)?
- [ ] Which extension: Ledidi (recommended in the PDF) or another one from Section 8?
- [ ] How many E3 inputs: 30 minimum, or 50 to make the results stronger?
- [ ] What is the course's AI-use policy (check Ed and MyCourses, or ask the instructor), and how do we state any tool use in the contributions file?
- [ ] When do we meet? Suggested: a 15-minute check-in every 2 days plus the milestone dates above
- [ ] Which days is each person unavailable (other final projects, exams)?
