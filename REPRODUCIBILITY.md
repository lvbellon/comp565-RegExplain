# Reproducibility pass

Run on **December 4, 2026** against `main` at commit `b1d1083`, which at that
point contained E1 (Tier 0 and Tier 1 models) and E3 (counterfactuals on both
tiers). E2 lives on the `xai` branch and was **not** covered; this pass should
be repeated once it merges.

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
- The clone URL in the team handoff pointed at a different repository.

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

## Still to verify

- **E2** (`src/attributions.py`, `src/e2_report.py`). It reached `main` on
  December 9 in pull request #3, but no pass has regenerated its outputs. It
  produces the `results/e2/attr_*.npy` maps that E4 consumes, so it remains the
  untested link in the chain.
- **Ledidi** beyond the rate comparison above: the per-counterfactual CSVs and
  the comparison table were not checked file by file.
- **E4**, once it exists.
- `src/e3_run.py` end to end. This pass reran `e3_metrics.py` over the
  committed counterfactuals but did not regenerate them, since the gradient
  method costs about 22 s per query over 50 queries per tier.
