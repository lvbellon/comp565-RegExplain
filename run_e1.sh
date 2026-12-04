#!/usr/bin/env bash
# Reproduce the Tier 0 data, all three models and every E1 table/figure.
# Run from the repository root with the project venv active. CPU only, ~10 min total.
set -euo pipefail
cd "$(dirname "$0")"

# Tier 0 data. Simulation seed 0 = main dataset; seed 1 = the independent dataset
# the second-seed model is trained on (PDF Section 2).
python src/simulate_tier0.py --seed 0 --out data/tier0.npz
python src/simulate_tier0.py --seed 1 --out data/tier0_sim1.npz

# Models (hyperparameters are the train.py defaults; see results/e1/*_metrics.json).
python src/train.py --tier 0 --data data/tier0.npz      --seed 1 --out models/tier0_seed1.pt
python src/train.py --tier 0 --data data/tier0_sim1.npz --seed 2 --out models/tier0_seed2.pt
python src/train.py --tier 1                            --seed 1 --out models/tier1_seed1.pt

# E1 tables and figures.
python src/e1_report.py
