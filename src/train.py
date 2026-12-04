#!/usr/bin/env python3
"""Train the RegCNN (E1) on Tier 0 or Tier 1.

    python src/train.py --tier 0 --data data/tier0.npz      --seed 1 --out models/tier0_seed1.pt
    python src/train.py --tier 0 --data data/tier0_sim1.npz --seed 2 --out models/tier0_seed2.pt
    python src/train.py --tier 1                            --seed 1 --out models/tier1_seed1.pt

Adam (lr --lr, weight decay --weight-decay, dropout --dropout), batch 128, up to --epochs epochs, early stopping
on validation AUROC (patience 5), best epoch restored. CPU, deterministic.
Writes the weights, plus results/e1/<name>_metrics.json and <name>_preds.npz
(test labels and probabilities, for the calibration curve).
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

from data import load_splits, onehot
from model import RegCNN, save_model, predict_proba


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def evaluate(model, X, y):
    p = predict_proba(model, X)
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, choices=(0, 1), required=True)
    ap.add_argument("--data", default=None, help="Tier 0 npz (Tier 1 defaults to the supplied file)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--results-dir", default="results/e1")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_splits(args.tier, args.data)
    Xtr, Xva, Xte = onehot(Xtr), onehot(Xva), onehot(Xte)
    print(f"tier {args.tier}: train {len(ytr)}, val {len(yva)}, test {len(yte)}")

    model = RegCNN(dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    g = torch.Generator().manual_seed(args.seed)

    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr_t), generator=g)
        total = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        va_auroc, va_auprc, _ = evaluate(model, Xva, yva)
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_auroc": va_auroc, "val_auprc": va_auprc})
        print(f"epoch {epoch:2d}  loss {total / len(perm):.4f}  val AUROC {va_auroc:.4f}  AUPRC {va_auprc:.4f}")
        if va_auroc > best:
            best, bad = va_auroc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    model.eval()
    te_auroc, te_auprc, p_te = evaluate(model, Xte, yte)
    best_epoch = max(history, key=lambda h: h["val_auroc"])["epoch"]
    print(f"best epoch {best_epoch}: test AUROC {te_auroc:.4f}  AUPRC {te_auprc:.4f}  ({train_time:.1f} s)")

    name = os.path.splitext(os.path.basename(args.out))[0]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    meta = {"tier": args.tier, "data": args.data, "seed": args.seed, "best_epoch": best_epoch,
            "val_auroc": best, "test_auroc": te_auroc, "test_auprc": te_auprc}
    save_model(model, args.out, **meta)
    with open(os.path.join(args.results_dir, f"{name}_metrics.json"), "w") as f:
        json.dump({**meta, "train_seconds": train_time, "threads": args.threads,
                   "hyperparameters": {"lr": args.lr, "weight_decay": args.weight_decay, "dropout": args.dropout, "batch_size": args.batch_size,
                                       "max_epochs": args.epochs, "patience": args.patience},
                   "history": history}, f, indent=2)
    np.savez_compressed(os.path.join(args.results_dir, f"{name}_preds.npz"), y=yte, p=p_te)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
