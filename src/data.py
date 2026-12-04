"""Shared data loading for Tier 0 and Tier 1, so every script sees the same splits."""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tier1_loader import load_tier1, onehot  # noqa: E402

TIER1_PATH = os.path.join(ROOT, "tier1_CTCF_K562.npz")


def load_tier0(path):
    """Return (train, val, test), each (seqs int8 (n, 101), y float32 (n,)), plus the full npz."""
    d = np.load(path)
    out = tuple((d["seqs"][d["split"] == s], d["y"][d["split"] == s]) for s in ("train", "val", "test"))
    return out, d


def load_splits(tier, path=None):
    if tier == 0:
        return load_tier0(path)[0]
    return load_tier1(path or TIER1_PATH)


__all__ = ["load_tier0", "load_tier1", "load_splits", "onehot", "TIER1_PATH"]
