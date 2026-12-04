"""The CNN shared by every experiment (PDF Section 2), and how to load it.

    from src.model import load_model
    model = load_model("models/tier0_seed1.pt")   # eval mode, CPU
    logits = model(x)                             # x: (N, 4, 101) float, ACGT one-hot
    probs = torch.sigmoid(logits)                 # (N,)

The forward pass returns logits of shape (N,). Apply sigmoid for P(bound).
"""
import torch
import torch.nn as nn

L = 101


class RegCNN(nn.Module):
    """one-hot (4 x 101) -> Conv1d(4->64, k15) -> ReLU -> MaxPool(2)
    -> Conv1d(64->64, k7) -> ReLU -> GlobalMaxPool
    -> Linear(64->32) -> ReLU -> Linear(32->1)   (logit; sigmoid applied outside)
    """

    def __init__(self, n_filters=64, k1=15, k2=7, pool=2, hidden=32, dropout=0.0):
        super().__init__()
        self.config = dict(n_filters=n_filters, k1=k1, k2=k2, pool=pool, hidden=hidden, dropout=dropout)
        self.conv1 = nn.Conv1d(4, n_filters, kernel_size=k1)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool1d(pool)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size=k2)
        self.relu2 = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(n_filters, hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.pool(self.relu1(self.conv1(x)))
        h = self.relu2(self.conv2(h))
        h = self.drop(h.amax(dim=-1))  # global max pool (+ optional dropout, training only)
        return self.fc2(self.relu3(self.fc1(h))).squeeze(-1)


def save_model(model, path, **meta):
    torch.save({"state_dict": model.state_dict(), "config": model.config, "meta": meta}, path)


def load_model(path, device="cpu"):
    """Return the RegCNN stored at path, in eval mode, on device."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = RegCNN(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.meta = ckpt.get("meta", {})
    return model.to(device).eval()


@torch.no_grad()
def predict_proba(model, X, batch_size=2048):
    """X: (N, 4, 101) numpy or tensor one-hot. Returns numpy P(bound), shape (N,)."""
    import numpy as np
    X = torch.as_tensor(X, dtype=torch.float32)
    out = [torch.sigmoid(model(X[i:i + batch_size])) for i in range(0, len(X), batch_size)]
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, dtype=np.float32)
