"""MNIST-1D as a token sequence: the fast testbed for parameter efficiency.

4000 train / 1000 test sequences of length 40, 10 classes. Each position is
quantised into `n_bins` bins (edges from the train split only) so the input is a
plain token sequence and any transformer variant can be dropped in. Fixed
splits, fixed batch order - identical for every idea, as the protocol requires.
"""
from __future__ import annotations

import os
import pickle
import re
from pathlib import Path

import numpy as np
import torch

# Two regimes of the same task:
#   ""    -> the shipped 4k train split (the original, noise-limited testbed)
#   "40k" -> 40 000 train / 10 000 test drawn from the same generator (variant A)
REGIME = os.environ.get("PE_REGIME", "")
_NK = re.fullmatch(r"(\d+)k", REGIME)          # "8k", "16k", "40k": budgets carved from the 40k draw
_DATA_NAME = "mnist1d_40k.pkl" if (REGIME == "40k" or _NK) else "mnist1d_data.pkl"
DATA = Path(__file__).resolve().parents[1] / "data" / _DATA_NAME


_CACHE: dict = {}


def load(n_bins: int = 32, val_frac: float = 0.15, seed: int = 0):
    """Cached load: the split and the binarisation are identical for every idea,
    and on the 40k regime redoing them per seed was ~70 s of the ~97 s per idea."""
    key = (str(REGIME), n_bins, val_frac, seed)
    if key in _CACHE:
        return _CACHE[key]
    if REGIME.startswith("synth_"):          # variant B: generated, unlimited data
        from pe_synth import make_dataset
        out = make_dataset(REGIME.split("_", 1)[1], seed=seed)
        _CACHE[key] = out
        return out
    raw = pickle.load(open(DATA, "rb"))
    x = np.asarray(raw["x"], dtype=np.float64)          # [4000, 40]
    y = np.asarray(raw["y"], dtype=np.int64)
    if _NK and REGIME != "40k":
        # data-budget curve: the same draw, truncated to N training sequences
        n_keep = int(_NK.group(1)) * 1000
        x, y = x[:n_keep], y[:n_keep]
    x_test = np.asarray(raw["x_test"], dtype=np.float64)
    y_test = np.asarray(raw["y_test"], dtype=np.int64)

    # quantisation edges from the train split only (no leakage)
    lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
    edges = np.linspace(lo, hi, n_bins - 1)
    q = lambda a: np.clip(np.digitize(a, edges), 0, n_bins - 1).astype(np.int64)  # noqa: E731

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    n_val = int(len(x) * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tok = {"train": torch.from_numpy(q(x[tr_idx])), "val": torch.from_numpy(q(x[val_idx])),
           "test": torch.from_numpy(q(x_test))}
    lab = {"train": torch.from_numpy(y[tr_idx]), "val": torch.from_numpy(y[val_idx]),
           "test": torch.from_numpy(y_test)}
    out = (tok, lab, {"n_bins": n_bins, "n_classes": 10, "seq_len": x.shape[1],
                      "n_train": len(tr_idx), "n_val": n_val, "n_test": len(x_test)})
    _CACHE[key] = out
    return out


def unigram_entropy(labels_train: torch.Tensor, labels_eval: torch.Tensor) -> float:
    """H0 of the no-parameter baseline (class prior from train) in nats."""
    p = torch.bincount(labels_train, minlength=10).double()
    p = p / p.sum()
    return float(-torch.log(p[labels_eval].clamp_min(1e-12)).mean())


class Batches:
    """Deterministic batch order: same seed => same stream for every model."""

    def __init__(self, tokens: torch.Tensor, labels: torch.Tensor, batch: int, seed: int = 1234):
        self.x, self.y, self.bs = tokens, labels, batch
        self._rng = np.random.default_rng(seed)

    def steps(self, n_steps: int):
        n = self.x.shape[0]
        for _ in range(n_steps):
            idx = self._rng.integers(0, n, size=self.bs)
            yield self.x[idx], self.y[idx]

    def full(self, batch: int = 250):
        for i in range(0, self.x.shape[0], batch):
            yield self.x[i: i + batch], self.y[i: i + batch]
