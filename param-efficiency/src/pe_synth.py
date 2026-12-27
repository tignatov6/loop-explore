"""Variant B: synthetic tasks with long-range dependencies and unlimited data.

Why: MNIST-1D is 40 tokens long, so "is global mixing necessary?" was never
actually tested there - a depthwise conv with k=9 already sees a quarter of the
sequence. These tasks make the dependency span the whole sequence, and the data
is generated on the fly, so the regularisation confound of variant A disappears.

Three tasks, all 10-way classification over 128 tokens drawn from a 32-symbol
vocabulary, so every model and every metric in the track applies unchanged:

  ptr   positions 0,1 encode a decimal index i (tens, units); positions 2..101 hold
        random digits; label = digit at position i. Requires content-based retrieval
        at distance up to 100 - a depthwise conv cannot do it, attention can.
  sum   all 128 positions are digits; label = (sum of digits) mod 10. Requires
        aggregating the whole sequence.
  last  label = digit at the final position. Local control: any conv solves it.
"""
from __future__ import annotations

import numpy as np
import torch

TASKS = {"ptr": 128, "ptr2": 64, "sum": 128, "sum64": 64, "last": 64, "match": 64,
         "needle": 32, "count3": 32, "sum4": 32, "count128": 128, "count64": 64}
FILL = 31
VOCAB = 32
N_CLASSES = 10
BASE = 2          # digits live at positions >= BASE in "ptr"


def _digits(rng, n, length):
    return rng.integers(0, N_CLASSES, size=(n, length)).astype(np.int64)


def _gen(kind: str, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    T = TASKS[kind]
    x = np.full((n, T), FILL, dtype=np.int64)
    if kind == "ptr":
        idx = rng.integers(0, 100, size=n)
        x[:, 0] = 10 + idx // 10          # tens digit, marked as tokens 10..19
        x[:, 1] = idx % 10
        body = _digits(rng, n, T - BASE)
        x[:, BASE:] = body
        y = body[np.arange(n), idx]       # the digit the pointer points at
    elif kind == "ptr2":
        idx = rng.integers(0, 32, size=n)            # short index: learnable in budget
        x[:, 0] = 10 + idx // 10
        x[:, 1] = idx % 10
        body = _digits(rng, n, T - BASE)
        x[:, BASE:] = body
        y = body[np.arange(n), idx]
    elif kind == "needle":
        body = _digits(rng, n, T)
        pos = rng.integers(0, T, size=n)
        x[:, :] = body
        x[np.arange(n), pos] = 30                    # marker on the target position
        y = body[np.arange(n), pos]
    elif kind in ("count3", "count64", "count128"):
        body = rng.integers(0, 3, size=(n, T)).astype(np.int64)   # symbols 0,1,2
        x[:, :] = body + 4
        y = (body == 2).sum(1) % N_CLASSES           # count of symbol 2
    elif kind == "sum4":
        body = _digits(rng, n, T)
        x[:, :] = body
        pick = rng.integers(0, T, size=(n, 4))
        y = np.take_along_axis(body, pick, axis=1).sum(1) % N_CLASSES
    elif kind == "match":
        # two halves of digits; label = position of the first token of the first
        # half that repeats in the second half (mod 10) - needs a global comparison
        a = _digits(rng, n, T // 2)
        b = _digits(rng, n, T // 2)
        x[:, : T // 2], x[:, T // 2:] = a, b
        y = (a == b).argmax(1) % N_CLASSES          # first index where halves agree
    elif kind == "sum":
        body = _digits(rng, n, T)
        x[:, :] = body
        y = body.sum(1) % N_CLASSES
    elif kind == "sum64":
        body = _digits(rng, n, T)
        x[:, :] = body
        y = body.sum(1) % N_CLASSES
    elif kind == "last":
        body = _digits(rng, n, T)
        x[:, :] = body
        y = body[:, -1]
    else:
        raise ValueError(kind)
    return x, y.astype(np.int64)


def make_dataset(kind: str, n_train: int = 20000, n_val: int = 3000,
                 n_test: int = 5000, seed: int = 0) -> tuple[dict, dict, dict]:
    rng = np.random.default_rng(seed)
    xs, ys = _gen(kind, n_train + n_val, rng)
    xt, yt = _gen(kind, n_test, rng)
    tok = {"train": torch.from_numpy(xs[:n_train]), "val": torch.from_numpy(xs[n_train:]),
           "test": torch.from_numpy(xt)}
    lab = {"train": torch.from_numpy(ys[:n_train]), "val": torch.from_numpy(ys[n_train:]),
           "test": torch.from_numpy(yt)}
    return tok, lab, {"n_bins": VOCAB, "n_classes": N_CLASSES, "seq_len": TASKS[kind],
                      "n_train": n_train, "n_val": n_val, "n_test": n_test, "task": kind}


def chance_loss() -> float:
    return float(np.log(N_CLASSES))
