"""Char-level tokenizer + block dataset for tiny shakespeare.

The tokenizer is built deterministically from the raw corpus and shared by
EVERY experiment config (saved to data/char_vocab.json) so perplexities are
comparable across runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def build_vocab(corpus: str) -> list[str]:
    return sorted(set(corpus))


def load_or_build_vocab(corpus: str, vocab_path: str | Path) -> list[str]:
    vocab_path = Path(vocab_path)
    if vocab_path.exists():
        with open(vocab_path) as f:
            vocab = json.load(f)
        # Sanity: corpus must be encodable with the stored vocab.
        missing = set(corpus) - set(vocab)
        if missing:
            raise ValueError(f"corpus has chars missing from {vocab_path}: {missing!r}")
        return vocab
    vocab = build_vocab(corpus)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=0)
    return vocab


class CharTokenizer:
    def __init__(self, vocab: list[str]):
        self.vocab = vocab
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for i, ch in enumerate(vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, s: str) -> np.ndarray:
        return np.array([self.stoi[c] for c in s], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


class BlockDataset:
    """Sliding-window dataset over a token array; deterministic RNG per step."""

    def __init__(self, tokens: np.ndarray, block_size: int, seed: int = 1234):
        self.tokens = tokens
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self.tokens) - self.block_size - 1
        ix = self.rng.integers(0, n, size=batch_size)
        x = np.stack([self.tokens[i : i + self.block_size] for i in ix])
        y = np.stack([self.tokens[i + 1 : i + 1 + self.block_size] for i in ix])
        return torch.from_numpy(x), torch.from_numpy(y)

    def iter_batches(self, batch_size: int):
        """Sequential NON-overlapping windows covering the whole set (for val).

        Windows are spaced `block_size` apart, so the mean CE is an (almost
        exact) uniform average over val positions, in ~28 batches instead of
        ~1700 heavily-overlapping ones."""
        n = len(self.tokens) - self.block_size - 1
        starts = list(range(0, n, self.block_size))
        for s0 in range(0, len(starts) - batch_size + 1, batch_size):
            batch = starts[s0 : s0 + batch_size]
            x = np.stack([self.tokens[i : i + self.block_size] for i in batch])
            y = np.stack(
                [self.tokens[i + 1 : i + 1 + self.block_size] for i in batch]
            )
            yield torch.from_numpy(x), torch.from_numpy(y)


def load_corpus(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_train_val(corpus: str, val_frac: float = 0.05) -> tuple[str, str]:
    n_val = int(len(corpus) * val_frac)
    return corpus[:-n_val], corpus[-n_val:]
