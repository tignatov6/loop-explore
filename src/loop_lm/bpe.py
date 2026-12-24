"""BPE tokenizer + memory-mapped token datasets.

The char-level path stays in data.py (the old experiment must remain
reproducible); this module adds the Stage A/B path: a trained BPE, tokens
written to uint16 .bin files and read with np.memmap, so RSS does not grow with
corpus size on a 3 GB box.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

TAG_TO_DOMAIN = {"<<PROSE>>": "prose", "<<WIKI>>": "wiki", "<<CODE>>": "code", "<<STRUCT>>": "struct"}


# --------------------------------------------------------------------------- #
def train_bpe(files: list[Path], vocab_size: int = 4096, out: Path | None = None) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train([str(f) for f in files], trainer)
    if out is not None:
        tok.save(str(out))
    return tok


def load_bpe(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode_file(tok: Tokenizer, txt: Path, out_bin: Path, batch: int = 2000) -> int:
    """Encode a text file to a uint16 memmap; returns the token count."""
    ids: list[int] = []
    with txt.open(encoding="utf-8", errors="ignore") as fh:
        chunk: list[str] = []
        for line in fh:
            chunk.append(line)
            if len(chunk) >= batch:
                ids.extend(tok.encode("".join(chunk)).ids)
                chunk = []
        if chunk:
            ids.extend(tok.encode("".join(chunk)).ids)
    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(out_bin)
    return int(arr.size)


def split_by_domain(txt: Path, out_dir: Path) -> dict[str, Path]:
    """Split a tagged text file into one file per domain."""
    out_dir.mkdir(parents=True, exist_ok=True)
    handles: dict[str, list[str]] = {d: [] for d in TAG_TO_DOMAIN.values()}
    cur = None
    with txt.open(encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped in TAG_TO_DOMAIN:
                cur = TAG_TO_DOMAIN[stripped]
                handles[cur].append(stripped + "\n")   # keep the tag token itself
                continue
            if cur is not None:
                handles[cur].append(line)
    paths = {}
    for dom, lines in handles.items():
        p = out_dir / f"_{dom}.txt"
        p.write_text("".join(lines), encoding="utf-8")
        paths[dom] = p
    return paths


# --------------------------------------------------------------------------- #
class BinDataset:
    """Random non-overlapping-ish blocks out of a mmap'ed uint16 token file."""

    def __init__(self, bin_path: str | Path, block_size: int, seed: int = 1234,
                 stride: bool = True):
        self.path = Path(bin_path)
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        self.seed = seed
        self.stride = stride
        # Deterministic per-instance stream: every config with order_seed=1234
        # sees exactly the same sequence of batches, so architectural deltas are
        # not contaminated by data-order noise. Vary `seed` to disagree.
        self._rng = np.random.default_rng(seed)
        if self.tokens.size < block_size + 2:
            raise ValueError(f"{self.path}: only {self.tokens.size} tokens")

    def __len__(self) -> int:
        return int(self.tokens.size)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        hi = self.tokens.size - self.block_size - 1
        starts = self._rng.integers(0, hi, size=batch_size)
        x = np.stack([self.tokens[s: s + self.block_size] for s in starts]).astype(np.int64)
        y = np.stack([self.tokens[s + 1: s + 1 + self.block_size] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    def iter_batches(self, batch_size: int):
        """Deterministic non-overlapping windows (stride = block_size) for eval."""
        n = (self.tokens.size - 1) // self.block_size
        for i in range(n // batch_size):
            xs, ys = [], []
            for j in range(batch_size):
                s = (i * batch_size + j) * self.block_size
                xs.append(self.tokens[s: s + self.block_size])
                ys.append(self.tokens[s + 1: s + 1 + self.block_size])
            yield (
                torch.from_numpy(np.stack(xs).astype(np.int64)),
                torch.from_numpy(np.stack(ys).astype(np.int64)),
            )


def load_mixed(data_dir: str | Path, block_size: int, seed: int = 1234) -> dict:
    d = Path(data_dir)
    meta = json.loads((d / "meta.json").read_text())
    train_ds = BinDataset(d / "train.bin", block_size, seed=seed)
    val = {}
    for dom in meta["domains"]:
        p = d / f"val_{dom}.bin"
        if p.exists():
            val[dom] = BinDataset(p, block_size, seed=seed)
    val_all = BinDataset(d / "val_all.bin", block_size, seed=seed) if (d / "val_all.bin").exists() else None
    return {"train": train_ds, "val": val, "val_all": val_all, "meta": meta}
