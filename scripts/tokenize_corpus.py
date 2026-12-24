"""Tokenize the mixed corpus into uint16 .bin files (offline, once).

Outputs in --out:
  bpe4k.json      trained BPE (vocab 4096 by default)
  train.bin       training tokens
  val_all.bin     all validation domains concatenated (comparable to old val_ppl)
  val_<domain>.bin  per-domain validation (prose / wiki / code / struct)
  meta.json       sizes, vocab size, token counts

Usage:
  python scripts/tokenize_corpus.py --dir data/mixed --vocab 4096
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loop_lm.bpe import encode_file, load_bpe, split_by_domain, train_bpe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/mixed")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--force-train", action="store_true", help="retrain BPE even if it exists")
    args = ap.parse_args()

    d = Path(args.dir)
    tok_path = d / f"bpe{args.vocab // 1000}k.json"
    if args.force_train or not tok_path.exists():
        print(f"training BPE vocab={args.vocab} ...")
        train_bpe([d / "train.txt"], vocab_size=args.vocab, out=tok_path)
    tok = load_bpe(tok_path)
    print("bpe vocab size:", tok.get_vocab_size())

    n_train = encode_file(tok, d / "train.txt", d / "train.bin")
    print(f"train.bin: {n_train/1e6:.2f}M tokens")

    dom_paths = split_by_domain(d / "val.txt", d / "_val_parts")
    counts = {}
    for dom, txt in dom_paths.items():
        n = encode_file(tok, txt, d / f"val_{dom}.bin")
        counts[dom] = n
        print(f"  val_{dom}.bin: {n} tokens")
        txt.unlink()
    (d / "_val_parts").rmdir()

    n_val = encode_file(tok, d / "val.txt", d / "val_all.bin")
    print(f"val_all.bin: {n_val/1e6:.2f}M tokens")

    meta = {
        "tokenizer": tok_path.name,
        "vocab_size": tok.get_vocab_size(),
        "domains": list(counts.keys()),
        "train_tokens": n_train,
        "val_tokens": counts,
        "val_all_tokens": n_val,
        "train_bytes": (d / "train.txt").stat().st_size,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print("meta:", json.dumps(meta, indent=2)[:400])


if __name__ == "__main__":
    main()
