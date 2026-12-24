"""Build the mixed, domain-tagged corpus for Stage A/B.

Sources (chosen because they are reachable from this sandbox; HuggingFace is not):
  prose  - TinyStories (simple children prose, one parquet shard)
  wiki   - wikitext-2 (encyclopedic, Wikipedia-derived)
  code   - CPython Lib/*.py (real Python)
  struct - synthetic tables / lists / arithmetic records

Every document is prefixed with an ASCII domain tag ("<<PROSE>>", "<<WIKI>>",
"<<CODE>>", "<<STRUCT>>"), so the tokenizer puts one token at the start of each
document and per-domain perplexity can be measured on held-out text. Tags are
plain in-vocab text: no exotic glyphs anywhere in the pipeline.

Each domain is split into train/val separately (5%), so all four domains appear
in the validation set - that is what per-domain PPL and the per-token complexity
histogram need.

Usage:
  python scripts/build_corpus.py --out data/mixed --mb-per-domain 12
"""
from __future__ import annotations

import argparse
import io
import random
import re
import tarfile
import zipfile
from pathlib import Path

TAGS = {"prose": "<<PROSE>>", "wiki": "<<WIKI>>", "code": "<<CODE>>", "struct": "<<STRUCT>>"}


# --------------------------------------------------------------------------- #
def _take(text: str, budget_bytes: int) -> str:
    b = text.encode("utf-8", "ignore")[:budget_bytes]
    return b.decode("utf-8", "ignore")


def load_prose(path: Path, budget: int) -> list[str]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(path, columns=["text"])
    docs, used = [], 0
    for txt in tbl.column("text").to_pylist():
        txt = (txt or "").strip()
        if not txt:
            continue
        docs.append(txt)
        used += len(txt)
        if used >= budget:
            break
    return docs


def load_wiki(path: Path, budget: int) -> list[str]:
    """wikitext-2: documents start with ' = Title = ' and are split by blank lines."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    # keep article structure, drop the per-line "<unk>" artefacts of wiktext-2
    raw = raw.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    chunks = re.split(r"\n(?= = [^\n]+ = \n)", raw)
    docs, used = [], 0
    for c in chunks:
        c = c.strip()
        if len(c) < 200:
            continue
        docs.append(c)
        used += len(c)
        if used >= budget:
            break
    return docs


def load_code(path: Path, budget: int, seed: int = 0) -> list[str]:
    """Python modules from CPython's Lib/, one module per document."""
    docs, used = [], 0
    with tarfile.open(path) as tf:
        members = [m for m in tf.getmembers() if "/Lib/" in m.name and m.name.endswith(".py")]
        members.sort(key=lambda m: m.name)
        for m in members:
            if m.size < 4000 or m.size > 120_000:
                continue
            fh = tf.extractfile(m)
            if fh is None:
                continue
            src = fh.read().decode("utf-8", "ignore")
            if "coding:" in src[:200] and "utf-8" not in src[:200].lower():
                continue
            docs.append(f"# {Path(m.name).name}\n" + src)
            used += m.size
            if used >= budget:
                break
    return docs


def synth_struct(n: int, seed: int = 11) -> list[str]:
    """Structured records: tables, key-value lists, arithmetic traces.

    Deliberately mechanical and low-entropy, so the domain is *easy* compared to
    prose/code - the per-token complexity spread is what adaptive stopping needs.
    """
    rnd = random.Random(seed)
    cities = ["Oslo", "Lima", "Kyiv", "Dakar", "Hanoi", "Quito", "Riga", "Tunis"]
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    docs = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            rows = ["| city | month | sales | units |", "| --- | --- | --- | --- |"]
            for _ in range(rnd.randint(4, 9)):
                rows.append(
                    f"| {rnd.choice(cities)} | {rnd.choice(months)} | "
                    f"{rnd.randint(100, 9999)} | {rnd.randint(1, 400)} |"
                )
            head = f"TABLE {i}: quarterly sales by office"
            docs.append(head + "\n" + "\n".join(rows))
        elif kind == 1:
            pairs = []
            for _ in range(rnd.randint(5, 10)):
                a, b = rnd.randint(2, 99), rnd.randint(2, 99)
                op = rnd.choice(["+", "-", "*"])
                val = {"+": a + b, "-": a - b, "*": a * b}[op]
                pairs.append(f"{a} {op} {b} = {val}")
            docs.append(f"ARITHMETIC SET {i}:\n" + "\n".join(pairs))
        else:
            items = [
                f"- field_{k}: {rnd.choice(['true', 'false', 'none', str(rnd.randint(0, 999))])}"
                for k in range(rnd.randint(6, 12))
            ]
            docs.append(f"CONFIG BLOCK {i}\n" + "\n".join(items))
    return docs


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mixed")
    ap.add_argument("--mb-per-domain", type=float, default=12.0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--tinystories", default="/tmp/ts.parquet")
    ap.add_argument("--wikitext-tar", default="/tmp/wt.tar.gz")
    ap.add_argument("--cpython-tar", default="/tmp/cpy.tar.gz")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = int(args.mb_per_domain * 1_000_000)

    # wikitext-2 train text out of its tarball
    wiki_txt = None
    with tarfile.open(args.wikitext_tar) as tf:
        for m in tf.getmembers():
            if m.name.endswith("data/wiki.train.txt"):
                wiki_txt = tf.extractfile(m).read().decode("utf-8", "ignore")
                break
    if wiki_txt is None:
        raise SystemExit("wiki.train.txt not found in tarball")
    tmp_wiki = out / "_wiki.train.txt"
    tmp_wiki.write_text(wiki_txt, encoding="utf-8")

    sources = {
        "prose": lambda: load_prose(Path(args.tinystories), budget),
        "wiki": lambda: load_wiki(tmp_wiki, budget),
        "code": lambda: load_code(Path(args.cpython_tar), budget),
        "struct": lambda: synth_struct(9000, args.seed),
    }

    rnd = random.Random(args.seed)
    stats = {}
    train_parts, val_parts = [], []
    for domain, fn in sources.items():
        docs = fn()
        rnd.shuffle(docs)
        n_val = max(1, int(len(docs) * args.val_frac))
        val_docs, train_docs = docs[:n_val], docs[n_val:]
        tag = TAGS[domain]
        train_parts.append("".join(f"{tag}\n{d}\n\n" for d in train_docs))
        val_parts.append("".join(f"{tag}\n{d}\n\n" for d in val_docs))
        stats[domain] = {
            "docs_train": len(train_docs),
            "docs_val": len(val_docs),
            "mb_train": round(sum(len(d) for d in train_docs) / 1e6, 2),
        }

    (out / "train.txt").write_text("".join(train_parts), encoding="utf-8")
    (out / "val.txt").write_text("".join(val_parts), encoding="utf-8")
    tmp_wiki.unlink()

    total = (out / "train.txt").stat().st_size / 1e6
    print(f"train.txt {total:.1f} MB | val.txt {(out / 'val.txt').stat().st_size / 1e6:.1f} MB")
    for k, v in stats.items():
        print(f"  {k:7s} {v}")


if __name__ == "__main__":
    main()
