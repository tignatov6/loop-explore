#!/usr/bin/env python
"""Run a list of experiment configs sequentially (CPU-only, one at a time).

Usage:
    python scripts/run_matrix.py configs/exp/*.yaml
    python scripts/run_matrix.py --order configs/order.txt
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", help="config YAML paths")
    ap.add_argument("--order", help="file with one config path per line (# comments ok)")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip configs whose summary.jsonl already exists")
    args = ap.parse_args()

    configs: list[str] = list(args.configs)
    if args.order:
        for line in Path(args.order).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                configs.append(line)
    if not configs:
        print("no configs given", file=sys.stderr)
        return 2

    py = sys.executable
    failures = []
    t_start = time.time()
    for i, c in enumerate(configs, 1):
        name = Path(c).stem
        summary = ROOT / args.logs / name / "summary.jsonl"
        if args.skip_existing and summary.exists():
            print(f"[{i}/{len(configs)}] SKIP {c} (summary exists)", flush=True)
            continue
        print(f"[{i}/{len(configs)}] RUN  {c}", flush=True)
        t0 = time.time()
        r = subprocess.run(
            [py, str(ROOT / "scripts" / "run_experiment.py"),
             "--config", str(Path(c).resolve()), "--logs", args.logs],
            cwd=ROOT,
        )
        dt = time.time() - t0
        if r.returncode != 0:
            failures.append(c)
            print(f"      FAILED ({dt:.0f}s): {c}", flush=True)
        else:
            print(f"      ok ({dt:.0f}s)", flush=True)

    print(f"\nmatrix done in {(time.time() - t_start) / 60:.1f} min; "
          f"failures: {len(failures)}")
    for f in failures:
        print(f"  FAILED: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
