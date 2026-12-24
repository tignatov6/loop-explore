#!/usr/bin/env python
"""Run a single experiment from a YAML config and append to logs/results.csv.

Usage:  python scripts/run_experiment.py --config configs/exp/base.yaml [--logs logs]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loop_lm.train import run_training  # noqa: E402
from loop_lm.utils import load_yaml  # noqa: E402

COLUMNS = [
    "name", "status", "family", "seed", "loop", "N", "Nmax", "stopper",
    "params_model", "params_stopper", "steps", "batch", "ctx",
    "flops_step", "layer_passes",
    "train_ppl", "val_ppl", "domain_ppl",
    "train_time_s", "step_ms",
    "inf_ms_per_token", "inf_avg_cycles", "val_avg_cycles", "val_frac_at_nmax",
    "obs_ms_full", "obs_ms_last",
    "peak_rss_mb", "error",
]


def append_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--logs", default="logs")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    name = cfg["experiment"]["name"]
    out = Path(args.logs) / name
    out.mkdir(parents=True, exist_ok=True)

    try:
        summary = run_training(cfg, out)
        err = ""
        rc = 0
    except Exception:
        traceback.print_exc()
        summary = {
            "name": name,
            "status": "failed",
            "error": traceback.format_exc()[-3000:],
        }
        with open(out / "summary.jsonl", "a") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        err = str(sys.exc_info()[1])[:300]
        rc = 1

    def _g(key, fmt=None, source=None):
        src = summary if source is None else source
        if key not in src or src[key] is None:
            return ""
        v = src[key]
        return format(v, fmt) if fmt else v

    row = {
        "name": name,
        "status": summary.get("status", "failed"),
        "family": cfg.get("experiment", {}).get("family", ""),
        "seed": _g("seed"),
        "steps": _g("steps"),
        "batch": _g("batch_size"),
        "ctx": cfg.get("data", {}).get("block_size", ""),
        "flops_step": _g("flops_step", ".3e"),
        "layer_passes": _g("layer_passes", ".1f"),
        "domain_ppl": ";".join(
            f"{k}={v:.2f}" for k, v in sorted((summary.get("domain_ppl") or {}).items())
        ),
        "val_frac_at_nmax": _g("val_frac_at_nmax", ".3f"),
        "obs_ms_full": _g("obs_ms_full", ".2f"),
        "obs_ms_last": _g("obs_ms_last", ".2f"),
        "loop": summary.get("loop_type", cfg.get("loop", {}).get("type", "")),
        "N": summary.get("N") or cfg.get("loop", {}).get("N", ""),
        "Nmax": summary.get("Nmax") or "",
        "stopper": summary.get("stopper", cfg.get("stopper", {}).get("type", "fixed")),
        "params_model": summary.get("params_model", ""),
        "params_stopper": summary.get("params_stopper", ""),
        "train_ppl": f"{summary['train_ppl_final']:.4f}" if "train_ppl_final" in summary else "",
        "val_ppl": f"{summary['val_ppl']:.4f}" if "val_ppl" in summary else "",
        "train_time_s": f"{summary['train_time_s']:.1f}" if "train_time_s" in summary else "",
        "step_ms": f"{summary['step_ms']:.2f}" if "step_ms" in summary else "",
        "inf_ms_per_token": f"{summary['inf_ms_per_token']:.2f}" if "inf_ms_per_token" in summary else "",
        "inf_avg_cycles": f"{summary['inf_avg_cycles']:.3f}" if "inf_avg_cycles" in summary else "",
        "val_avg_cycles": f"{summary['val_avg_cycles']:.3f}" if "val_avg_cycles" in summary else "",
        "peak_rss_mb": f"{summary['peak_rss_mb']:.0f}" if "peak_rss_mb" in summary else "",
        "error": err,
    }
    append_row(Path(args.logs) / "results.csv", row)
    return rc


if __name__ == "__main__":
    sys.exit(main())
