"""Train the oracle_gate halting head from a trained any-time trunk checkpoint.

  python scripts/train_oracle_gate.py \
      --ckpt logs_stageA/a_mid_n4/ckpt_006000.pt \
      --config configs/stageA/a_mid_n4.yaml \
      --out data/oracle_mid_n4.pt --delta 0.03
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loop_lm.bpe import load_mixed  # noqa: E402
from loop_lm.oracle import collect_labels, fit_head, save_head  # noqa: E402
from loop_lm.train import build_model  # noqa: E402
from loop_lm.utils import load_yaml  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/oracle.pt")
    ap.add_argument("--delta", type=float, default=0.03, help="CE gain (nats) below which to stop")
    ap.add_argument("--nmax", type=int, default=4)
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    torch.set_num_threads(int(cfg["experiment"].get("torch_threads", 2)))
    d = cfg["data"]
    mixed = load_mixed(d["dir"], int(d["block_size"]), seed=1234)
    vocab_size = int(mixed["meta"]["vocab_size"])

    model = build_model(cfg, vocab_size)
    ck = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ck["model"])
    model.eval()

    data = collect_labels(
        model, mixed["train"], nmax=args.nmax, delta=args.delta,
        batch_size=int(cfg["train"]["batch_size"]), n_batches=args.batches,
    )
    print("depth_hist:", data["depth_hist"])
    print("mean CE gain per depth:", {k: round(v, 4) for k, v in data["mean_gain"].items()})

    head, stats = fit_head(data, epochs=args.epochs)
    print("head:", stats)
    save_head(head, {"delta": args.delta, "nmax": args.nmax, **stats,
                     "depth_hist": data["depth_hist"],
                     "mean_gain": data["mean_gain"]}, args.out)
    print("wrote", args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"delta": args.delta, "nmax": args.nmax, **stats, "depth_hist": data["depth_hist"],
         "mean_gain": data["mean_gain"]}, indent=2))


if __name__ == "__main__":
    main()
