#!/usr/bin/env python
"""Experiment runner for the parameter-efficiency track.

  python run_ideas.py calibrate                 # reference family L(P) = c + a*P^-alpha
  python run_ideas.py run baseline depth3 ...   # run named ideas (3 seeds each)
  python run_ideas.py run --preset batch1       # a predefined group
  python run_ideas.py list                      # show the idea registry

Every record lands in runs/journal.jsonl (append-only), which is also the database
the HTML page and the metric computation read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pe_run import run_idea, summarise  # noqa: E402

JOURNAL = ROOT / "runs" / "journal.jsonl"
CALIB = ROOT / "runs" / "calibration.json"

# reference point for the ideas: dim 48, 2 layers (~55k core params)
REF = {"d_model": 24, "n_layers": 2, "n_heads": 4, "mlp_ratio": 4.0}

# name -> (cfg overrides, hypothesis, expected effect)
IDEAS: dict[str, tuple[dict, str, str]] = {
    "baseline": ({}, "control at d24 / 14k core params", "R=1 by construction"),
    "depth3_d20": ({"n_layers": 3, "d_model": 20}, "iso-param twin of baseline: 3x d20 vs 2x d24",
                   "R>1 if depth spends parameters better than width"),
    "depth4_d16": ({"n_layers": 4, "d_model": 16}, "even deeper / narrower at iso-params",
                   "checks how far the depth-for-width trade goes"),
    "mlp2": ({"mlp_ratio": 2.0}, "halve the MLP: 6.9k params instead of 13.8k",
             "R>1 if the 4x MLP was over-parameterised at this size"),
    "mlp2_depth3": ({"mlp_ratio": 2.0, "n_layers": 3}, "spend the MLP savings on a third layer",
                    "R>1 means depth > width under a fixed budget"),
    "swiglu": ({"mlp_type": "swiglu"}, "gated MLP at ~equal parameter count",
               "R>1 if gating makes each parameter work harder"),
    "qk_norm": ({"qk_norm": True}, "QK-norm: optimisation help, +0 params",
                "R>1 if attention was the unstable part"),
    "layer_scale": ({"layer_scale": True}, "LayerScale on residual branches, +2*d params",
                    "R>1 if early training is branch-dominated"),
    "fact_emb8": ({"factorized_emb": 8}, "factorised token embedding (8 -> 24)",
                  "R>1 if the vocab embedding was over-parameterised"),
    "loop_mid2": ({"loop": "middle", "n_cycles": 2}, "loop the last block twice: depth without parameters",
                  "R>1 if an extra pass substitutes for a layer"),
    "pool_last": ({"pool": "last"}, "last-position pooling instead of mean",
                  "R>1 at identical params"),
    "ema099": ({"ema": 0.99}, "weight averaging removes optimisation noise, +0 params",
               "R>1 and, more importantly, a smaller seed std"),
    "warmup300": ({"_budget": {"warmup": 300}}, "longer warmup: less early divergence",
                  "lower seed std, small quality gain"),
    "clip05": ({"_budget": {"grad_clip": 0.5}}, "tighter grad clipping",
               "lower seed std if outliers come from a few big steps"),
    "aug3": ({"aug_shift": 3}, "random circular shift of the signal (label-preserving)",
             "R>1: regularisation is exactly what a 3.4k-sample regime lacks"),
    "ema_aug3": ({"ema": 0.99, "aug_shift": 3}, "averaging + augmentation",
                 "the two variance reducers should compound"),
    "ema_mid2": ({"ema": 0.99, "loop": "middle", "n_cycles": 2},
                 "loop gains re-tested under a stable optimiser (EMA removes the noise that hid them)",
                 "R>1.4 if looping was real but masked by seed variance"),
    "ema_mlp2": ({"ema": 0.99, "mlp_ratio": 2.0}, "the 9.4k-param model under EMA",
                 "R>1.5 if the MLP reduction was real but masked by noise"),
    "ema_swiglu": ({"ema": 0.99, "mlp_type": "swiglu"}, "gating re-tested under EMA",
                   "R>1.2 if gating needed a stable optimiser to show up"),
    "ema_depth3": ({"ema": 0.99, "n_layers": 3, "d_model": 20}, "depth-for-width under EMA",
                   "R>1.2 if the depth/width verdict flips once noise is gone"),
    "ema_aug6": ({"ema": 0.99, "aug_shift": 6}, "stronger shift augmentation",
                 "regularisation was the lever - find where it saturates"),
    "ema0995": ({"ema": 0.995}, "longer averaging window (0.995 vs 0.99)",
                "more averaging should help if the noise is step-to-step"),
    "ema_aug3_mid2": ({"ema": 0.99, "aug_shift": 3, "loop": "middle", "n_cycles": 2},
                      "the quality winner x the loop: does cheap depth still help once regularised?",
                      "top ΔL, but rejected on CE_eff unless stopping pays for the extra pass"),
    "lr5e4": ({"_budget": {"lr": 5e-4}}, "half the LR: less seed variance at equal capacity",
              "R>1 if 1e-3 is too hot for 3.4k samples"),
    "ema_lr5e4": ({"ema": 0.99, "_budget": {"lr": 5e-4}}, "both stability knobs together",
                  "the combination settles variance first, then quality"),
}

PRESETS = {
    "batch1": ["depth3_d20", "depth4_d16", "mlp2", "mlp2_depth3", "swiglu"],
    "batch2": ["qk_norm", "layer_scale", "fact_emb8", "loop_mid2", "pool_last"],
    "batch3": ["ema099", "warmup300", "clip05", "aug3", "ema_aug3"],
    "batch4": ["ema_aug6", "ema0995", "ema_aug3_mid2"],


}


def do_calibrate(seeds: list[int]) -> None:
    widths = [8, 12, 16, 24]   # the only monotone segment: d>=32 is flat, d96 overfits
    rows = []
    for d in widths:
        cfg = {"d_model": d, "n_layers": 2, "n_heads": 4, "mlp_ratio": 4.0, "tag": "calibration"}
        rec = run_idea(f"calib_d{d}", cfg, seeds, note="reference family for L(P)",
                       journal=JOURNAL)
        rows.append({"d_model": d, "P_core": rec["P_core"], "loss": rec["test_loss_mean"],
                     "loss_std": rec["test_loss_std"]})
        print(summarise(rec), flush=True)
    CALIB.parent.mkdir(parents=True, exist_ok=True)
    CALIB.write_text(json.dumps({"points": rows, "seeds": seeds}, indent=2))
    print("wrote", CALIB)


def do_run(names: list[str], seeds: list[int]) -> None:
    for name in names:
        if name not in IDEAS:
            print(f"unknown idea {name}; see `list`")
            continue
        over, hyp, expect = IDEAS[name]
        cfg = dict(REF)
        budget = None
        for k, v in over.items():
            if k == "_budget":
                budget = v
            else:
                cfg[k] = v
        cfg["tag"] = "idea"
        note = f"{hyp} | expected: {expect}"
        rec = run_idea(name, cfg, seeds, note=note, budget=budget, journal=JOURNAL)
        print(summarise(rec), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "run", "list", "preset"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--calib-seeds", default="0,1")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    if args.cmd == "list":
        for k, (_, hyp, exp) in IDEAS.items():
            print(f"{k:20s} {hyp}\n{'':20s} -> {exp}")
        return
    if args.cmd == "calibrate":
        do_calibrate([int(s) for s in args.calib_seeds.split(",")])
        return
    if args.cmd == "preset":
        for p in args.names or list(PRESETS):
            print(f"== preset {p}")
            do_run(PRESETS[p], seeds)
        return
    do_run(args.names, seeds)


if __name__ == "__main__":
    main()
