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
    # ---- architecture round: no loops ----
    "rmsnorm": ({"norm": "rms"}, "RMSNorm: half the norm parameters, no mean subtraction",
                "R>1 if the norm mean is dead weight at this size"),
    "conv_mixer": ({"conv_mixer": 5}, "parallel depthwise conv (k=5) next to attention: local mixing, cheap",
                   "R>1 for 1-D signals where locality matters"),
    "conv_k3": ({"conv_mixer": 3}, "depthwise conv k=3 next to attention",
                "smaller receptive field than k=5"),
    "conv_k7": ({"conv_mixer": 7}, "depthwise conv k=7 next to attention",
                "wider local window"),
    "conv_k9": ({"conv_mixer": 9}, "depthwise conv k=9",
                "does the win keep growing with the receptive field?"),
    "conv_k9_aug3": ({"conv_mixer": 9, "aug_shift": 3}, "conv k=9 + shift augmentation",
                     "best arm x regularisation"),
    "conv_k9_ema": ({"conv_mixer": 9, "ema": 0.99}, "conv k=9 + weight averaging",
                    "best arm x variance reduction"),
    "conv_k11": ({"conv_mixer": 11}, "depthwise conv k=11 (a quarter of the sequence)",
                 "upper end before the conv becomes the model"),
    "conv_k7_ema": ({"conv_mixer": 7, "ema": 0.99}, "conv k=7 + weight averaging",
                    "stabilise the conv arm: its seed spread is its only weakness"),
    "conv_k7_aug3": ({"conv_mixer": 7, "aug_shift": 3}, "conv k=7 + shift augmentation",
                     "regularisation and local mixing should reinforce"),
    "conv_patch2": ({"conv_mixer": 5, "patch": 2}, "conv mixer + patchification",
                    "cheaper attention grid on top of the conv win"),
    "patch2": ({"patch": 2}, "patchify x2: 20 tokens instead of 40, conv stem",
                "R>1 if half the attention grid keeps the signal"),
    "mqa": ({"kv_heads": 1}, "multi-query attention: K/V shared across heads (fewer params)",
             "R>1: attention K/V were over-parameterised"),
    "gqa2": ({"kv_heads": 2}, "grouped-query attention (2 KV heads)",
             "middle ground between MHA and MQA"),
    "shared_blocks2": ({"n_layers": 2, "share_blocks": True}, "one block reused twice (ALBERT-style sharing)",
                       "R>1 by construction: same depth, half the parameters"),
    "shared_blocks3": ({"n_layers": 3, "share_blocks": True}, "one block reused three times",
                       "tests how far sharing scales before underfitting"),
    "zero_init": ({"zero_init": True}, "zero-init residual projections (skip-init)",
                  "R>1 through better early optimisation, +0 params"),
    "relu2": ({"mlp_type": "relu2"}, "squared-ReLU MLP (Primer)",
              "R>1 if GELU is wasting the hidden width"),
    "attn_pool": ({"pool": "attn"}, "learned attention pooling instead of mean",
                  "R>1: not all positions matter equally for the label"),
    "arch_best": ({"norm": "rms", "kv_heads": 1, "conv_mixer": 5}, "combination of the individually promising switches",
                  "additive gains if each is real"),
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
    "arch1": ["rmsnorm", "conv_mixer", "patch2", "mqa"],
    "arch2": ["shared_blocks2", "shared_blocks3", "zero_init", "relu2", "attn_pool"],
    "arch3": ["arch_best"],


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
