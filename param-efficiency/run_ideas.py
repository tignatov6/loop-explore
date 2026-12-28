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
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pe_run import run_idea, summarise  # noqa: E402

REGIME = os.environ.get("PE_REGIME", "")          # "" = 4k task, "40k" = variant A
SUF = f"_{REGIME}" if REGIME else ""
JOURNAL = ROOT / "runs" / f"journal{SUF}.jsonl"
CALIB = ROOT / "runs" / f"calibration{SUF}.json"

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
    # ---- conv9 family: the strongest architecture is now the baseline ----
    "conv9_base": ({"conv_mixer": 9}, "conv-mixer baseline: d24 / 2 layers / conv k=9",
                   "reference R=1 inside the conv9 family"),
    "conv9_rmsnorm": ({"conv_mixer": 9, "norm": "rms"}, "RMSNorm on top of the conv arm",
                      "R>1 if norms shrink the parameter bill"),
    "conv9_depth3_d20": ({"conv_mixer": 9, "n_layers": 3, "d_model": 20},
                         "depth-for-width now that local mixing is in place",
                         "the earlier depth verdict may flip once the inductive bias is right"),
    "conv9_mlp2": ({"conv_mixer": 9, "mlp_ratio": 2.0}, "smaller MLP on top of conv mixing",
                   "R>1 if the conv now carries the capacity"),
    "conv9_dil2": ({"conv_mixer": 9, "conv_dil": 2}, "dilated conv: receptive field 17 at the same parameter count",
                   "R>1 if the gain is about receptive field, not parameter count"),
    "conv9_stack2": ({"conv_mixer": 9, "conv_layers": 2}, "two stacked depthwise convs",
                     "more local capacity where it pays"),
    "conv9_gate": ({"conv_mixer": 9, "conv_gate": True}, "gated conv branch",
                   "R>1 if the model should choose when to mix locally"),
    "conv9_aug3": ({"conv_mixer": 9, "aug_shift": 3}, "conv arm + shift augmentation",
                   "regularisation on the best inductive bias"),
    "conv9_ema": ({"conv_mixer": 9, "ema": 0.99}, "conv arm + weight averaging",
                  "variance reduction on the best inductive bias"),
    # ---- attention-free mixing: at T=40 a depthwise stack may not need attention ----
    "convonly2": ({"conv_mixer": 9, "conv_only": 2},
                  "both layers attention-free: dwconv k=9 + pointwise (MobileNet-style)",
                  "removes ~24% of the parameters; verdict = how much global mixing is worth"),
    "convonly2_dil2": ({"conv_mixer": 9, "conv_only": 2, "conv_dil": 2},
                       "attention-free with dilation 2 (receptive span ~33 of 40 tokens)",
                       "buys global reach with dilation instead of attention"),
    "convonly2_gate": ({"conv_mixer": 9, "conv_only": 2, "conv_gate": True},
                       "attention-free + gated local branch", "cheap gating where mixing is local"),
    "convonly3_d16": ({"conv_mixer": 9, "conv_only": 3, "n_layers": 3, "d_model": 16},
                      "3 attention-free layers at width 16: depth instead of width",
                      "R>1 if depth is cheap once attention is gone"),
    "hybrid1": ({"conv_mixer": 9, "conv_only": 1},
                "one attention layer + one attention-free layer",
                "middle point: is a single global layer enough?"),
    # ---- multiscale local mixing + cheap global summary (all with the winning regulariser) ----
    "mx_k9k17": ({"conv_mixer": 9, "conv_ks": "9,17", "aug_shift": 3, "ema": 0.99},
                 "parallel depthwise k=9 and k=17 (receptive field 17, two scales)",
                 "R>1 if two scales beat one kernel at 6% more parameters"),
    "mx_k3k9k17": ({"conv_mixer": 9, "conv_ks": "3,9,17", "aug_shift": 3, "ema": 0.99},
                   "three scales 3/9/17", "is a multiscale bank the right local prior?"),
    "mx_pool": ({"conv_mixer": 9, "pool_mix": 1, "aug_shift": 3, "ema": 0.99},
                "conv k=9 + broadcast token mean (global context for d params)",
                "global summary almost free: R>1 if it replaces attention reach"),
    "mx_pool_rank": ({"conv_mixer": 9, "pool_mix": 2, "aug_shift": 3, "ema": 0.99},
                     "global summary through a learned d->d map",
                     "learned global mixing at 1/8 of an attention layer"),
    "mx_all": ({"conv_mixer": 9, "conv_ks": "9,17", "pool_mix": 2, "conv_gate": True,
                "aug_shift": 3, "ema": 0.99},
               "multiscale + gated + learned global summary, regularised",
               "stack of the individual wins; R>1 decides whether they add up"),
    "mx_k9k17_aug5": ({"conv_mixer": 9, "conv_ks": "9,17", "aug_shift": 5, "ema": 0.99},
                      "multiscale with stronger shift augmentation", "how far regularisation goes"),
    # ---- isolation controls around mx_pool ----
    "conv9_aug3_ema": ({"conv_mixer": 9, "aug_shift": 3, "ema": 0.99},
                       "control: regularised conv9 without any pooling",
                       "isolates the pooling gain from the regularisation gain"),
    "mx_pool_noema": ({"conv_mixer": 9, "pool_mix": 1, "aug_shift": 3},
                      "k9 + pooled global summary, no EMA", "pool gain without EMA"),
    "mx_pool_noaug": ({"conv_mixer": 9, "pool_mix": 1, "ema": 0.99},
                      "k9 + pooled global summary, no augmentation", "pool gain without shift aug"),
    "mx_pool_max": ({"conv_mixer": 9, "pool_mix": 1, "aug_shift": 3, "ema": 0.99,
                     "n_heads": 8},
                    "pooled summary with 8 heads (smaller per-head dim)",
                    "does pooling change the head-count optimum?"),
    # ---- parameter reuse on the winning recipe: one block, several passes ----
    "sh_conv9": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "aug_shift": 3, "ema": 0.99},
                 "one conv9 block reused twice (params counted once, compute twice)",
                 "R>1 if depth is cheaper than width"),
    "sh_conv9_pool": ({"conv_mixer": 9, "share_blocks": True, "pool_mix": 1, "n_layers": 2,
                       "aug_shift": 3, "ema": 0.99},
                      "shared conv9 block + pooled summary", "reuse plus free global context"),
    "sh3_conv9": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 3, "aug_shift": 3, "ema": 0.99},
                  "one conv9 block reused three times", "how far does reuse go?"),
    "sh2_d16": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                 "aug_shift": 3, "ema": 0.99},
                "shared block at width 16 (halved parameter bill)", "smallest viable reuse point"),
    "sh2_d16_pool": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                      "pool_mix": 1, "aug_shift": 3, "ema": 0.99},
                     "shared width-16 block + pooled global summary", "reuse + free global context"),
    "sh3_d16": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 3, "d_model": 16,
                 "aug_shift": 3, "ema": 0.99},
                "one width-16 block reused three times", "free depth: does pass 3 still help?"),
    "sh4_d16": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 4, "d_model": 16,
                 "aug_shift": 3, "ema": 0.99},
                "one width-16 block reused four times", "where does reuse saturate?"),
    "sh2_d20": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 20,
                 "aug_shift": 3, "ema": 0.99},
                "shared block at width 20", "balances reuse against width"),
    "sh2_d16_aug5": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                      "aug_shift": 5, "ema": 0.99},
                     "shared width-16 block with stronger shift aug", "fewer params need more regularisation"),
    "sh2_d16_nokv": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                      "kv_heads": 1, "aug_shift": 3, "ema": 0.99},
                     "shared block with single K/V head (MQA)", "cheapest possible parameter diet"),
    # ---- fine grid around the reuse point (R_iso ~2.44 at 3312 params) ----
    "shp_aug4": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                  "pool_mix": 1, "aug_shift": 4, "ema": 0.99},
                 "reuse point with shift aug 4", "tune the regulariser, not the parameter count"),
    "shp_ema995": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                    "pool_mix": 1, "aug_shift": 3, "ema": 0.995},
                   "reuse point with slower EMA", "averaging window vs bias"),
    "shp_h2": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 2},
               "reuse point with 2 heads (wider per-head)", "head shape at a tiny width"),
    "shp_zeroinit": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                      "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "zero_init": True},
                     "reuse point with zero-init branches", "stability of a hard-shared block"),
    "shp_d18": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 18,
                 "n_heads": 2, "pool_mix": 1, "aug_shift": 3, "ema": 0.99},
                "reuse point at width 18", "is 16-18 the sweet spot?"),
    "shp_aug3_nopool": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                         "aug_shift": 3, "ema": 0.99},
                        "reuse point without pooling (pairwise control for the pool)",
                        "isolates the 48-parameter global summary"),
    # ---- shrink the reused block: R_iso rewards loss per parameter, and the
    # ladder is steepest exactly here, so smaller+reused may beat bigger+reused ----
    "shp_d12": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 12,
                 "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 2},
                "shared block at width 12 (+pool)", "1.9k params: how far can the diet go?"),
    "shp_mlp2": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                  "mlp_ratio": 2.0, "pool_mix": 1, "aug_shift": 3, "ema": 0.99},
                 "shared width-16 block with half-size MLP", "MLP is the biggest block cost"),
    "shp_mlp2_d12": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 12,
                      "mlp_ratio": 2.0, "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 2},
                     "width 12 with half-size MLP", "smallest sane configuration"),
    "shp_mlp3": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                  "mlp_ratio": 3.0, "pool_mix": 1, "aug_shift": 3, "ema": 0.99},
                 "shared width-16 block, MLP ratio 3", "middle of the MLP axis"),
    "shp_d12_k17": ({"conv_mixer": 9, "conv_ks": "17", "share_blocks": True, "n_layers": 2,
                     "d_model": 12, "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 2},
                    "width 12 with a single wide k=17 kernel", "receptive field per parameter"),
    "shp_h1": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 1},
               "reuse point with a single attention head", "does head splitting matter at width 16?"),
    "shp_h2_zi": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                   "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 2, "zero_init": True},
                  "best reuse point + zero-init branches", "stability where the same block runs twice"),
    "shp_h2_rms": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                    "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 2, "norm": "rms"},
                   "best reuse point + RMSNorm", "norm cost at a 3k parameter budget"),
    "shp_h2_relu2": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                      "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 2,
                      "mlp_type": "relu2"},
                     "best reuse point + relu2 MLP", "activation shape at the optimum"),
    "shp_h1_zi": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                   "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "n_heads": 1, "zero_init": True},
                  "single-head reuse point + zero-init", "confirmation run for the winner"),
    "shp_h1_aug4": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                     "pool_mix": 1, "aug_shift": 4, "ema": 0.99, "n_heads": 1},
                    "single-head reuse point with aug 4", "regulariser check on the winner"),
    # ---- plain non-transformer baselines on the identical tokens/budget ----
    "gru_d16": ({"arch": "gru", "d_model": 16}, "1-layer GRU, hidden 16",
                "recurrence is the natural prior for a 40-step signal"),
    "gru_d24": ({"arch": "gru", "d_model": 24}, "1-layer GRU, hidden 24",
                "does a recurrent stack beat attention+conv at equal parameters?"),
    "gru_d32": ({"arch": "gru", "d_model": 32}, "1-layer GRU, hidden 32", "capacity on the recurrent side"),
    "gru_d16_aug3": ({"arch": "gru", "d_model": 16, "aug_shift": 3},
                     "GRU hidden 16 + shift aug 3", "does the transformer's best regulariser transfer?"),
    "gru_d16_ema": ({"arch": "gru", "d_model": 16, "ema": 0.99}, "GRU hidden 16 + EMA", "variance reduction on the RNN"),
    "lstm_d16": ({"arch": "lstm", "d_model": 16}, "1-layer LSTM, hidden 16", "gated recurrence vs GRU"),
    "lstm_d24": ({"arch": "lstm", "d_model": 24}, "1-layer LSTM, hidden 24", "LSTM at the champion's parameter scale"),
    "cnn_d24": ({"arch": "cnn", "d_model": 24}, "two Conv1d(k=5) layers + mean/max pool",
                "a plain CNN, no attention anywhere"),
    "cnn_d24_aug3": ({"arch": "cnn", "d_model": 24, "aug_shift": 3}, "plain CNN + shift aug 3",
                     "regulariser transfer to the CNN"),
    "cnn_d32": ({"arch": "cnn", "d_model": 32}, "plain CNN, width 32", "CNN capacity axis"),
    "mlp_d8": ({"arch": "mlp", "d_model": 8}, "flatten-the-sequence MLP (320->32->32)",
               "the no-structure control: is position-only mixing enough?"),
    "deepset_d24": ({"arch": "deepset", "d_model": 24}, "per-token MLP + mean pool",
                    "parameter sharing over positions without attention or conv"),
    "cnn_d16_aug3_ema": ({"arch": "cnn", "d_model": 16, "aug_shift": 3, "ema": 0.99},
                         "plain CNN width 16 + aug3 + EMA", "CNN on the champion's recipe"),
    "cnn_d24_aug3_ema": ({"arch": "cnn", "d_model": 24, "aug_shift": 3, "ema": 0.99},
                         "plain CNN width 24 + aug3 + EMA", "CNN at champion parameters"),
    "cnn_d32_aug3_ema": ({"arch": "cnn", "d_model": 32, "aug_shift": 3, "ema": 0.99},
                         "plain CNN width 32 + aug3 + EMA", "CNN capacity with the good recipe"),
    "cnn_d48_aug3_ema": ({"arch": "cnn", "d_model": 48, "aug_shift": 3, "ema": 0.99},
                         "plain CNN width 48 + aug3 + EMA", "where does the CNN saturate?"),
    "lstm_d24_aug3_ema": ({"arch": "lstm", "d_model": 24, "aug_shift": 3, "ema": 0.99},
                          "LSTM width 24 + aug3 + EMA", "fair shot for recurrence"),
    "gru_d32_aug3_ema": ({"arch": "gru", "d_model": 32, "aug_shift": 3, "ema": 0.99},
                         "GRU width 32 + aug3 + EMA", "fair shot for gated recurrence"),
    # ---- shape of the winning CNN ----
    "cnn_k3_d32": ({"arch": "cnn", "d_model": 32, "cnn_k": 3, "aug_shift": 3, "ema": 0.99},
                   "CNN kernel 3 at width 32", "is a narrow kernel enough once there is depth?"),
    "cnn_k7_d32": ({"arch": "cnn", "d_model": 32, "cnn_k": 7, "aug_shift": 3, "ema": 0.99},
                   "CNN kernel 7 at width 32", "wider receptive field per layer"),
    "cnn_k9_d32": ({"arch": "cnn", "d_model": 32, "cnn_k": 9, "aug_shift": 3, "ema": 0.99},
                   "CNN kernel 9 at width 32", "the transformer's favourite kernel, now standalone"),
    "cnn_l3_d32": ({"arch": "cnn", "d_model": 32, "cnn_layers": 3, "aug_shift": 3, "ema": 0.99},
                   "three conv layers at width 32", "depth helps a CNN?"),
    "cnn_l4_d32": ({"arch": "cnn", "d_model": 32, "cnn_layers": 4, "aug_shift": 3, "ema": 0.99},
                   "four conv layers at width 32", "where does CNN depth saturate?"),
    "cnn_share3_d32": ({"arch": "cnn", "d_model": 32, "cnn_layers": 3, "share_cnn": True,
                        "aug_shift": 3, "ema": 0.99},
                       "one conv layer run three times (params shared)", "reuse on the CNN side"),
    # ---- gated convolutions: ConvSwiGLU and relatives (width 32 = the CNN ladder rung) ----
    "conv_swiglu_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "swiglu", "aug_shift": 3, "ema": 0.99},
                        "ConvSwiGLU: conv_a * SiLU(conv_b), channels split, +10% params",
                        "R>1 if the gate, not the filter, is what carries the signal"),
    "conv_geglu_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "geglu", "aug_shift": 3, "ema": 0.99},
                       "ConvGeGLU (GELU gate)", "activation shape inside the gate"),
    "conv_glu_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "glu", "aug_shift": 3, "ema": 0.99},
                     "ConvGLU (sigmoid gate)", "sigmoid vs SiLU gating"),
    "conv_swiglu_res_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "swiglu", "cnn_res": True,
                             "cnn_norm": "ln", "aug_shift": 3, "ema": 0.99},
                            "ConvSwiGLU + pre-norm residual", "gating usually needs a residual path"),
    "conv_swiglu_grn_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "swiglu", "cnn_grn": True,
                             "aug_shift": 3, "ema": 0.99},
                            "ConvSwiGLU + Global Response Norm (ConvNeXt V2)", "channel-wise global stats"),
    "conv_se_d32": ({"arch": "cnn", "d_model": 32, "cnn_se": 4, "aug_shift": 3, "ema": 0.99},
                    "squeeze-excite on the plain conv", "cheap channel attention"),
    "conv_dwsep_d32": ({"arch": "cnn", "d_model": 32, "cnn_dwsep": True, "aug_shift": 3, "ema": 0.99},
                       "depthwise + pointwise (4x fewer parameters)", "how far does a parameter diet go?"),
    "conv_swiglu_ffn_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "swiglu", "ffn": "swiglu",
                             "ffn_ratio": 2.0, "aug_shift": 3, "ema": 0.99},
                            "ConvSwiGLU + SwiGLU token FFN (ConvNeXt-style)", "does the CNN want an MLP too?"),
    "conv_swiglu_d24": ({"arch": "cnn", "d_model": 24, "cnn_gate": "swiglu", "aug_shift": 3, "ema": 0.99},
                        "ConvSwiGLU at width 24", "does the gate help at every width?"),
    "conv_swiglu_d48": ({"arch": "cnn", "d_model": 48, "cnn_gate": "swiglu", "aug_shift": 3, "ema": 0.99},
                        "ConvSwiGLU at width 48", "and at the quality frontier?"),
    "shp_swiglu": ({"conv_mixer": 9, "share_blocks": True, "n_layers": 2, "d_model": 16,
                    "pool_mix": 1, "aug_shift": 3, "ema": 0.99, "mlp_type": "swiglu"},
                   "reuse champion with a SwiGLU MLP", "SwiGLU on the transformer side, params matched"),
    "conv_geglu_d48": ({"arch": "cnn", "d_model": 48, "cnn_gate": "geglu", "aug_shift": 3, "ema": 0.99},
                       "ConvGeGLU at width 48", "is GELU gating better than SiLU at the frontier?"),
    "conv_swiglu_d48_res": ({"arch": "cnn", "d_model": 48, "cnn_gate": "swiglu", "cnn_res": True,
                             "cnn_norm": "ln", "aug_shift": 3, "ema": 0.99},
                            "ConvSwiGLU + residual at width 48", "gating may need residuals more at width"),
    "conv_sglu_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "sglu", "aug_shift": 3, "ema": 0.99},
                      "cheap gate: conv(d->d) * sigmoid(1x1 conv), +20% params",
                      "the gate without halving the channel budget"),
    "conv_sglu_pt_d32": ({"arch": "cnn", "d_model": 32, "cnn_gate": "sglu", "aug_shift": 3, "ema": 0.99},
                         "cheap pointwise gate: conv(d->d) * sigmoid(conv1x1)", "gate cost ~20% params"),
    # ---- variant B: synthetic long-range tasks (T=128), identical configs ----
    "s_attn_d32": ({"d_model": 32}, "plain transformer d32: attention is the only global mixer",
                   "baseline for a dependency that spans 128 tokens"),
    "s_conv_d32": ({"conv_mixer": 9, "d_model": 32}, "transformer + depthwise conv k=9",
                   "does the MNIST-1D winner transfer to long range?"),
    "s_convonly_d32": ({"conv_mixer": 9, "conv_only": 2, "d_model": 32},
                       "attention-free: dwconv + pointwise stack",
                       "receptive field ~17 of 128: the sharp test of global mixing"),
    "s_cnn_d32": ({"arch": "cnn", "d_model": 32}, "plain CNN, 2 conv layers k=5", "conv-only CNN"),
    "s_cnn_k9l3": ({"arch": "cnn", "d_model": 32, "cnn_k": 9, "cnn_layers": 3},
                   "CNN k=9, 3 layers (receptive field 25 of 128)", "how far does local stacking reach?"),
    "s_cnn_d64": ({"arch": "cnn", "d_model": 64}, "wider CNN", "capacity on the long-range task"),
    "s_gru_d32": ({"arch": "gru", "d_model": 32}, "GRU hidden 32", "recurrence: unbounded reach, cheap"),
    "s_lstm_d32": ({"arch": "lstm", "d_model": 32}, "LSTM hidden 32", "gated recurrence"),
    "s_mlp_d8": ({"arch": "mlp", "d_model": 8}, "flatten-the-sequence MLP", "no structure, position-only"),
    "s_deepset_d32": ({"arch": "deepset", "d_model": 32}, "per-token MLP + mean pool",
                      "global sum by construction - the natural fit for aggregating tasks"),
    "s_pool_d32": ({"d_model": 32, "pool_mix": 1}, "transformer + broadcast mean",
                   "cheap global summary on top of attention"),
    "s_attn_d48": ({"d_model": 48}, "wider plain transformer", "capacity axis for attention"),
    # ---- variant B, 4x budget: does the T=128 comparison resolve? ----
    "s6_attn_d32": ({"d_model": 32, "_budget": {"steps": 6000}}, "attention, 6000 steps",
                    "is T=128 a budget limit or an architecture limit?"),
    "s6_cnn_d32": ({"arch": "cnn", "d_model": 32, "_budget": {"steps": 6000}}, "CNN, 6000 steps",
                   "does more training rescue the local family?"),
    "s6_convonly_d32": ({"conv_mixer": 9, "conv_only": 2, "d_model": 32, "_budget": {"steps": 6000}},
                        "attention-free, 6000 steps", "same question for the conv-only stack"),
    "s6_lstm_d32": ({"arch": "lstm", "d_model": 32, "_budget": {"steps": 6000}}, "LSTM, 6000 steps",
                    "recurrence with 4x the optimisation"),
    "s6_conv_d32": ({"conv_mixer": 9, "d_model": 32, "_budget": {"steps": 6000}}, "attention+conv, 6000 steps",
                    "4x budget, both mixers"),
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
    "synth": ["s_attn_d32", "s_conv_d32", "s_convonly_d32", "s_cnn_d32", "s_cnn_k9l3", "s_cnn_d64",
              "s_gru_d32", "s_lstm_d32", "s_mlp_d8", "s_deepset_d32", "s_pool_d32", "s_attn_d48"],
    # every idea in the registry, chunked so one call stays inside the wall-clock cap
    "all1": ['depth3_d20', 'depth4_d16', 'mlp2', 'mlp2_depth3', 'swiglu', 'qk_norm', 'layer_scale', 'fact_emb8', 'loop_mid2', 'pool_last', 'ema099', 'warmup300', 'clip05', 'aug3', 'ema_aug3', 'ema_mid2', 'ema_mlp2', 'ema_swiglu', 'ema_depth3', 'ema_aug6', 'ema0995', 'rmsnorm', 'conv_mixer', 'conv_k3', 'conv_k7'],
    "all2": ['conv_k9', 'conv_k9_aug3', 'conv_k9_ema', 'conv_k11', 'conv_k7_ema', 'conv_k7_aug3', 'conv_patch2', 'patch2', 'mqa', 'gqa2', 'shared_blocks2', 'shared_blocks3', 'zero_init', 'relu2', 'attn_pool', 'conv9_base', 'conv9_rmsnorm', 'conv9_depth3_d20', 'conv9_mlp2', 'conv9_dil2', 'conv9_stack2', 'conv9_gate', 'conv9_aug3', 'conv9_ema', 'convonly2'],
    "all3": ['convonly2_dil2', 'convonly2_gate', 'convonly3_d16', 'hybrid1', 'mx_k9k17', 'mx_k3k9k17', 'mx_pool', 'mx_pool_rank', 'mx_all', 'mx_k9k17_aug5', 'conv9_aug3_ema', 'mx_pool_noema', 'mx_pool_noaug', 'mx_pool_max', 'sh_conv9', 'sh_conv9_pool', 'sh3_conv9', 'sh2_d16', 'sh2_d16_pool', 'sh3_d16', 'sh4_d16', 'sh2_d20', 'sh2_d16_aug5', 'sh2_d16_nokv', 'shp_aug4'],
    "all4": ['shp_ema995', 'shp_h2', 'shp_zeroinit', 'shp_d18', 'shp_aug3_nopool', 'shp_d12', 'shp_mlp2', 'shp_mlp2_d12', 'shp_mlp3', 'shp_d12_k17', 'shp_h1', 'shp_h2_zi', 'shp_h2_rms', 'shp_h2_relu2', 'shp_h1_zi', 'shp_h1_aug4', 'gru_d16', 'gru_d24', 'gru_d32', 'gru_d16_aug3', 'gru_d16_ema', 'lstm_d16', 'lstm_d24', 'cnn_d24', 'cnn_d24_aug3'],
    "all5": ['cnn_d32', 'mlp_d8', 'deepset_d24', 'cnn_d16_aug3_ema', 'cnn_d24_aug3_ema', 'cnn_d32_aug3_ema', 'cnn_d48_aug3_ema', 'lstm_d24_aug3_ema', 'gru_d32_aug3_ema', 'cnn_k3_d32', 'cnn_k7_d32', 'cnn_k9_d32', 'cnn_l3_d32', 'cnn_l4_d32', 'cnn_share3_d32', 'conv_swiglu_d32', 'conv_geglu_d32', 'conv_glu_d32', 'conv_swiglu_res_d32', 'conv_swiglu_grn_d32', 'conv_se_d32', 'conv_dwsep_d32', 'conv_swiglu_ffn_d32', 'conv_swiglu_d24', 'conv_swiglu_d48'],
    "all6": ['shp_swiglu', 'conv_geglu_d48', 'conv_swiglu_d48_res', 'conv_sglu_d32', 'conv_sglu_pt_d32', 'arch_best', 'ema_aug3_mid2', 'lr5e4', 'ema_lr5e4'],

    "batch1": ["depth3_d20", "depth4_d16", "mlp2", "mlp2_depth3", "swiglu"],
    "batch2": ["qk_norm", "layer_scale", "fact_emb8", "loop_mid2", "pool_last"],
    "batch3": ["ema099", "warmup300", "clip05", "aug3", "ema_aug3"],
    "batch4": ["ema_aug6", "ema0995", "ema_aug3_mid2"],
    "arch1": ["rmsnorm", "conv_mixer", "patch2", "mqa"],
    "arch2": ["shared_blocks2", "shared_blocks3", "zero_init", "relu2", "attn_pool"],
    "arch3": ["arch_best"],
    "conv9a": ["conv9_base", "conv9_depth3_d20", "conv9_mlp2", "conv9_rmsnorm"],
    "baselines": ["gru_d16", "gru_d24", "gru_d32", "lstm_d16", "lstm_d24",
                  "cnn_d24", "cnn_d32", "mlp_d8", "deepset_d24"],
    "gated3": ["conv_sglu_pt_d32"],
    "gated2": ["conv_geglu_d48", "conv_swiglu_d48_res", "conv_sglu_d32", "shp_swiglu"],
    "gated": ["conv_swiglu_d32", "conv_geglu_d32", "conv_glu_d32", "conv_swiglu_res_d32",
              "conv_swiglu_grn_d32", "conv_se_d32", "conv_dwsep_d32", "conv_swiglu_ffn_d32",
              "conv_swiglu_d24", "conv_swiglu_d48"],
    "cnnshape": ["cnn_k3_d32", "cnn_k7_d32", "cnn_k9_d32", "cnn_l3_d32", "cnn_l4_d32", "cnn_share3_d32"],
    "cnnfair": ["cnn_d16_aug3_ema", "cnn_d24_aug3_ema", "cnn_d32_aug3_ema", "cnn_d48_aug3_ema",
                "lstm_d24_aug3_ema", "gru_d32_aug3_ema"],
    "baselines2": ["gru_d16_aug3", "gru_d16_ema", "cnn_d24_aug3"],
    "shp3": ["shp_h1_zi", "shp_h1_aug4"],
    "shp2": ["shp_h1", "shp_h2_zi", "shp_h2_rms", "shp_h2_relu2"],
    "shrink": ["shp_d12", "shp_mlp2", "shp_mlp2_d12", "shp_mlp3", "shp_d12_k17"],
    "shgrid": ["shp_aug4", "shp_ema995", "shp_h2", "shp_zeroinit", "shp_d18", "shp_aug3_nopool"],
    "reuse2": ["sh2_d16_pool", "sh3_d16", "sh4_d16", "sh2_d20", "sh2_d16_aug5", "sh2_d16_nokv"],
    "reuse": ["sh_conv9", "sh_conv9_pool", "sh3_conv9", "sh2_d16"],
    "poolctl": ["conv9_aug3_ema", "mx_pool_noema", "mx_pool_noaug", "mx_pool_max"],
    "multiscale": ["mx_k9k17", "mx_k3k9k17", "mx_pool", "mx_pool_rank", "mx_all", "mx_k9k17_aug5"],
    "convonly": ["convonly2", "convonly2_dil2", "convonly2_gate", "hybrid1", "convonly3_d16"],
    "conv9b": ["conv9_dil2", "conv9_stack2", "conv9_gate", "conv9_aug3", "conv9_ema"],


}


def do_calibrate(seeds: list[int], family: str = "plain", widths: list[int] | None = None) -> None:
    widths_was_subset = widths is not None
    if widths is None:
        widths = [8, 12, 16, 24, 32]
        if family == "cnn":
            widths = [8, 12, 16, 24, 32, 48, 64]
        elif family != "plain":
            widths += [40, 56]      # long ladder: needed for a strict lower bound on R
    # ladder keeps the *plain* recipe so the reference rung matches conv9_base;
    # aug/ema are ideas in their own right, not part of the ladder
    if family == "conv9":
        extra = {"conv_mixer": 9}
    elif family == "convbest":      # ladder on the transformer recipe
        extra = {"conv_mixer": 9, "aug_shift": 3, "ema": 0.99}
    elif family == "cnn":           # ladder on the plain-CNN recipe
        extra = {"arch": "cnn", "aug_shift": 3, "ema": 0.99}
    else:
        extra = {}
    rows = []
    for d in widths:
        cfg = {"d_model": d, "n_layers": 2, "n_heads": 4, "mlp_ratio": 4.0,
               "tag": "calibration", "family": family, **extra}
        name = f"calib_d{d}" if family == "plain" else f"calib_{family}_d{d}"
        rec = run_idea(name, cfg, seeds, note=f"reference family for L(P), family={family}",
                       journal=JOURNAL)
        rec["n_seeds"] = len(seeds)
        rows.append({"d_model": d, "P_core": rec["P_core"], "loss": rec["test_loss_mean"],
                     "loss_std": rec["test_loss_std"], "n_seeds": len(seeds)})
        print(summarise(rec), flush=True)
    CALIB.parent.mkdir(parents=True, exist_ok=True)
    if family == "plain":
        out = CALIB
    else:
        out = CALIB.with_name(f"calibration_{family}{SUF}.json")
    if widths_was_subset and out.exists():
        old = json.loads(out.read_text())
        by_d = {int(p["d_model"]): p for p in old.get("points", [])}
        for p in rows:
            by_d[int(p["d_model"])] = p
        rows = [by_d[d] for d in sorted(by_d)]
        old_seeds = set(old.get("seeds", []))
        seeds_all = sorted(old_seeds | set(seeds)) if old_seeds != set(seeds) else seeds
    else:
        seeds_all = seeds
    out.write_text(json.dumps({"points": rows, "seeds": seeds_all, "family": family}, indent=2))
    print("wrote", out)


def _done_in_journal() -> set[str]:
    if not JOURNAL.exists():
        return set()
    done = set()
    for line in JOURNAL.read_text().splitlines():
        if line.strip():
            done.add(json.loads(line)["idea"])
    return done


def do_run(names: list[str], seeds: list[int], force: bool = False) -> None:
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
        cfg["family"] = "conv9" if cfg.get("conv_mixer") else "plain"
        note = f"{hyp} | expected: {expect}"
        try:
            rec = run_idea(name, cfg, seeds, note=note, budget=budget, journal=JOURNAL)
        except Exception as e:                      # a broken config must not kill the sweep
            print(f"{name:28s} FAILED: {type(e).__name__}: {e}", flush=True)
            with open(JOURNAL, "a") as f:
                f.write(json.dumps({"idea": name, "cfg": cfg, "note": note,
                                    "error": f"{type(e).__name__}: {e}",
                                    "runs": [], "seeds": seeds}) + "\n")
            continue
        print(summarise(rec), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "run", "list", "preset"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--calib-seeds", default="0,1")
    ap.add_argument("--widths", default="")
    ap.add_argument("--force", action="store_true", help="re-run ideas already in the journal")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    if args.cmd == "list":
        for k, (_, hyp, exp) in IDEAS.items():
            print(f"{k:20s} {hyp}\n{'':20s} -> {exp}")
        return
    if args.cmd == "calibrate":
        fam = args.names[0] if (args.names and args.names[0] in ("conv9", "convbest", "cnn")) else "plain"
        wid = [int(w) for w in args.widths.split(",")] if args.widths else None
        do_calibrate([int(s) for s in args.calib_seeds.split(",")], family=fam, widths=wid)
        return
    if args.cmd == "preset":
        for p in args.names or list(PRESETS):
            print(f"== preset {p}")
            do_run(PRESETS[p], seeds, force=args.force)
        return
    do_run(args.names, seeds, force=args.force)


if __name__ == "__main__":
    main()
