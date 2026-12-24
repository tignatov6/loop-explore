# Stage C — scale probe without training

Random-initialised models, forward only, batch 1, fp32, 2 vCPU (Xeon @2.6 GHz,
AVX-512), medians of 3 runs after 1 warmup. `scripts/stage_c_probe.py`, raw data
in `stage_c.csv`, figure in `fig_stage_c.png`.

Two questions: (1) how does the price of a loop cycle scale with dim/ctx;
(2) how does the price of *observing* the model (state + logits + stopping rule)
scale, and when is that observation cheaper than a cycle.

## Measured

| dim | ctx | base ms | GF/s | cycle mid ms | cycle mlp ms | extract ms | KL full ms | KL sub64 ms | obs/cycle full | obs/cycle sub64 |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 256 | 3.7 | 81 | 1.68 | 0.56 | 0.71 | 4.08 | 1.07 | 2.85 | 1.06 |
| 64 | 512 | 7.1 | 104 | 2.86 | 1.11 | 1.05 | 15.88 | 1.14 | 5.92 | 0.76 |
| 64 | 1024 | 16.4 | 123 | 6.16 | 3.09 | 2.15 | 33.34 | 1.06 | 5.76 | 0.52 |
| 128 | 256 | 6.4 | 125 | 2.33 | 1.62 | 1.13 | 3.74 | 1.12 | 2.08 | 0.96 |
| 128 | 512 | 12.9 | 146 | 5.07 | 2.72 | 2.02 | 7.57 | 1.10 | 1.89 | 0.62 |
| 128 | 1024 | 25.3 | 191 | 9.46 | 5.40 | 3.71 | 32.72 | 1.18 | 3.85 | 0.52 |
| 256 | 256 | 13.9 | 174 | 5.70 | 5.82 | 2.16 | 3.86 | 1.28 | 1.06 | 0.60 |
| 256 | 512 | 27.4 | 196 | 11.53 | 10.77 | 3.75 | 15.11 | 1.14 | 1.64 | 0.42 |
| 256 | 1024 | 54.4 | 237 | 22.11 | 20.82 | 7.16 | 30.34 | 1.12 | 1.70 | 0.37 |
| 512 | 256 | 38.8 | 208 | 15.59 | 19.25 | 4.41 | 4.19 | 1.50 | 0.55 | 0.38 |
| 512 | 512 | 82.4 | 209 | 36.52 | 32.52 | 8.17 | 9.16 | 1.25 | 0.47 | 0.26 |
| 512 | 1024 | 157.6 | 245 | 74.70 | 65.35 | 14.98 | 36.06 | 1.25 | 0.68 | 0.22 |

`cycle mid` = one middle_block cycle (2 core layers), measured as (t[N=4]-t[N=1])/3.
`cycle mlp` = one mlp_only cycle (4 MLP sweeps), (t[N=2]-t[N=1]).
`extract` = `ln_f` + head projection to logits over all T positions.
`KL full` = KL(p_prev||p_cur) + argmax stability on [1,T,V=4096].
`KL sub64` = same rule on 64 strided positions.
`obs/cycle full` = (extract + KL full) / cycle; `sub64` = (extract + KL sub64) / cycle —
conservative, because the implementation slices positions *before* projecting.

## Findings

**1. The throughput anchor in the plan is ~3x pessimistic.** Forward-only throughput
measured 81 GF/s at dim 64/ctx 256 and 245 GF/s at dim 512/ctx 1024 (2 vCPU with
AVX-512, fp32). A real Stage A training step (dim 128, ctx 256, batch 16, V=4096)
costs 339 ms for ~34 GFLOP → ~100 GF/s effective, i.e. 3x the assumed 28-37 GF/s.
Consequence: Stage A `base` = 6000 steps in **34 min**, not 2.1 h. The old dim-64
runs were slow (65 ms/step for 0.9 GFLOP ≈ 14 GF/s) because of per-op dispatch
overhead at tiny tensors, not because of a low hardware ceiling.

**2. The stopping overhead is neither ~2% nor constant — it is O(T·V) arithmetic.**
KL over full logits costs 4.1 ms at ctx 256, 33-36 ms at ctx 1024, and does not
depend on dim at all: it is bound by `log_softmax`/`kl_div` transcendentals over
T·V elements (~4.2M elements at ctx 1024, V=4096). Relative to one middle_block
cycle that is 2.9x at dim 64, 2.1x at dim 128, 1.06x at dim 256 and 0.55x at
dim 512 — the share shrinks with dim only because the cycle grows as d², not
because the observation gets cheaper. At the old char-level setup (V=65, ctx 64)
this term was invisible; at V=4096 it is the reason a naive convergence rule is a
*net loss* at dim ≤ 128.

**3. Cutting the observation to a subsample of positions removes the ctx dependence.**
KL on 64 strided positions is flat at 1.1-1.5 ms for every dim and every ctx up to
2048 (where the full rule needs 70-73 ms). The implementation goes one step further
and projects only the sampled positions, so a stopping check at Stage A costs
~0.3-1.4 ms. At generation the rule looks at the final position only: same
semantics, T× cheaper.

**4. mlp_only vs middle_block per cycle depends on dim.** At dim ≤ 128 an mlp_only
cycle is cheaper than a middle_block cycle (1.62 vs 2.33 ms at dim 128/ctx 256);
at dim 512 it is dearer (19.3 vs 15.6 ms), because 4 MLP sweeps (32d²) cost more
than 2 full blocks (24d²). mlp_only only wins at large ctx, where it avoids
repeating the attention term.

**5. Consequence for the matrix.** Adaptive runs use `obs_positions: 64`, which is
what makes `a_mid_conv` train *faster* than fixed `middle_block N=4` (496 vs 640
ms/step in a 100-step smoke). Without it the same run costs 847 ms/step, i.e.
+32% over fixed depth — the observation, not the criterion, would have decided
the outcome.
