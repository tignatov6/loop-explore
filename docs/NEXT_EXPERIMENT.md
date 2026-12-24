# Stage A/B/C — status, measured budget, deviations from the plan

This document tracks the execution of the plan "CPU-budgeted iso-compute study of
looped transformers". It records what was built, what was measured, where the
plan's assumptions turned out to be wrong, and what is running right now.

## 0. Fixes done before scaling (as required by the plan)

| Fix | Status | Where |
|---|---|---|
| Noise floor: 3 seeds for the anchors | **running** (seeds 42/1234/2024 on base, base_long, mlp_n2, mid_n4) | `configs/stageA/` |
| Per-token stopping in val (deploy behaviour) | **done** | `model._adaptive_tokens`, `Stopper.observe_tokens` |
| Stopper overhead measured directly, not inferred | **done** | `scripts/stage_c_probe.py`, `probes/stage_c/` |
| LR sensitivity (0.5x on full_n2 and mid_n4) | **queued** | `configs/fix/` (to be generated) |
| Checkpoints every 500 steps + resume | **done** | `train.ckpt_every`, `train.resume_from` |
| results.csv: FLOPs/step, wall-clock, seed, per-domain PPL, depth histograms, overhead | **done** | `scripts/run_experiment.py` |

Two deliberate deviations:

* **Per-token exit does not save FLOPs on a dense tensor.** Freezing finished
  positions with a mask gives every token its own depth, but the cycle still runs
  for the whole batch; wall-clock is only saved when all positions have stopped.
  Real per-token savings would need ragged/packed execution, which is not worth
  the complexity at batch 16 on CPU. This is why the *deploy* metric is
  `branch_token` + `obs_last_only` (decision at the final position) rather than
  the masked training path.
* **Data order is fixed** (`order_seed=1234`) and identical for every run, so the
  measured noise floor covers initialisation only. Architecture deltas are then
  not contaminated by batch-order noise; the price is a slightly optimistic
  floor.

## 1. Data: what actually got built

HuggingFace and `raw.githubusercontent.com` are unreachable from this sandbox, so
the corpus was assembled from reachable mirrors (`scripts/build_corpus.py`):

| domain | source | train MB | val tokens |
|---|---|---|---|
| prose | TinyStories (1 shard of a GitHub parquet mirror), 12.8k stories | 11.4 | 164k |
| wiki | wikitext-2 train split (GitHub mirror) | 10.1 | 157k |
| code | CPython 3.11.2 `Lib/*.py`, one module per doc | 11.3 | 247k |
| struct | synthetic tables / arithmetic / config blocks (9k docs) | 1.6 | 37k |

34.8 MB train → **11.07M BPE tokens** (vocab 4096, byte-level BPE, trained on the
train split only), 605k val tokens. Every document starts with an ASCII domain
tag (`<<PROSE>>`, `<<WIKI>>`, `<<CODE>>`, `<<STRUCT>>`), which is what makes
per-domain PPL measurable.

Stage A budget (6000 steps × 16 × 256 = 24.6M tokens) is **2.2 epochs** over this
corpus — more than the plan intended, but the alternative (100-200 MB of text)
is not reachable from this sandbox. This makes Stage A slightly over-trained
relative to Chinchilla, which matters only for absolute PPL, not for the
iso-compute comparisons.

## 2. Measured budget (replaces the plan's estimate)

Stage A smoke, 100 steps, dim 128 / ctx 256 / batch 16 / V=4096:

| config | ms/step | 6000 steps | plan's estimate |
|---|---|---|---|
| base | 339 | **34 min** | 2.1 h |
| mlp_only N=2 | 416 | 42 min | 3.3 h |
| middle_block N=4 | 640 | 64 min | 4.8 h |
| middle_block N=4 + convergence (obs 64) | 496 | 50 min | — |
| middle_block N=4 + convergence (full obs) | 847 | 85 min | — |
| full_stack N=2 | ~700 (est) | ~70 min | — |
| full_stack N=4 | ~1300 (est) | ~2.2 h | 7.5 h |

The whole 22-run Stage A matrix is therefore **~16-18 h on 2 vCPU**, not 120 h;
the difference is explained in `probes/stage_c/SUMMARY.md` (the plan's 28-37 GF/s
anchor is 3x too low — the old dim-64 runs were dispatch-bound, not
hardware-bound). Stage B (dim 256, ctx 512, 5.24M params) at ~100 GF/s projects to
~2.6 h per `base` run and ~6.5 h per `middle_block N=4` run; a 5-config × 2-seed
confirmation is ~30 h.

## 3. What changed in the code

| file | change |
|---|---|
| `src/loop_lm/bpe.py` | BPE training, .bin tokenisation, mmap `BinDataset`, deterministic batch order |
| `src/loop_lm/model.py` | `_token_states`, `_obs` (observation on a strided position subsample), `_adaptive_tokens` (per-position and last-position-only exit) |
| `src/loop_lm/stoppers.py` | `observe_tokens` for convergence and learned gate; `supports_per_token` |
| `src/loop_lm/train.py` | BPE data path, per-domain val PPL, `estimate_flops`, `quick_eval` every 500 steps, `bench_observation`, checkpoints + resume |
| `scripts/run_experiment.py` | extended results schema (seed, FLOPs, layer passes, per-domain PPL, depth fractions, observation cost) |
| `scripts/stage_c_probe.py`, `scripts/fig_stage_c.py` | Stage C |
| `scripts/build_corpus.py`, `scripts/tokenize_corpus.py` | corpus + tokenizer |
| `scripts/gen_stage_configs.py` | Stage A matrix (22 configs) + run order |

## 4. Matrix actually running (`configs/stageA_order.txt`, 22 runs)

Priority order, exactly so that the load-bearing comparisons finish first:

1. **anchors, 3 seeds each**: `base`, `base_long17` (×1.7 steps), `mlp_n2`, `mid_n4`
2. **controls**: `base_long25` (iso-compute opponent of `mid_n4`), `full_n2`, `full_long` (N=2 × 3 steps)
3. **other loops**: `mlp_n4`, `mid_n2`, `per_n2`
4. **adaptive**: `mid_conv`, `mlp_conv` (convergence, obs 64, min depth 2), `mid_manual` (hand-crafted features + conv), `mid_gate` (learned ACT gate)

Everything is resumable: `run_matrix.py --skip-existing` continues where it left
off, checkpoints are written every 500 steps.

## 5. Decisions taken while the matrix runs

* `conv_trajectory` dropped (as the plan says).
* eps for convergence set from the old-scale calibration (0.15 middle / 0.20 mlp);
  the new-scale refresh of that diagnostic is part of Stage A output
  (`cycle_stats` per depth), so eps can be re-derived before Stage B.
* `oracle_gate` is implemented as supervised halting on offline depth labels
  (`src/loop_lm/oracle.py`): label = first depth where the CE gain of the next
  cycle drops below delta. It needs a trained trunk checkpoint, so it runs after
  `mid_n4` finishes, not now.

## 6. Scope decision (recorded)

Stage B is **not** being run now: the campaign stops at Stage A + Stage C, and the
results go into the report. If Stage B is revived later, the agreed minimum is
6 configs x 2 seeds (base, base_long25, mlp_n2, mid_n4, mid_conv Nmax=6,
base_long17).
