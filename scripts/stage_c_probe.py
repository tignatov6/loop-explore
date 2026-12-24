"""Stage C: scale-probe without training.

Random init is enough to answer the scaling question: how does the price of one
loop cycle compare with the price of observing the model (state + logits) and
running the stopping rule, as dim / ctx / vocab grow?

The probe deliberately splits the "stopper overhead" into the parts that scale
differently, because they have different optimisations:

  cycle     = one extra core pass                       O(T * d^2 * L_core)
  extract   = ln_f + head projection to logits          O(T * d * V)
  kl        = KL(p_prev || p_cur) + argmax stability    O(T * V)
  gate      = stopper head on the pooled state          O(d * hidden)

A cheap cycle with an expensive observation is the regime where adaptive
stopping loses; a cheap observation with an expensive cycle is where it wins.

Usage:
  python scripts/stage_c_probe.py --out probes/stage_c
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loop_lm.model import LoopTransformer  # noqa: E402
from loop_lm.stoppers import ConvergenceStopper, ConvManualStopper, LearnedGateStopper  # noqa: E402


def timeit(fn, repeats: int = 3, warmup: int = 1) -> float:
    """Median wall-clock of fn() in ms."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def count_flops(dim: int, layers: int, ctx: int, vocab: int, attn_quad: bool = True) -> float:
    """Forward-only FLOPs (2*P*T): linear part + 4*T^2*d per layer for attention.

    Note: training costs 3x this (2PT forward + 4PT backward). The probe measures
    a forward pass, so the throughput number must use the 2PT convention -
    otherwise it reads 3x too high.
    """
    p_layer = 12 * dim * dim            # attn (4d^2) + mlp (8d^2) at mlp_ratio=4
    flops = 2.0 * layers * p_layer * ctx
    if attn_quad:
        flops += 4.0 * layers * ctx * ctx * dim
    flops += 2.0 * ctx * dim * vocab    # final projection
    return flops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="probes/stage_c")
    ap.add_argument("--dims", default="64,128,256,512")
    ap.add_argument("--ctx", default="256,512,1024")
    ap.add_argument("--ctx-extra", default="2048", help="measured for extract/kl only")
    ap.add_argument("--vocab", default="65,4096,8192")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dims = [int(x) for x in args.dims.split(",")]
    ctxs = [int(x) for x in args.ctx.split(",")]
    ctx_extra = [int(x) for x in args.ctx_extra.split(",") if x]
    vocabs = [int(x) for x in args.vocab.split(",")]
    V_main = vocabs[min(1, len(vocabs) - 1)]

    rows: list[dict] = []
    print(f"threads={args.threads} dims={dims} ctx={ctxs} vocab={vocabs}")

    for dim in dims:
        heads = max(4, dim // 64)
        for ctx in ctxs + ctx_extra:
            extra_only = ctx not in ctxs
            row: dict = {"dim": dim, "ctx": ctx, "vocab": V_main, "layers": args.layers}

            idx = torch.randint(0, V_main, (1, ctx))
            repeats = args.repeats if dim * ctx <= 256 * 1024 else max(2, args.repeats - 1)

            if not extra_only:
                with torch.inference_mode():
                    base = LoopTransformer(
                        vocab_size=V_main, dim=dim, n_layers=args.layers, n_heads=heads,
                        block_size=ctx, loop_type="base",
                    ).eval()
                    mid1 = LoopTransformer(
                        vocab_size=V_main, dim=dim, n_layers=args.layers, n_heads=heads,
                        block_size=ctx, loop_type="middle_block",
                    ).eval()
                    mid4 = LoopTransformer(
                        vocab_size=V_main, dim=dim, n_layers=args.layers, n_heads=heads,
                        block_size=ctx, loop_type="middle_block",
                    ).eval()
                    mlp1 = LoopTransformer(
                        vocab_size=V_main, dim=dim, n_layers=args.layers, n_heads=heads,
                        block_size=ctx, loop_type="mlp_only",
                    ).eval()
                    mlp2 = LoopTransformer(
                        vocab_size=V_main, dim=dim, n_layers=args.layers, n_heads=heads,
                        block_size=ctx, loop_type="mlp_only",
                    ).eval()

                    t_base = timeit(lambda: base(idx, n_cycles=1), repeats)
                    t_mid1 = timeit(lambda: mid1(idx, n_cycles=1), repeats)
                    t_mid4 = timeit(lambda: mid4(idx, n_cycles=4), repeats)
                    t_mlp1 = timeit(lambda: mlp1(idx, n_cycles=1), repeats)
                    t_mlp2 = timeit(lambda: mlp2(idx, n_cycles=2), repeats)

                # middle_block cycle = 2 core layers; mlp_only cycle = 4 MLP sweeps
                cycle_mid = (t_mid4 - t_mid1) / 3.0          # ms per cycle (2 layers)
                cycle_mlp = (t_mlp2 - t_mlp1) / 1.0          # ms per cycle (4 MLPs)
                flops = count_flops(dim, args.layers, ctx, V_main)
                row.update(
                    t_base_ms=t_base, t_mid_n1_ms=t_mid1, t_mid_n4_ms=t_mid4,
                    t_mlp_n1_ms=t_mlp1, t_mlp_n2_ms=t_mlp2,
                    cycle_mid_ms=cycle_mid, cycle_mlp_ms=cycle_mlp,
                    cycle_mid_ms_tok=cycle_mid / ctx, cycle_mlp_ms_tok=cycle_mlp / ctx,
                    gflops_base=flops / (t_base * 1e-3) / 1e9,
                    t_base_ms_tok=t_base / ctx,
                )

            # ---- observation cost (state + logits) and KL, per vocab ---- #
            with torch.inference_mode():
                model = LoopTransformer(
                    vocab_size=V_main, dim=dim, n_layers=args.layers, n_heads=heads,
                    block_size=ctx, loop_type="middle_block",
                ).eval()
                x = torch.randn(1, ctx, dim)
                t_extract = timeit(lambda: model._state_and_logits(x), repeats)
                row["extract_ms"] = t_extract
                row["extract_ms_tok"] = t_extract / ctx

                for V in vocabs:
                    logits = torch.randn(1, ctx, V)
                    prev = torch.randn(1, ctx, V)
                    st = ConvergenceStopper(nmax=4, eps_kl=0.15, argmax_frac=0.85)
                    st.reset()
                    st.set_ref(x.mean(1), prev)
                    t_kl = timeit(lambda: st.observe(x.mean(1), logits, 1), repeats)
                    row[f"kl_ms_v{V}"] = t_kl
                    row[f"kl_ms_tok_v{V}"] = t_kl / ctx
                    # full observation at this vocab = extract + kl
                    row[f"observe_ms_v{V}"] = t_extract * (V / V_main) + t_kl

                # ---- cheap KL surrogate: subsample positions before the KL ---- #
                for n_sub in (64,):
                    sub = min(n_sub, ctx)
                    lg_s = torch.randn(1, sub, V_main)
                    pv_s = torch.randn(1, sub, V_main)
                    st_s = ConvergenceStopper(nmax=4, eps_kl=0.15, argmax_frac=0.85)
                    st_s.reset()
                    st_s.set_ref(torch.randn(1, sub, dim).mean(1), pv_s)
                    t_kl_sub = timeit(lambda: st_s.observe(torch.randn(1, sub, dim).mean(1), lg_s, 1), repeats)
                    row[f"kl_ms_sub{n_sub}"] = t_kl_sub
                    row[f"kl_ms_tok_sub{n_sub}"] = t_kl_sub / ctx

                # ---- stopper heads ---- #
                state = torch.randn(1, dim)
                gate = LearnedGateStopper(dim=dim)
                gate.reset()
                t_gate = timeit(lambda: gate.observe(state, logits[:, :, :V_main], 1), repeats)
                convm = ConvManualStopper()
                convm.reset()
                convm.set_ref(state, logits[:, :, :V_main])
                t_conv = timeit(lambda: convm.observe(state, logits[:, :, :V_main], 1), repeats)
                row["gate_ms"] = t_gate
                row["conv_manual_ms"] = t_conv

            # ---- shares (per cycle, at main vocab) ---- #
            if not extra_only:
                obs_main = row["extract_ms"] + row["kl_ms_v" + str(V_main)]
                for tag, cyc in (("mid", cycle_mid), ("mlp", cycle_mlp)):
                    row[f"share_obs_{tag}"] = obs_main / cyc if cyc > 0 else float("nan")
                    row[f"share_extract_{tag}"] = row["extract_ms"] / cyc if cyc > 0 else float("nan")
                    row[f"share_kl_{tag}"] = row["kl_ms_v" + str(V_main)] / cyc if cyc > 0 else float("nan")
                    row[f"share_gate_{tag}"] = row["gate_ms"] / cyc if cyc > 0 else float("nan")
                    row[f"share_conv_{tag}"] = row["conv_manual_ms"] / cyc if cyc > 0 else float("nan")
                    sub_tot = row["extract_ms"] + row["kl_ms_sub64"]
                    row[f"share_obs_sub64_{tag}"] = sub_tot / cyc if cyc > 0 else float("nan")

            rows.append(row)
            print(
                f"d={dim:4d} ctx={ctx:5d} | base {row.get('t_base_ms', float('nan')):7.1f}ms "
                f"({row.get('gflops_base', float('nan')):5.1f} GFLOP/s) | "
                f"cycle mid {row.get('cycle_mid_ms', 0):6.2f} mlp {row.get('cycle_mlp_ms', 0):6.2f} | "
                f"extract {row['extract_ms']:6.2f} kl@V{V_main} {row['kl_ms_v' + str(V_main)]:6.2f} "
                f"(sub64 {row.get('kl_ms_sub64', float('nan')):5.2f}) | "
                f"share obs mid {row.get('share_obs_mid', float('nan')):5.2f} "
                f"mlp {row.get('share_obs_mlp', float('nan')):5.2f}"
            )

    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (out / "stage_c.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nwrote {out / 'stage_c.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
