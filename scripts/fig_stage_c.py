"""Figure for the Stage C scale probe (no training)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path("probes/stage_c/stage_c.csv")
OUT = Path("probes/stage_c")


def load() -> list[dict]:
    with SRC.open() as fh:
        return list(csv.DictReader(fh))


def f(row: dict, key: str) -> float:
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def main() -> None:
    rows = [r for r in load() if r.get("t_base_ms", "nan") != "nan"]
    dims = sorted({int(r["dim"]) for r in rows})
    ctxs = sorted({int(r["ctx"]) for r in rows})

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # (a) overhead share vs dim, one line per ctx
    ax = axes[0]
    for ctx in ctxs:
        sel = [r for r in rows if int(r["ctx"]) == ctx]
        sel.sort(key=lambda r: int(r["dim"]))
        ax.plot([int(r["dim"]) for r in sel], [f(r, "share_obs_mid") for r in sel],
                marker="o", label=f"full-logit KL, ctx={ctx}")
        ax.plot([int(r["dim"]) for r in sel], [f(r, "share_obs_sub64_mid") for r in sel],
                marker="s", linestyle="--", alpha=0.75, label=f"subsampled KL(64), ctx={ctx}")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("dim")
    ax.set_ylabel("observation cost / one cycle price")
    ax.set_title("(a) Stopping overhead relative to a cycle")
    ax.legend(fontsize=6.5, ncol=1)
    ax.grid(alpha=0.3)

    # (b) absolute cost per cycle, stacked for dim at ctx=512
    ax = axes[1]
    ctx = 512 if 512 in ctxs else ctxs[-1]
    sel = sorted([r for r in rows if int(r["ctx"]) == ctx], key=lambda r: int(r["dim"]))
    xs = [int(r["dim"]) for r in sel]
    cyc = [f(r, "cycle_mid_ms") for r in sel]
    ext = [f(r, "extract_ms") for r in sel]
    kl = [f(r, "kl_ms_v4096") for r in sel]
    sub = [f(r, "kl_ms_sub64") for r in sel]
    ax.plot(xs, cyc, marker="o", label="one middle_block cycle")
    ax.plot(xs, kl, marker="s", label="KL on full logits (V=4096)")
    ax.plot(xs, sub, marker="^", label="KL on 64 positions")
    ax.plot(xs, ext, marker="d", label="state+logits extraction")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("dim")
    ax.set_ylabel(f"ms per cycle (ctx={ctx})")
    ax.set_title("(b) Where the per-cycle time goes")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # (c) KL cost vs ctx (full vs subsampled) at dim=128
    ax = axes[2]
    all_rows = load()
    for dim in (128, 512):
        sel = sorted([r for r in all_rows if int(r["dim"]) == dim], key=lambda r: int(r["ctx"]))
        ax.plot([int(r["ctx"]) for r in sel], [f(r, "kl_ms_v4096") for r in sel],
                marker="o", label=f"full logits, dim={dim}")
        ax.plot([int(r["ctx"]) for r in sel], [f(r, "kl_ms_sub64") for r in sel],
                marker="^", linestyle="--", label=f"64 positions, dim={dim}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("ctx")
    ax.set_ylabel("ms per KL check (V=4096)")
    ax.set_title("(c) KL cost is O(ctx*V), not constant")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    fig.suptitle("Stage C: price of a cycle vs price of observing the model (2 vCPU, fp32, batch 1)", fontsize=10)
    fig.tight_layout()
    out = OUT / "fig_stage_c.png"
    fig.savefig(out, dpi=160)
    print("wrote", out)


if __name__ == "__main__":
    main()
