"""Stage A analysis: tables, figures and a decision summary.

Works on whatever subset of runs has finished (the matrix is resumable and long),
so it can be re-run at any point:

  python scripts/stage_a_report.py --logs logs_stageA --out report_stageA
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ORDER = [
    "a_base", "a_base_long17", "a_mlp_n2", "a_mid_n4", "a_base_long25",
    "a_full_n2", "a_full_long", "a_n2", "a_mlp_n4", "a_mid_n2", "a_per_n2",
    "a_mid_conv", "a_mlp_conv", "a_mid_manual", "a_mid_gate",
]
LABEL = {
    "a_base": "base", "a_base_long17": "base_long x1.7", "a_base_long25": "base_long x2.5",
    "a_mlp_n2": "mlp_only N2", "a_mlp_n4": "mlp_only N4", "a_mid_n4": "middle N4",
    "a_mid_n2": "middle N2", "a_per_n2": "per_layer N2", "a_full_n2": "full_stack N2",
    "a_full_long": "full_stack N2 x3", "a_mid_conv": "middle convergence",
    "a_mlp_conv": "mlp convergence", "a_mid_manual": "middle manual-gate",
    "a_mid_gate": "middle learned gate",
}


def load_runs(logs: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(logs.iterdir()):
        sp = d / "summary.jsonl"
        if not d.is_dir() or not sp.exists():
            continue
        recs = [json.loads(line) for line in sp.read_text().splitlines() if line.strip()]
        if not recs:
            continue
        r = recs[-1]
        cfgf = d / "config.resolved.yaml"
        cfg = {}
        if cfgf.exists():
            import yaml

            cfg = yaml.safe_load(cfgf.read_text())
        base = r["name"].rsplit("_s", 1)[0] if "_s" in r.get("name", "") else r.get("name", "")
        rows.append({
            "name": r.get("name"),
            "base": base,
            "label": LABEL.get(base, base),
            "status": r.get("status"),
            "seed": r.get("seed", cfg.get("experiment", {}).get("seed")),
            "loop": r.get("loop_type"),
            "N": r.get("N"),
            "Nmax": r.get("Nmax"),
            "stopper": r.get("stopper"),
            "params": r.get("params_model"),
            "steps": r.get("steps"),
            "flops_trained_GF": (r.get("flops_trained") or 0) / 1e9,
            "train_s": r.get("train_time_s"),
            "step_ms": r.get("step_ms"),
            "train_ppl": r.get("train_ppl_final"),
            "val_ppl": r.get("val_ppl"),
            "inf_ms_tok": r.get("inf_ms_per_token"),
            "inf_cycles": r.get("inf_avg_cycles"),
            "val_cycles": r.get("val_avg_cycles"),
            "frac_nmax": r.get("val_frac_at_nmax"),
            "obs_ms_full": r.get("obs_ms_full"),
            "obs_ms_last": r.get("obs_ms_last"),
            "rss_mb": r.get("peak_rss_mb"),
            "domain_ppl": r.get("domain_ppl") or {},
            "cycle_hist": r.get("val_cycle_hist") or {},
            "family": cfg.get("experiment", {}).get("family", ""),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["order"] = df["base"].map(lambda b: ORDER.index(b) if b in ORDER else 99)
    return df.sort_values(["order", "seed"]).reset_index(drop=True)


def noise_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for base, g in df[df.seed.notna()].groupby("base"):
        if len(g) < 2:
            continue
        vals = g.val_ppl.astype(float)
        out.append({
            "config": g.label.iloc[0], "n_seeds": len(g),
            "val_ppl_mean": vals.mean(), "val_ppl_std": vals.std(ddof=1),
            "val_ppl_range": vals.max() - vals.min(),
            "val_ppl_min": vals.min(), "val_ppl_max": vals.max(),
        })
    return pd.DataFrame(out).sort_values("val_ppl_mean") if out else pd.DataFrame()


def figures(df: pd.DataFrame, noise: pd.DataFrame, out: Path) -> list[Path]:
    figs = []
    plt.rcParams.update({"font.size": 8})

    # 1. quality per config with seed spread
    agg = df.groupby(["base", "label", "order"], as_index=False).agg(
        mean=("val_ppl", "mean"), lo=("val_ppl", "min"), hi=("val_ppl", "max"), n=("val_ppl", "size"))
    agg = agg.sort_values("order")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = range(len(agg))
    ax.bar(xs, agg["mean"], color="#4c78a8", alpha=0.85)
    ax.errorbar(xs, agg["mean"], yerr=[agg["mean"] - agg["lo"], agg["hi"] - agg["mean"]],
                fmt="none", ecolor="k", capsize=3, lw=1)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(agg["label"], agg["n"])], rotation=35, ha="right")
    ax.set_ylabel("val perplexity (BPE 4k, mixed corpus)")
    ax.set_title("Stage A: validation perplexity by config (whiskers = seed range)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = out / "fig_a_quality.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    figs.append(p)

    # 2. iso-compute: quality vs training FLOPs
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fam_color = {"anchor": "#4c78a8", "control": "#f58518", "loop": "#54a24b",
                 "adaptive": "#b279a2", "smoke": "#999999"}
    for base, g in df.groupby("base"):
        ax.scatter(g.flops_trained_GF, g.val_ppl, s=28,
                   color=fam_color.get(g.family.iloc[0], "#333"), label=None)
        ax.annotate(g.label.iloc[0], (g.flops_trained_GF.mean(), g.val_ppl.mean()),
                    fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("training cost, GFLOP (log)")
    ax.set_ylabel("val perplexity")
    ax.set_title("Iso-compute view: is a loop worth its FLOPs?")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out / "fig_a_iso_compute.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    figs.append(p)

    # 3. per-domain perplexity
    dom_rows = []
    for _, r in df.iterrows():
        for d, v in (r.domain_ppl or {}).items():
            dom_rows.append({"label": r["label"], "domain": d, "ppl": v})
    if dom_rows:
        dd = pd.DataFrame(dom_rows)
        piv = dd.pivot_table(index="label", columns="domain", values="ppl", aggfunc="mean")
        piv = piv.loc[[l for l in agg["label"] if l in piv.index]]
        fig, ax = plt.subplots(figsize=(9, 3.4))
        piv.plot(kind="bar", ax=ax, width=0.8)
        ax.set_yscale("log")
        ax.set_ylabel("per-domain val PPL (log)")
        ax.set_title("Where the differences come from: per-domain perplexity")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, ncol=4)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        fig.tight_layout()
        p = out / "fig_a_domains.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        figs.append(p)

    # 4. depth histograms for adaptive runs
    ad = df[df.stopper.isin(["convergence", "conv_manual", "learned_gate", "oracle_gate"])]
    if not ad.empty:
        fig, ax = plt.subplots(figsize=(6.6, 3.4))
        width = 0.8 / max(1, len(ad))
        for i, (_, r) in enumerate(ad.iterrows()):
            hist = {int(k): v for k, v in (r.cycle_hist or {}).items()}
            if not hist:
                continue
            tot = sum(hist.values())
            ks = sorted(hist)
            ax.bar([k + i * width for k in ks], [hist[k] / tot for k in ks],
                   width=width, label=f"{r.label} (mean {r.val_cycles:.2f})")
        ax.set_xlabel("cycles per token at validation (deploy rule)")
        ax.set_ylabel("fraction of tokens")
        ax.set_title("Depth actually used by the adaptive rules")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = out / "fig_a_depth_hist.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        figs.append(p)

    # 5. quality vs N per loop type (fixed runs only)
    fx = df[df.stopper.isin(["fixed", None]) | df.stopper.isna()]
    fx = fx[fx.N.notna()]
    if not fx.empty:
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        for loop, g in fx.groupby("loop"):
            g = g.sort_values("N")
            ax.plot(g.N, g.val_ppl, marker="o", label=loop)
        ax.set_xlabel("N (cycles)")
        ax.set_ylabel("val perplexity")
        ax.set_title("Fixed depth: quality vs N (single seed)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out / "fig_a_vs_n.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        figs.append(p)
    return figs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs_stageA")
    ap.add_argument("--out", default="report_stageA")
    args = ap.parse_args()
    logs, out = Path(args.logs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)

    df = load_runs(logs)
    if df.empty:
        print("no finished runs yet")
        return
    df.drop(columns=["domain_ppl", "cycle_hist"]).to_csv(out / "tables" / "runs.csv", index=False)
    noise = noise_table(df)
    if not noise.empty:
        noise.to_csv(out / "tables" / "noise_floor.csv", index=False)

    figs = figures(df, noise, out)
    print(f"runs: {len(df)}  configs: {df.base.nunique()}")
    print(f"tables -> {out/'tables'}  figures -> {[f.name for f in figs]}")
    if not noise.empty:
        print(noise.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
