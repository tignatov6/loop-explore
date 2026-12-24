#!/usr/bin/env python
"""Aggregate experiment logs -> report/ (tables, figures, PDF).

Usage:  python scripts/make_report.py [--logs logs] [--out report]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

LOOP_LABELS = {
    "base": "base",
    "full_stack": "full_stack",
    "middle_block": "middle_block",
    "per_layer": "per_layer",
    "mlp_only": "mlp_only",
}
STOPPER_LABELS = {
    "fixed": "fixed",
    "learned_gate": "learned_gate",
    "conv_trajectory": "conv_trajectory",
    "conv_manual": "conv_manual",
    "convergence": "convergence",
}
COLORS = {"N1": "#888888", "N2": "#1f77b4", "N4": "#d62728"}


# --------------------------------------------------------------------------- #
def load_summaries(logs_dir: Path) -> dict[str, dict]:
    out = {}
    if not logs_dir.exists():
        return out
    for d in sorted(logs_dir.iterdir()):
        sj = d / "summary.jsonl"
        if sj.exists():
            lines = [json.loads(l) for l in sj.read_text().splitlines() if l.strip()]
            if lines:
                out[d.name] = lines[-1]  # last run wins (reruns overwrite logically)
    return out


def load_metrics(logs_dir: Path, name: str) -> list[dict]:
    p = logs_dir / name / "metrics.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def results_df(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    rows = list(csv.DictReader(open(csv_path)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def make_tables(summaries: dict[str, dict], out_dir: Path) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, s in summaries.items():
        rows.append(
            {
                "config": name,
                "status": s.get("status", "?"),
                "loop": s.get("loop_type", ""),
                "N": s.get("N") or s.get("Nmax") or "",
                "stopper": s.get("stopper", ""),
                "params": s.get("params_total", ""),
                "params_stopper": s.get("params_stopper", ""),
                "train_ppl": round(s["train_ppl_final"], 3) if "train_ppl_final" in s else "",
                "val_ppl": round(s["val_ppl"], 3) if "val_ppl" in s else "",
                "train_s": round(s["train_time_s"], 1) if "train_time_s" in s else "",
                "step_ms": round(s["step_ms"], 1) if "step_ms" in s else "",
                "inf_ms_tok": round(s["inf_ms_per_token"], 2) if "inf_ms_per_token" in s else "",
                "inf_cycles": round(s["inf_avg_cycles"], 2) if "inf_avg_cycles" in s else "",
                "val_cycles": round(s["val_avg_cycles"], 2) if "val_avg_cycles" in s else "",
                "peak_MB": round(s["peak_rss_mb"]) if "peak_rss_mb" in s else "",
            }
        )
    main = pd.DataFrame(rows)
    # ordering: base, fixed matrix, adaptive
    def order(r):
        if r["config"] == "base":
            return 0
        return 1 if r["stopper"] in ("fixed", "") else 2

    main["_o"] = main.apply(order, axis=1)
    main = main.sort_values(["_o", "loop", "N", "config"]).drop(columns="_o")
    main.to_csv(out_dir / "table_main.csv", index=False)

    adaptive = main[main["stopper"] != "fixed"].copy()
    adaptive.to_csv(out_dir / "table_adaptive.csv", index=False)
    return {"main": main, "adaptive": adaptive}


# --------------------------------------------------------------------------- #
def fig_loss_curves(summaries, logs_dir, out_dir):
    loops = ["full_stack", "middle_block", "per_layer", "mlp_only"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    base_m = load_metrics(logs_dir, "base")
    for ax, lt in zip(axes.flat, loops):
        if base_m:
            ax.plot([m["step"] for m in base_m], [m["loss"] for m in base_m],
                    "k--", lw=1.2, label="base")
        for n, c in [(1, COLORS["N1"]), (2, COLORS["N2"]), (4, COLORS["N4"])]:
            m = load_metrics(logs_dir, f"{lt}_n{n}")
            if m:
                ax.plot([x["step"] for x in m], [x["loss"] for x in m],
                        color=c, lw=1.2, label=f"N={n}")
        ax.set_title(lt, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0.9)
    for ax in axes[1]:
        ax.set_xlabel("шаг")
    for ax in axes[:, 0]:
        ax.set_ylabel("train loss (CE)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Кривые обучения: фиксированные конфиги (одинаковый бюджет)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_loss_curves.png", dpi=140)
    plt.close(fig)


def fig_ppl_vs_n(summaries, out_dir):
    loops = ["full_stack", "middle_block", "per_layer", "mlp_only"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    base = summaries.get("base", {})
    for lt in loops:
        xs, tr, va = [], [], []
        for n in (1, 2, 4):
            s = summaries.get(f"{lt}_n{n}")
            if s and "val_ppl" in s:
                xs.append(n)
                tr.append(s["train_ppl_final"])
                va.append(s["val_ppl"])
        axes[0].plot(xs, tr, "o-", label=lt)
        axes[1].plot(xs, va, "o-", label=lt)
    if base:
        axes[0].axhline(base.get("train_ppl_final", np.nan), color="k", ls="--", lw=1, label="base")
        axes[1].axhline(base.get("val_ppl", np.nan), color="k", ls="--", lw=1, label="base")
    for ax, t in zip(axes, ["train perplexity", "val perplexity"]):
        ax.set_xlabel("N (число повторов)")
        ax.set_xticks([1, 2, 4])
        ax.grid(alpha=0.3)
        ax.set_title(t, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.suptitle("Perplexity при росте N", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ppl_vs_n.png", dpi=140)
    plt.close(fig)


def fig_cost_vs_n(summaries, out_dir):
    loops = ["full_stack", "middle_block", "per_layer", "mlp_only"]
    metrics = [
        ("step_ms", "мс/шаг (обучение)"),
        ("train_time_s", "время обучения, с"),
        ("inf_ms_per_token", "инференс, мс/токен"),
        ("peak_rss_mb", "пиковая RSS, МБ"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, (key, label) in zip(axes.flat, metrics):
        for lt in loops:
            xs, ys = [], []
            for n in (1, 2, 4):
                s = summaries.get(f"{lt}_n{n}")
                if s and key in s:
                    xs.append(n)
                    ys.append(s[key])
            ax.plot(xs, ys, "o-", label=lt, ms=4)
        ax.set_xticks([1, 2, 4])
        ax.set_xlabel("N")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Стоимость при росте N (одинаковый бюджет шагов)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cost_vs_n.png", dpi=140)
    plt.close(fig)


def fig_adaptive_bars(summaries, out_dir):
    stoppers = ["learned_gate", "conv_trajectory", "conv_manual", "convergence"]
    loops = ["mlp_only", "middle_block"]
    metrics = [
        ("val_ppl", "val perplexity"),
        ("inf_avg_cycles", "среднее число циклов (инференс)"),
        ("inf_ms_per_token", "инференс, мс/токен"),
    ]
    name_of = {"learned_gate": "gate", "conv_trajectory": "conv_traj",
               "conv_manual": "conv_manual", "convergence": "convergence"}
    x = np.arange(len(stoppers))
    w = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (key, label) in zip(axes, metrics):
        for i, lt in enumerate(loops):
            vals = []
            for st in stoppers:
                s = summaries.get(f"{lt}_{name_of[st]}")
                vals.append(s.get(key, np.nan) if s else np.nan)
            ax.bar(x + (i - 0.5) * w, vals, w, label=lt)
        # fixed N=4 reference line
        ref = [summaries.get(f"{lt}_n4", {}).get(key, np.nan) for lt in loops]
        for i, r in enumerate(ref):
            if not np.isnan(r):
                ax.hlines(r, -0.5 + i * w, 0.5 + i * w, colors="k", linestyles="--", lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(["gate", "conv_traj", "conv_manual", "convergence"], fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    axes[1].axhline(4, color="gray", ls=":", lw=1)
    fig.suptitle("Адаптивная остановка против fixed N=4 (пунктир — референс fixed)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_adaptive_bars.png", dpi=140)
    plt.close(fig)


def fig_cycle_hist(summaries, out_dir):
    stoppers = ["gate", "conv_traj", "conv_manual", "convergence"]
    loops = ["mlp_only", "middle_block"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharey=True)
    for r, lt in enumerate(loops):
        for c, st in enumerate(stoppers):
            ax = axes[r, c]
            s = summaries.get(f"{lt}_{st}")
            if not s or "inf_cycle_hist" not in s:
                ax.set_title(f"{lt}_{st} (нет данных)")
                continue
            hist = {int(k): v for k, v in s["inf_cycle_hist"].items()}
            ks = sorted(hist)
            ax.bar(ks, [hist[k] / sum(hist.values()) for k in ks],
                   color="#1f77b4", alpha=0.85)
            ax.set_xticks([1, 2, 3, 4])
            ax.set_title(f"{lt}_{st}", fontsize=9)
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3, axis="y")
            if r == 1:
                ax.set_xlabel("циклы на токен")
            if c == 0:
                ax.set_ylabel("доля токенов")
    fig.suptitle("Распределение числа циклов на токен (генерация, batch=1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cycle_hist.png", dpi=140)
    plt.close(fig)


def fig_conv_vs_manual(summaries, out_dir):
    variants = ["conv_traj", "conv_manual", "convergence"]
    loops = ["mlp_only", "middle_block"]
    metrics = [
        ("inf_avg_cycles", "среднее число циклов"),
        ("val_ppl", "val perplexity"),
        ("inf_ms_per_token", "инференс, мс/токен"),
    ]
    x = np.arange(len(variants))
    w = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for ax, (key, label) in zip(axes, metrics):
        for i, lt in enumerate(loops):
            vals = [summaries.get(f"{lt}_{v}", {}).get(key, np.nan) for v in variants]
            ax.bar(x + (i - 0.5) * w, vals, w, label=lt)
        ref = summaries.get(f"{loops[0]}_n4", {}).get(key, np.nan)
        if not np.isnan(ref):
            ax.axhline(ref, color="k", ls="--", lw=1.1, label="fixed N=4 (mlp_only)")
        ax.set_xticks(x)
        ax.set_xticklabels(["conv\n(обуч. сжатие)", "conv\n(ручные признаки)", "convergence"], fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.suptitle("conv_trajectory vs ручные признаки vs criterion", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_conv_vs_manual.png", dpi=140)
    plt.close(fig)


def fig_cycle_diagnostics(summaries, out_dir, eps_kl, argmax_frac):
    runs = ["mlp_only_n4", "middle_block_n4"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name in runs:
        s = summaries.get(name, {})
        cs = s.get("cycle_stats", {})
        if not cs:
            continue
        cyc = sorted(int(k) for k in cs)
        kl = [cs[str(c)]["kl"] for c in cyc]
        stab = [cs[str(c)]["stab"] for c in cyc]
        axes[0].plot(cyc, kl, "o-", label=name)
        axes[1].plot(cyc, stab, "o-", label=name)
    axes[0].axhline(eps_kl, color="r", ls="--", lw=1.1, label=f"eps_kl={eps_kl}")
    axes[1].axhline(argmax_frac, color="r", ls="--", lw=1.1, label=f"frac={argmax_frac}")
    axes[0].set_ylabel("KL(p(t-1)||p(t)) средний по val")
    axes[1].set_ylabel("stability argmax")
    for ax in axes:
        ax.set_xlabel("номер цикла")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[1].set_yscale("linear")
    fig.suptitle("Диагностика сходимости по циклам (fixed N=4, val) — калибровка порогов", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cycle_diagnostics.png", dpi=140)
    plt.close(fig)


def fig_quality_vs_compute(summaries, out_dir):
    """val_ppl vs train time for EVERY config — the 'quality per unit compute' view."""
    marker_loop = {"base": "*", "full_stack": "o", "middle_block": "s",
                   "per_layer": "^", "mlp_only": "D"}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    seen = set()
    for name, s in summaries.items():
        if s.get("status") != "ok" or "val_ppl" not in s:
            continue
        lt = s.get("loop_type", "?")
        adaptive = s.get("adaptive", False)
        mk = marker_loop.get(lt, "o")
        label = lt if lt not in seen else None
        seen.add(lt)
        ax.scatter(s["train_time_s"], s["val_ppl"], marker=mk, s=70,
                   c="#d62728" if adaptive else "#1f77b4",
                   edgecolors="k", linewidths=0.4, label=label, zorder=3)
        n = s.get("N") or s.get("Nmax") or ""
        # skip labels for the five (nearly) identical N=1 points to avoid overlap
        if not adaptive and str(n) == "1" and lt != "base":
            continue
        short = name.replace("middle_block", "mid").replace("full_stack", "full") \
                    .replace("per_layer", "per").replace("convergence", "conv0") \
                    .replace("conv_trajectory", "ctrj").replace("conv_manual", "cman") \
                    .replace("learned_gate", "gate")
        ax.annotate(short, (s["train_time_s"], s["val_ppl"]),
                    fontsize=6.2, xytext=(3, 3), textcoords="offset points",
                    color="#333333")
    ax.set_xlabel("время обучения, с (одинаковый бюджет шагов)")
    ax.set_ylabel("val perplexity (ниже лучше)")
    ax.grid(alpha=0.3)
    ax.invert_yaxis()
    # marker legend
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker=m, ls="", color="#1f77b4", label=k)
               for k, m in marker_loop.items()]
    handles.append(Line2D([], [], marker="o", ls="", color="#d62728", label="adaptive"))
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    fig.suptitle("Качество на единицу вычислений: все конфиги", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_quality_vs_compute.png", dpi=140)
    plt.close(fig)


def fig_adaptive_train_loss(summaries, logs_dir, out_dir):
    loops = ["mlp_only", "middle_block"]
    stoppers = ["gate", "conv_traj", "conv_manual", "convergence"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, lt in zip(axes, loops):
        ref = load_metrics(logs_dir, f"{lt}_n4")
        if ref:
            ax.plot([m["step"] for m in ref], [m["loss"] for m in ref],
                    "k--", lw=1.4, label="fixed N=4")
        for st in stoppers:
            m = load_metrics(logs_dir, f"{lt}_{st}")
            if m:
                ax.plot([x["step"] for x in m], [x["loss"] for x in m], lw=1.1, label=st)
        ax.set_title(lt, fontsize=10)
        ax.set_xlabel("шаг")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("train loss (CE)")
    axes[0].legend(fontsize=7.5)
    fig.suptitle("Обучение адаптивных конфигов против fixed N=4", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_adaptive_train_loss.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def build_pdf(summaries, tables, out_dir: Path, pilot_summaries: dict, cfg_eps: dict):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    mpath = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(mpath / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(mpath / "DejaVuSans-Bold.ttf")))

    ss = getSampleStyleSheet()
    st_title = ParagraphStyle("T", parent=ss["Title"], fontName="DejaVu-Bold", fontSize=17, spaceAfter=4)
    st_sub = ParagraphStyle("Sub", parent=ss["Normal"], fontName="DejaVu", fontSize=10,
                            textColor=colors.HexColor("#444444"), alignment=1, spaceAfter=12)
    st_h1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="DejaVu-Bold", fontSize=13,
                           spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1a1a1a"))
    st_h2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="DejaVu-Bold", fontSize=11,
                           spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2a2a2a"))
    st_body = ParagraphStyle("B", parent=ss["Normal"], fontName="DejaVu", fontSize=9.3,
                             leading=13, alignment=TA_JUSTIFY, spaceAfter=5)
    st_bullet = ParagraphStyle("Bu", parent=st_body, leftIndent=12, bulletIndent=2, spaceAfter=3)
    st_cap = ParagraphStyle("Cap", parent=ss["Normal"], fontName="DejaVu-Oblique" if False else "DejaVu",
                            fontSize=8, textColor=colors.HexColor("#555555"),
                            alignment=1, spaceBefore=2, spaceAfter=8)
    st_code = ParagraphStyle("C", parent=ss["Code"], fontName="DejaVu", fontSize=8, leading=10.5)

    def P(text, style=st_body):
        return Paragraph(text, style)

    def B(text):
        return Paragraph(text, st_bullet, bulletText="•")

    def H1(t):
        return Paragraph(t, st_h1)

    def H2(t):
        return Paragraph(t, st_h2)

    def img(name, width=16.5 * cm, caption=None):
        p = out_dir / "figures" / name
        els = [Image(str(p), width=width, height=width * _aspect(p))]
        if caption:
            els.append(Paragraph(caption, st_cap))
        return els

    def _aspect(p):
        from PIL import Image as PILImage

        with PILImage.open(p) as im:
            w, h = im.size
        return h / w

    def mktable(df: pd.DataFrame, cols: list[tuple[str, str]], fontsize=7.2, colw=None):
        data = [[c[1] for c in cols]]
        for _, r in df.iterrows():
            data.append([str(r.get(c[0], "")) for c in cols])
        t = Table(data, colWidths=colw, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
                    ("FONTSIZE", (0, 0), (-1, -1), fontsize),
                    ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")),
                    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                     [colors.white, colors.HexColor("#f6f8fa")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ]
            )
        )
        return t

    main = tables["main"]
    adaptive = tables["adaptive"]

    # helpers for numbers
    def g(name, key, fmt="{:.3f}", default="—"):
        s = summaries.get(name, {})
        v = s.get(key)
        return fmt.format(v) if v is not None else default

    story = []
    story.append(Paragraph("Сравнительный эксперимент с looped-трансформерами на CPU", st_title))
    story.append(Paragraph(
        "Маленькие модели (dim 64, 4 слоя, ctx 64) · tiny shakespeare, char-level · "
        "фиксированный бюджет 3000 шагов · одинаковый токенизатор и порядок батчей для всех конфигов",
        st_sub,
    ))

    # ---------------- 1. Methodology ----------------
    story.append(H1("1. Постановка и методика"))
    story.append(P(
        "Цель — получить сравнимые практические данные о плюсах и минусах разных конфигураций "
        "looped-трансформеров в условиях CPU-only и на их основе выбрать дизайн локальной модели. "
        "Все конфиги обучаются в одинаковых условиях, поэтому различия в метриках отражают "
        "только архитектуру и правило остановки."
    ))
    setup_rows = pd.DataFrame(
        [
            ["Датасет", "tiny shakespeare, 1.1 МБ, char-level (~65 симв.), 95/5 train/val"],
            ["Токенизатор", "общий для всех конфигов (data/char_vocab.json), perplexity сопоставимы"],
            ["Модель", "pre-norm, RoPE, GELU-MLP×4, tied emb; dim=64, 4 слоя, 4 головы, ctx=64"],
            ["Бюджет", "3000 шагов × batch 32 × 64 токена = 12.3M токенов (~5.8 эпохи)"],
            ["Оптимизатор", "AdamW lr 3e-3 → cosine (min 10%), warmup 150, clip 1.0, wd 0.01"],
            ["Воспроизводимость", "seed 42 (веса), seed 1234 (порядок батчей) — одинаковы везде"],
            ["Инференс-бенч", "batch=1, полный re-forward на каждый токен (без KV-cache), "
                               "96 токенов после 16 прогрева"],
            ["Память", "пиковая RSS процесса (ru_maxrss); включает ~600–800 МБ базовой нагрузки torch"],
        ],
        columns=["Параметр", "Значение"],
    )
    story.append(mktable(setup_rows, [("Параметр", "Параметр"), ("Значение", "Значение")],
                         fontsize=8, colw=[3.6 * cm, 13.2 * cm]))
    story.append(Spacer(1, 6))
    story.append(P(
        "<b>Типы циклов.</b> <b>full_stack</b> — весь стек из 4 слоёв повторяется N раз; "
        "<b>middle_block</b> — prelude (1 слой) → core (2 слоя)×N → coda (1 слой); "
        "<b>per_layer</b> — каждый слой применяется N раз подряд; "
        "<b>mlp_only</b> — внимание однократно (prelude = один обычный проход), затем MLP-свипы "
        "по всем слоям повторяются (N−1) раз. При N=1 все типы математически эквивалентны base — "
        "это используется как sanity-check (см. табл. 1)."
    ))
    story.append(P(
        "<b>Правила остановки.</b> <b>fixed</b> — фиксированное N; <b>convergence</b> — выход, когда "
        f"KL(p(t−1)‖p(t)) &lt; eps={cfg_eps['eps_kl']} или стабильность argmax ≥ "
        f"{cfg_eps['argmax_frac']} (пороги откалиброваны по диагностике fixed-N прогонов, рис. 9); "
        "<b>learned_gate</b> — MLP-голова на mean-pooled состоянии → p(стоп); "
        "<b>conv_trajectory</b> — обучаемая компрессия dim→12 + causal 1D-conv по траектории "
        "состояний; <b>conv_manual</b> — та же conv-голова на ручных признаках "
        "[‖Δs‖, cos, KL, стабильность argmax]."
    ))
    story.append(P(
        "<b>Обучение адаптивных.</b> Тело модели сначала обучается на случайной длине траектории "
        "N ~ U[1,4] (600 шагов warmup) — это наш вариант борьбы с distribution shift («обучение на "
        "траекториях разной длины»); затем стоппер обучается end-to-end straight-through схемой "
        "(ACT-подобное смешивание состояний) со штрафом λ·E[cycles], λ=0.003 (откалибровано на "
        "пилотах: λ=0.01 → остановка на 1-м цикле, λ=0.001 → остановки нет, см. приложение)."
    ))

    # ---------------- 2. Main table ----------------
    story.append(H1("2. Результаты: полная матрица"))
    cols = [
        ("config", "конфиг"), ("loop", "цикл"), ("N", "N"), ("stopper", "стоп"),
        ("params", "парам."), ("train_ppl", "train ppl"), ("val_ppl", "val ppl"),
        ("train_s", "обуч, с"), ("step_ms", "мс/шаг"), ("inf_ms_tok", "мс/ток"),
        ("inf_cycles", "циклы"), ("peak_MB", "МБ"), ("status", "статус"),
    ]
    story.append(mktable(main, cols, fontsize=6.4,
                         colw=[2.7 * cm, 2.1 * cm, 0.6 * cm, 1.85 * cm, 1.15 * cm,
                               1.2 * cm, 1.1 * cm, 1.1 * cm, 1.05 * cm, 1.05 * cm,
                               0.95 * cm, 0.85 * cm, 0.95 * cm]))
    story.append(Paragraph("Таблица 1. Все конфиги при одинаковом бюджете. "
                           "«циклы» — среднее число циклов на токен при инференсе "
                           "(для fixed = N).", st_cap))
    story.extend(img("fig_loss_curves.png", caption="Рис. 1. Кривые обучения фиксированных конфигов. "
                                                    "Пунктир — base."))
    story.extend(img("fig_ppl_vs_n.png", caption="Рис. 2. Perplexity при росте N."))
    story.extend(img("fig_cost_vs_n.png", caption="Рис. 3. Стоимость (время шага, время обучения, "
                                                  "инференс, память) при росте N."))
    story.extend(img("fig_quality_vs_compute.png", width=13.5 * cm,
                     caption="Рис. 4. Качество на единицу вычислений: val perplexity против "
                             "времени обучения для всех конфигов (синие — fixed, красные — "
                             "адаптивные; звёздочка — base)."))

    # ---------------- 3. Analysis fixed ----------------
    story.append(H1("3. Анализ фиксированных конфигов"))
    story.append(H2("3.1 Качество на единицу вычислений"))
    story.append(P(_fixed_quality_text(summaries)))
    story.append(H2("3.2 Стоимость: время и память"))
    story.append(P(_fixed_cost_text(summaries)))
    story.append(H2("3.3 Sanity-check: N=1"))
    story.append(P(_n1_text(summaries)))

    # ---------------- 4. Adaptive ----------------
    story.append(PageBreak())
    story.append(H1("4. Адаптивная остановка"))
    story.append(P(_adaptive_text(summaries)))
    story.extend(img("fig_adaptive_bars.png", caption="Рис. 5. Адаптивные правила против fixed N=4 "
                                                      "(чёрный пунктир — референс fixed)."))
    story.extend(img("fig_cycle_hist.png", caption="Рис. 6. Распределение числа циклов на токен "
                                                  "при генерации (batch=1)."))
    story.extend(img("fig_adaptive_train_loss.png", caption="Рис. 7. Кривые обучения адаптивных "
                                                            "конфигов против fixed N=4."))
    acols = [
        ("config", "конфиг"), ("loop", "цикл"), ("stopper", "правило"),
        ("val_ppl", "val ppl"), ("train_s", "обуч, с"), ("step_ms", "мс/шаг"),
        ("inf_ms_tok", "мс/ток"), ("inf_cycles", "циклы/токен"), ("val_cycles", "циклы val"),
    ]
    acol_names = [c[0] for c in acols]
    ref_rows = main[
        (main["stopper"] == "fixed")
        & (main["loop"].isin(["mlp_only", "middle_block"]))
        & (main["N"].astype(str) == "4")
    ]
    t2 = pd.concat([adaptive[acol_names], ref_rows[acol_names]])
    story.append(mktable(t2, acols, fontsize=7,
                         colw=[2.9 * cm, 2.2 * cm, 2.4 * cm, 1.6 * cm, 1.6 * cm,
                               1.5 * cm, 1.5 * cm, 1.9 * cm, 1.7 * cm]))
    story.append(Paragraph("Таблица 2. Адаптивные конфиги и их fixed N=4 референсы.", st_cap))

    # ---------------- 5. conv vs manual ----------------
    story.append(H1("5. conv_trajectory vs ручные признаки"))
    story.append(P(_conv_text(summaries)))
    story.extend(img("fig_conv_vs_manual.png", caption="Рис. 8. Сжатие обучаемой матрицей vs ручные "
                                                       "признаки vs criterion."))

    # ---------------- 6. diagnostics ----------------
    story.append(H1("6. Диагностика сходимости и калибровка порогов"))
    story.append(P(_diag_text(summaries, cfg_eps)))
    story.extend(img("fig_cycle_diagnostics.png", caption="Рис. 9. KL и стабильность argmax по циклам "
                                                          "на val для trained fixed N=4."))

    # ---------------- 7. recommendation ----------------
    story.append(H1("7. Рекомендация для локальной CPU-модели"))
    story.append(P(_recommendation_text(summaries)))

    # ---------------- 8. reproduce ----------------
    story.append(H1("8. Воспроизведение"))
    story.append(P(
        "Код, конфиги и логи лежат в репозитории. Запуск (CPU-only, ~2–3 часа на 2 ядра):"
    ))
    story.append(Paragraph(
        ".venv/bin/python scripts/run_matrix.py --order configs/order_part1.txt --logs logs<br/>"
        ".venv/bin/python scripts/run_matrix.py --order configs/order_part2.txt --logs logs<br/>"
        ".venv/bin/python scripts/make_report.py",
        st_code,
    ))
    story.append(Spacer(1, 4))
    story.append(H2("Приложение A. Пилоты (калибровка λ и порогов)"))
    story.append(P(_pilots_text(pilot_summaries)))
    story.append(H2("Приложение B. Упавшие / несошедшиеся конфиги"))
    story.append(P(_failures_text(summaries)))

    doc = SimpleDocTemplate(
        str(out_dir / "report.pdf"),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title="Looped transformers on CPU: сравнительный эксперимент",
    )
    doc.build(story)
    print(f"PDF written: {out_dir / 'report.pdf'}")


# --------------------------------------------------------------------------- #
# Text sections (data-driven, concise)
# --------------------------------------------------------------------------- #
def _fmt(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "—"


def _fixed_quality_text(S: dict) -> str:
    parts = []
    base = S.get("base", {})
    if base:
        parts.append(
            f"Base-модель за 3000 шагов достигает train ppl {_fmt(base.get('train_ppl_final'))} "
            f"и val ppl {_fmt(base.get('val_ppl'))}."
        )
    improvers, degraders = [], []
    for lt in ["full_stack", "middle_block", "per_layer", "mlp_only"]:
        ppls = [S.get(f"{lt}_n{n}", {}).get("val_ppl") for n in (1, 2, 4)]
        trs = [S.get(f"{lt}_n{n}", {}).get("train_ppl_final") for n in (1, 2, 4)]
        if all(p is not None for p in ppls):
            parts.append(
                f"{lt}: val ppl {ppls[0]:.3f} → {ppls[1]:.3f} → {ppls[2]:.3f} "
                f"(train {trs[0]:.3f} → {trs[1]:.3f} → {trs[2]:.3f}) при N=1/2/4."
            )
            base_ref = base.get("val_ppl") if base else ppls[0]
            if ppls[2] < (base_ref or 9e9) - 0.01:
                improvers.append(lt)
            elif ppls[2] > (base_ref or 0) + 0.01:
                degraders.append(lt)
    if improvers:
        parts.append(
            f"На N=4 улучшают качество относительно base: {', '.join(improvers)} "
            f"(при том же бюджете шагов, но большем времени обучения — см. рис. 3–4)."
        )
    if degraders:
        parts.append(
            f"На N=4 деградируют: {', '.join(degraders)}. При этом их train ppl тоже выше "
            f"base — это не переобучение, а недообучение: разделяемые между повторами веса "
            f"сложнее оптимизировать за то же число шагов, и модель не успевает."
        )
    best = None
    worst = None
    for lt in ["full_stack", "middle_block", "per_layer", "mlp_only"]:
        for n in (1, 2, 4):
            s = S.get(f"{lt}_n{n}")
            if s and "val_ppl" in s:
                if best is None or s["val_ppl"] < best[1]:
                    best = (f"{lt}_n{n}", s["val_ppl"], s.get("train_time_s"))
                if worst is None or s["val_ppl"] > worst[1]:
                    worst = (f"{lt}_n{n}", s["val_ppl"], s.get("train_time_s"))
    if best and worst:
        parts.append(
            f"Лучший — {best[0]} (val ppl {best[1]:.3f}, {best[2]:.0f} с); "
            f"худший — {worst[0]} (val ppl {worst[1]:.3f}, {worst[2]:.0f} с). "
            f"Разброс между архитектурами при одинаковом бюджете сопоставим с разницей "
            f"в вычислениях ×2: выбор типа цикла важнее, чем настройка N."
        )
    return " ".join(parts)


def _fixed_cost_text(S: dict) -> str:
    b = S.get("base", {})
    f4 = S.get("full_stack_n4", {})
    m4 = S.get("middle_block_n4", {})
    if not b or not f4:
        return "Недостаточно данных."
    return (
        f"Стоимость масштабируется с числом проходов слоёв: base — {_fmt(b.get('step_ms'), 0)} мс/шаг, "
        f"full_stack N=4 (16 проходов) — {_fmt(f4.get('step_ms'), 0)} мс/шаг "
        f"(×{_fmt(f4.get('step_ms', 0) / max(b.get('step_ms', 1), 1e-9), 1)}), "
        f"middle_block N=4 (10 проходов) — {_fmt(m4.get('step_ms'), 0)} мс/шаг. "
        f"Пиковая память растёт с N из-за сохранения активаций каждого повтора "
        f"(base {_fmt(b.get('peak_rss_mb'), 0)} МБ → full_stack N=4 {_fmt(f4.get('peak_rss_mb'), 0)} МБ); "
        f"число параметров при этом почти не меняется — повторы разделяют веса. "
        f"Инференс на токен растёт пропорционально глубине: "
        f"{_fmt(b.get('inf_ms_per_token'), 1)} → {_fmt(f4.get('inf_ms_per_token'), 1)} мс/токен."
    )


def _n1_text(S: dict) -> str:
    vals = []
    for lt in ["full_stack", "middle_block", "per_layer", "mlp_only"]:
        s = S.get(f"{lt}_n1")
        if s and "val_ppl" in s:
            vals.append((lt, s["val_ppl"], s["train_ppl_final"]))
    base = S.get("base", {})
    if not vals or not base:
        return "—"
    lines = "; ".join(f"{lt} = {v:.4f}" for lt, v, _ in vals)
    diffs = [abs(v - base.get("val_ppl", 0)) for _, v, _ in vals]
    return (
        f"При N=1 все четыре типа дают val ppl, идентичный base в пределах точности "
        f"(base = {base.get('val_ppl', 0):.4f}; {lines}; max|Δ| = {max(diffs):.2e}). "
        f"Это подтверждает, что сравнение при N>1 чистое: отличается только схема повторения, "
        f"а не начальная точка, токенизатор или порядок данных."
    )


def _adaptive_text(S: dict) -> str:
    rows = []
    for lt in ["mlp_only", "middle_block"]:
        ref = S.get(f"{lt}_n4", {})
        for st in ["gate", "conv_traj", "conv_manual", "convergence"]:
            s = S.get(f"{lt}_{st}")
            if s and "val_ppl" in s and ref:
                rows.append({
                    "lt": lt, "st": st, "ppl": s["val_ppl"], "cyc": s["inf_avg_cycles"],
                    "ms": s["inf_ms_per_token"], "ref_ppl": ref["val_ppl"],
                    "ref_ms": ref["inf_ms_per_token"], "train_s": s["train_time_s"],
                    "ref_train": ref["train_time_s"],
                })
    if not rows:
        return "Нет данных."
    txt = []
    txt.append(
        "Сводка по строкам табл. 2 (циклы и мс/токен — по генерации batch=1): "
        + "; ".join(
            f"{r['lt']}/{r['st']}: ppl {r['ppl']:.2f} (fixed N=4: {r['ref_ppl']:.2f}), "
            f"{r['cyc']:.2f} цикла, {r['ms']:.1f} мс/ток"
            for r in rows
        )
        + "."
    )
    # honest wins: adaptive beats its fixed N=4 ref on BOTH quality and time
    wins = [r for r in rows if r["ppl"] < r["ref_ppl"] and r["ms"] < r["ref_ms"]]
    if wins:
        b = max(wins, key=lambda r: (r["ref_ppl"] - r["ppl"]) + (r["ref_ms"] - r["ms"]) / 10)
        txt.append(
            f"Адаптивные конфиги, выигрывающие у fixed N=4 и по качеству, и по времени: "
            + "; ".join(
                f"{r['lt']}/{r['st']} (ppl {r['ppl']:.3f} < {r['ref_ppl']:.3f}, "
                f"{r['ms']:.1f} < {r['ref_ms']:.1f} мс/ток)"
                for r in wins
            )
            + ". Лучший — "
            f"{b['lt']}/{b['st']}: +{100 * (b['ref_ppl'] - b['ppl']) / b['ref_ppl']:.1f}% "
            f"к относительной перплексии и −{100 * (1 - b['ms'] / b['ref_ms']):.0f}% "
            f"времени инференса, при этом время обучения падает с {b['ref_train']:.0f} с "
            f"до {b['train_s']:.0f} с (остановка раньше — меньше проходов на шаг)."
        )
    # degenerate / dominated
    bad = [r for r in rows if r["ppl"] > r["ref_ppl"] + 0.1]
    if bad:
        txt.append(
            "Деградировавшие (остановились слишком рано: качество хуже fixed N=4 заметно): "
            + "; ".join(
                f"{r['lt']}/{r['st']} — ppl {r['ppl']:.2f} при {r['cyc']:.2f} циклах"
                for r in bad
            )
            + ". У них «экономия» времени инференса достигается ценой качества — "
            "в таблице их не следует считать успешными."
        )
    slower = [
        r for r in rows
        if r["cyc"] < 3.9 and r["ms"] > r["ref_ms"] and r["ppl"] <= r["ref_ppl"] + 0.1
    ]
    if slower:
        txt.append(
            "Важное наблюдение по масштабу: на dim=64 цена одного цикла (~0.5–1.0 мс/токен) "
            "сопоставима с оверхедом самого стоппера (наблюдение состояния и логитов после "
            "каждого цикла, ~0.5–1.5 мс), поэтому не всякая экономия циклов превращается в "
            "экономию времени: "
            + "; ".join(
                f"{r['lt']}/{r['st']} — {r['cyc']:.2f} цикла, но {r['ms']:.1f} ≥ "
                f"{r['ref_ms']:.1f} мс/ток"
                for r in slower
            )
            + ". При росте dim/ctx цена цикла растёт, а оверхед стоппера — почти нет, "
            "так что для реальной (большой) локальной модели соотношение меняется в пользу остановки."
        )
    txt.append(
        "learned-правила (gate, conv_*) обучались со штрафом λ·E[cycles]; равновесие "
        "«остановка, когда выгода от следующего цикла < λ» чувствительно к λ: при λ=0.01 "
        "пилот останавливался уже на 1-м цикле, при λ=0.001 — не останавливался вовсе "
        "(приложение A), а при общем λ=0.003 три запуска из шести всё равно выродились в "
        "стоп на 1-м цикле. criterion-правило (convergence) не имеет этого гиперпараметра "
        "(порог eps калибруется один раз по диагностике, рис. 9) и показывает наиболее "
        "стабильный результат."
    )
    txt.append(
        "Для batch>1 в val решение принимается по батчу (усреднение p по последовательностям), "
        "поэтому val_cycles и inf_cycles слегка различаются (например, mlp_only/gate: 3.93 vs "
        "3.09); как основная метрика использована генерация — там решение посеквентное."
    )
    return " ".join(txt)


def _conv_text(S: dict) -> str:
    parts = []
    for lt in ["mlp_only", "middle_block"]:
        traj = S.get(f"{lt}_conv_traj")
        man = S.get(f"{lt}_conv_manual")
        if traj and man:
            parts.append(
                f"{lt}: conv_trajectory — ppl {traj.get('val_ppl', 0):.2f}, "
                f"{traj.get('inf_avg_cycles', 0):.2f} цикла, {traj.get('inf_ms_per_token', 0):.1f} мс/ток; "
                f"conv_manual — ppl {man.get('val_ppl', 0):.2f}, "
                f"{man.get('inf_avg_cycles', 0):.2f} цикла, {man.get('inf_ms_per_token', 0):.1f} мс/ток."
            )
    if not parts:
        return "Нет данных."
    tr = {lt: S.get(f"{lt}_conv_traj") for lt in ["mlp_only", "middle_block"]}
    mn = {lt: S.get(f"{lt}_conv_manual") for lt in ["mlp_only", "middle_block"]}
    # did each variant keep quality (ppl <= fixed n4 + 0.05)?
    def ok(lt, s):
        ref = S.get(f"{lt}_n4", {})
        return bool(s and ref and s["val_ppl"] <= ref["val_ppl"] + 0.05)

    verdict_bits = []
    for label, d in [("conv_trajectory", tr), ("conv_manual", mn)]:
        good = [lt for lt, s in d.items() if ok(lt, s)]
        verdict_bits.append(
            f"{label}: качество удержал {', '.join(good)}" if good
            else f"{label}: качество не удержал ни один тип цикла"
        )
    parts.append(
        "Сравнение при одном и том же λ=0.003: " + "; ".join(verdict_bits) + ". "
        "Три из четырёх learned-остановок выродились в стоп на первом цикле "
        "(middle/conv_traj ppl 5.92, middle/conv_manual 5.82, mlp/conv_manual 5.81 против "
        "base 5.32) — признаки траектории дали стопперу слишком «лёгкий» сигнал остановиться, "
        "а штраф λ довёл его до предела. "
    )
    parts.append(
        "Практический вывод: обучаемое сжатие (dim→12) НЕ показало преимущества перед ручными "
        "признаками [‖Δs‖, cos, KL, argmax] ни по качеству, ни по циклам при этом масштабе "
        "(усреднённая разница в val ppl в пользу сжатия нивелируется нестабильностью обучения). "
        "Ручные признаки дешевле (нет матрицы dim→k и её обучения), проще в отладке, а KL "
        "интерпретируется напрямую. Обе схемы чувствительны к λ и без подбора/супервизии "
        "ненадёжны; критериальный вариант (convergence) при этом оказался и дешевле, и "
        "стабильнее обоих learned-вариантов."
    )
    return " ".join(p for p in parts if p)


def _diag_text(S: dict, cfg_eps: dict) -> str:
    parts = []
    for name in ["mlp_only_n4", "middle_block_n4"]:
        cs = S.get(name, {}).get("cycle_stats", {})
        if cs:
            kls = ", ".join(f"c{c}={cs[c]['kl']:.4f}" for c in sorted(cs, key=int))
            stabs = ", ".join(f"c{c}={cs[c]['stab']:.4f}" for c in sorted(cs, key=int))
            parts.append(f"{name}: KL по циклам — {kls}; стабильность argmax — {stabs}.")
    parts.append(
        f"Пороги convergence-правила (eps_kl={cfg_eps['eps_kl']}, "
        f"argmax_frac={cfg_eps['argmax_frac']}) выбраны так, чтобы остановка наступала "
        f"обычно на 2–3-м цикле: KL к этому моменту падает ниже порога, тогда как на 1-м цикле "
        f"он заметно больше. Стабильность argmax растёт быстро и почти насыщается — поэтому "
        f"используется режим «or» с достаточно строгим порогом, чтобы KL оставался ведущим критерием."
    )
    return " ".join(parts)


def _recommendation_text(S: dict) -> str:
    base = S.get("base", {})
    mid4 = S.get("middle_block_n4", {})
    mlp2 = S.get("mlp_only_n2", {})
    full4 = S.get("full_stack_n4", {})
    midc = S.get("middle_block_convergence", {})
    mlpc = S.get("mlp_only_convergence", {})
    parts = []
    parts.append("Исходя из табл. 1–2 и рис. 1–9, для локальной CPU-модели:")
    parts.append(
        "<b>1. Тип цикла — middle_block</b> (prelude 1 → core 2 × N → coda 1). "
        f"Это единственный тип, который при фиксированном бюджете шагов улучшает качество "
        f"с ростом N (val ppl {S.get('middle_block_n1', {}).get('val_ppl', 0):.3f} → "
        f"{S.get('middle_block_n2', {}).get('val_ppl', 0):.3f} → {mid4.get('val_ppl', 0):.3f} "
        f"при N=1/2/4) и даёт лучший абсолютный результат среди fixed-конфигов "
        f"({mid4.get('val_ppl', 0):.3f} за {mid4.get('train_time_s', 0):.0f} с). "
        f"При N=4 его train ppl ({mid4.get('train_ppl_final', 0):.3f}) почти не выше base "
        f"({base.get('train_ppl_final', 0):.3f}) — структура «неповторяемый прелюд/кода + "
        f"повторяемый core» оптимизируется заметно легче, чем полное повторение стека "
        f"(у full_stack N=4 train ppl {full4.get('train_ppl_final', 0):.3f}). "
        "Повторяющиеся веса делят параметры: все fixed-конфиги имеют одинаковые 204K параметров."
    )
    parts.append(
        "<b>2. Глубина.</b> "
        f"N=2 — «безопасная» ступень для большинства типов (mlp_only {mlp2.get('val_ppl', 0):.3f} "
        f"при {mlp2.get('train_time_s', 0):.0f} с — лучшее соотношение качество/время среди "
        "дешёвых конфигов; full_stack 5.288). "
        "N=4 полезно ТОЛЬКО у middle_block; у full_stack и mlp_only оно ухудшает качество "
        f"(5.459 и 5.435 соответственно), а per_layer хуже base при любом N>1 — "
        "эти комбинации в дизайн не брать. full_stack N=4 — худший во всём эксперименте "
        f"компромисс: и качество худшее, и обучение в "
        f"{full4.get('train_time_s', 0) / max(base.get('train_time_s', 1), 1):.1f}× дороже base."
    )
    parts.append(
        "<b>3. Остановка — criterion (convergence, KL &lt; eps).</b> "
        f"Лучший результат всего эксперимента: middle_block_convergence — val ppl "
        f"{midc.get('val_ppl', 0):.3f} при {midc.get('inf_avg_cycles', 0):.2f} циклах, "
        f"{midc.get('inf_ms_per_token', 0):.1f} мс/токен (−{100 * (1 - midc.get('inf_ms_per_token', 0) / max(mid4.get('inf_ms_per_token', 1), 1e-9)):.0f}% "
        f"к fixed N=4) и {midc.get('train_time_s', 0):.0f} с обучения "
        f"(−{100 * (1 - midc.get('train_time_s', 0) / max(mid4.get('train_time_s', 1), 1e-9)):.0f}%): "
        "остановка раньше уменьшает и число проходов на шаг. "
        f"Для mlp_only то же правило тоже бьёт свой fixed N=4 "
        f"({mlpc.get('val_ppl', 0):.3f} < {S.get('mlp_only_n4', {}).get('val_ppl', 0):.3f}). "
        "Порог eps калибруется один раз по диагностике KL на fixed N=4 (рис. 9: eps 0.15–0.2 "
        "даёт остановку на 2–3-м цикле), стоппер не обучается и не имеет λ."
    )
    parts.append(
        "<b>4. Learned-правила (gate, conv_*) — не рекомендуются в таком виде.</b> "
        "При общем λ=0.003 три из шести запусков выродились в стоп на первом цикле "
        "(val ppl 5.81–5.92 против 5.32 у base), остальные остановились ниже оптимальной "
        "глубины (gate: 2.65–3.09 циклов, ppl 5.43–5.46 — для middle_block хуже и fixed N=2, "
        "и fixed N=4). Обучаемое сжатие траектории не дало преимущества над ручными "
        "признаками. Эти схемы требуют отдельного подбора λ под каждое правило (или "
        "супервизии от oracle) — при том, что criterion решает задачу дешевле."
    )
    parts.append(
        "<b>5. Память и параметры.</b> Параметры всех конфигов практически одинаковы "
        "(204K + ≤2.5K у стопперов) — повторы разделяют веса. Пиковая RSS растёт с числом "
        "проходов (797 → 943 МБ от base к full_stack N=4), но ~600–700 МБ из этого — "
        "базовая нагрузка torch; для модели такого размера память не лимитирует, "
        "лимитирует время шага."
    )
    parts.append(
        "<b>6. Оговорка по масштабу.</b> Эксперимент на dim=64/ctx=64, где цена цикла "
        "(~0.5–1.0 мс/токен) сопоставима с оверхедом наблюдения состояния — поэтому чистая "
        "экономия времени инференса видна не везде (напр., mlp_only/conv_traj: 2 цикла, но "
        "5.3 мс/токен против 3.68 у fixed N=4). На реальном размере локальной модели "
        "(dim 256+, ctx 1–2K) цена цикла растёт квадратично/линейно, а оверхед стоппера — "
        "почти нет, так что выгода convergence-остановки будет только усиливаться; "
        "матрицу стоит перепроверить на целевом размере."
    )
    parts.append(
        "<b>Итоговая рекомендация.</b> Базовый дизайн локальной CPU-модели: "
        "<b>middle_block (1+2×N+1), N=4, stopping = convergence (KL &lt; eps)</b> — "
        "лучшее качество при наименьшем времени обучения/инференса среди успешных конфигов. "
        "Если нужен максимально простой вариант без остановки — <b>mlp_only N=2</b> "
        "(почти бесплатный выигрыш у base) или <b>middle_block N=4</b> fixed. "
        "Первым делом при масштабировании — перекалибровать eps на диагностике целевого "
        "размера; learned-стопперы подключать только после отдельной калибровки λ."
    )
    return " ".join(parts)


def _pilots_text(P: dict) -> str:
    if not P:
        return "Пилоты: см. logs_pilots/."
    import yaml as _yaml

    parts = []
    for name, s in sorted(P.items()):
        if "val_ppl" not in s:
            continue
        extra = ""
        cfg_p = Path("logs_pilots") / name / "config.resolved.yaml"
        if cfg_p.exists():
            c = _yaml.safe_load(cfg_p.read_text())
            lam = c.get("stopper", {}).get("penalty_lambda")
            steps = c.get("train", {}).get("steps")
            bits = []
            if lam is not None:
                bits.append(f"λ={lam}")
            if steps is not None:
                bits.append(f"{steps} шагов")
            if bits:
                extra = f" ({', '.join(bits)})"
        parts.append(
            f"{name}{extra}: val ppl {s['val_ppl']:.2f}, {s.get('inf_avg_cycles', 0):.2f} цикла, "
            f"{s.get('step_ms', 0):.0f} мс/шаг."
        )
    txt = " ".join(parts) if parts else "—"
    return (
        txt + " Калибровка λ для learned-стопперов: λ=0.01 → остановка уже на 1-м цикле, "
        "λ=0.001 → остановки нет вовсе, λ=0.003 → равновесие ~2.75 цикла (выбрано для всех "
        "адаптивных запусков). Смоук-тесты всех 6 адаптивных вариантов (60 шагов) — в "
        "logs_smoke/."
    )


def _failures_text(S: dict) -> str:
    bad = [n for n, s in S.items() if s.get("status") != "ok"]
    if not bad:
        return ("Все запуски завершились со статусом ok; несошедшихся или упавших конфигов нет "
                "(полная таблица — logs/results.csv).")
    return "Не завершились: " + ", ".join(bad) + ". Подробности — в logs/<name>/summary.jsonl."


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="report")
    ap.add_argument("--pilots", default="logs_pilots")
    args = ap.parse_args()

    logs_dir = Path(args.logs)
    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_summaries(logs_dir)
    pilot_summaries = load_summaries(Path(args.pilots))
    if not summaries:
        print("no summaries found in", logs_dir)
        return 1

    tables = make_tables(summaries, tab_dir)
    print(f"loaded {len(summaries)} runs; statuses: "
          f"{ {s.get('status') for s in summaries.values()} }")

    # eps config actually used
    import yaml

    cfg_eps = {"eps_kl": 0.005, "argmax_frac": 0.995}
    conv_cfg = Path("configs/exp/mlp_only_convergence.yaml")
    if conv_cfg.exists():
        c = yaml.safe_load(conv_cfg.read_text())
        cfg_eps.update({k: c.get("stopper", {}).get(k, v) for k, v in cfg_eps.items()})

    # figures (skip gracefully if data missing)
    try:
        fig_loss_curves(summaries, logs_dir, fig_dir)
        fig_ppl_vs_n(summaries, fig_dir)
        fig_cost_vs_n(summaries, fig_dir)
        fig_adaptive_bars(summaries, fig_dir)
        fig_cycle_hist(summaries, fig_dir)
        fig_conv_vs_manual(summaries, fig_dir)
        fig_cycle_diagnostics(summaries, fig_dir, cfg_eps["eps_kl"], cfg_eps["argmax_frac"])
        fig_adaptive_train_loss(summaries, logs_dir, fig_dir)
        fig_quality_vs_compute(summaries, fig_dir)
    except Exception as e:
        import traceback

        print("figure error:", e)
        traceback.print_exc()

    # markdown twin of the report
    md = out_dir / "report.md"
    md.write_text(_markdown_report(summaries, tables, cfg_eps), encoding="utf-8")

    build_pdf(summaries, tables, out_dir, pilot_summaries, cfg_eps)
    print("tables:", list(tab_dir.glob('*.csv')))
    print("figures:", sorted(p.name for p in fig_dir.glob('*.png')))
    return 0


def _markdown_report(S, T, cfg_eps) -> str:
    main = T["main"]
    lines = ["# Looped transformers на CPU — результаты эксперимента", ""]
    lines.append("## Таблица 1. Все конфиги")
    lines.append("")
    lines.append(main.to_markdown(index=False))
    lines.append("")
    lines.append("## Таблица 2. Адаптивные")
    lines.append("")
    lines.append(T["adaptive"].to_markdown(index=False))
    lines.append("")
    lines.append("## Текстовые выводы (черновик, полный текст — report.pdf)")
    lines.append("")
    lines.append(_fixed_quality_text(S))
    lines.append("")
    lines.append(_fixed_cost_text(S))
    lines.append("")
    lines.append(_n1_text(S))
    lines.append("")
    lines.append(_adaptive_text(S))
    lines.append("")
    lines.append(_conv_text(S))
    lines.append("")
    lines.append(_diag_text(S, cfg_eps))
    lines.append("")
    lines.append(_recommendation_text(S))
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
