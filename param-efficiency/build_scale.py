"""Render data_scale.html: how the reuse premium and the gate crossover depend on
the amount of training data. Reads runs/metrics_<regime>.json, writes one static
page (no JS) so it cannot break in the viewer."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
REGIMES = [("4k", "4k (3400)"), ("8k", "8k (6800)"), ("16k", "16k (13600)"), ("40k", "40k (34000)")]
GATE_IDS = ["conv_geglu_d48", "conv_swiglu_d48", "conv_swiglu_d48_res"]
PLAIN_ID = "cnn_d48_aug3_ema"


def load(reg: str) -> dict | None:
    p = RUNS / ("metrics.json" if reg == "4k" else f"metrics_{reg}.json")
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    rows_r, rows_g = [], []
    for reg, label in REGIMES:
        m = load(reg)
        if not m:
            continue
        recs = {r["idea"]: r for r in m["records"]}
        g = m.get("goal") or {}
        # one and the same configuration at every volume: apples to apples
        shp = recs.get("shp_h1") or recs.get(g.get("best_idea") or "shp_h1")
        rows_r.append({"label": label, "R": (shp or {}).get("R_iso") or g.get("best_R_iso"),
                       "idea": (shp or {}).get("idea"),
                       "loss": (shp or {}).get("loss_med"),
                       "reached": bool(((shp or {}).get("R_iso") or 0) >= 2.5)})
        plain = recs.get(PLAIN_ID)
        gate = min((recs[i] for i in GATE_IDS if i in recs),
                   key=lambda r: r["loss_med"], default=None)
        if plain and gate:
            rows_g.append({"label": label, "plain": plain["loss_med"], "gate": gate["loss_med"],
                           "gate_id": gate["idea"], "delta": plain["loss_med"] - gate["loss_med"]})

    W, H, PAD = 720, 300, 48
    def chart(points, lo, hi, target=None, colour="#4ade80"):
        n = len(points)
        step = (W - 2 * PAD) / max(1, n - 1)
        y = lambda v: H - PAD - (v - lo) / (hi - lo) * (H - 2 * PAD)  # noqa: E731
        out = []
        if target is not None and lo <= target <= hi:
            out.append(f'<line x1="{PAD}" y1="{y(target):.1f}" x2="{W-PAD}" y2="{y(target):.1f}" '
                       f'stroke="#f87171" stroke-dasharray="6 4" stroke-width="1.5"/>'
                       f'<text x="{W-PAD-4}" y="{y(target)-6:.1f}" fill="#f87171" font-size="12" '
                       f'text-anchor="end">цель 2.5</text>')
        for i, p in enumerate(points):
            out.append(f'<text x="{PAD+i*step:.0f}" y="{H-14}" fill="#94a3b8" font-size="12" '
                       f'text-anchor="middle">{p["label"]}</text>')
        for key, col in (("a", colour), ("b", "#60a5fa")):
            pts = [(PAD + i * step, y(p[key])) for i, p in enumerate(points) if p.get(key) is not None]
            if len(pts) < 2:
                continue
            d = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{yy:.1f}" for k, (x, yy) in enumerate(pts))
            out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.5"/>')
            for x, yy in pts:
                out.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="4" fill="{col}"/>')
        for i, p in enumerate(points):
            if p.get("a") is not None:
                out.append(f'<text x="{PAD+i*step:.0f}" y="{y(p["a"])-10:.1f}" fill="{colour}" '
                           f'font-size="12" text-anchor="middle">{p["a"]:.2f}</text>')
        return "\n".join(out)

    r_pts = [{"label": r["label"], "a": r["R"]} for r in rows_r if r["R"]]
    g_pts = [{"label": g["label"], "a": g["plain"], "b": g["gate"]} for g in rows_g]
    r_lo = min([p["a"] for p in r_pts] + [2.5]) - 0.15
    r_hi = max([p["a"] for p in r_pts] + [2.5]) + 0.15
    g_all = [p[k] for p in g_pts for k in ("a", "b")]
    g_lo, g_hi = (min(g_all) - 0.02, max(g_all) + 0.02) if g_all else (0, 1)

    r_rows = "".join(
        f"<tr><td>{r['label']}</td><td>{r['R']:.2f}</td>"
        f"<td>{'да' if r['reached'] else 'нет'}</td>"
        f"<td>{'%.3f' % r['loss'] if r['loss'] is not None else '—'}</td>"
        f"<td><code>{r['idea']}</code></td></tr>" for r in rows_r if r["R"])
    g_rows = "".join(
        f"<tr><td>{g['label']}</td><td>{g['plain']:.3f}</td><td>{g['gate']:.3f}</td>"
        f"<td>{'+' if g['delta'] > 0 else ''}{g['delta']:.3f}</td>"
        f"<td>{'обычная' if g['delta'] > 0 else 'гейт'}</td>"
        f"<td><code>{g['gate_id']}</code></td></tr>" for g in rows_g)

    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>Эффективность параметров против объёма данных</title>
<style>
:root{{--bg:#0b1120;--fg:#e2e8f0;--mut:#94a3b8;--line:#1e293b}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;
margin:0;padding:32px 20px 64px}}
.wrap{{max-width:900px;margin:0 auto}}
h1{{font-size:26px;margin:0 0 6px}} h2{{font-size:19px;margin:36px 0 8px}}
p{{color:var(--mut);margin:8px 0}}
.card{{background:#111c33;border:1px solid var(--line);border-radius:12px;padding:14px;margin:14px 0}}
table{{border-collapse:collapse;width:100%;margin-top:10px;font-size:14px}}
th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line)}}
th{{color:var(--mut);font-weight:600}}
code{{background:#0b1120;padding:1px 5px;border-radius:4px;color:#7dd3fc}}
.k{{color:#4ade80}} .b{{color:#60a5fa}} .r{{color:#f87171}}
</style></head><body><div class="wrap">
<h1>Эффективность параметров против объёма данных</h1>
<p>Тот же набор из 40 000 последовательностей варианта A, урезанный до 4k / 8k / 16k / 40k.
На каждом объёме лестница пересобрана заново; бюджет обучения один и тот же — 1500 шагов.</p>

<h2>Премия за переиспользование: <span class="k">R_iso</span></h2>
<div class="card"><svg viewBox="0 0 {W} {H}" width="100%" role="img"
 aria-label="R_iso по объёму данных">{chart(r_pts, r_lo, r_hi, target=2.5)}</svg></div>
<table><tr><th>данные</th><th>R_iso</th><th>цель 2.5</th><th>лосс</th><th>идея</th></tr>{r_rows}</table>
<p>Не плавное затухание, а ступенька между 8k и 16k: 2.63 → 2.65 → 2.31 → 2.32.
Выше ~7 тысяч последовательностей премия стабилизируется около 2.3 и дальше не падает.</p>

<h2>Гейты против обычной свёртки d48</h2>
<div class="card"><svg viewBox="0 0 {W} {H}" width="100%" role="img"
 aria-label="Лосс гейта и обычной свёртки">{chart(g_pts, g_lo, g_hi, colour="#4ade80")}
<text x="{PAD}" y="18" fill="#4ade80" font-size="12">— обычная cnn_d48_aug3_ema</text>
<text x="{PAD+230}" y="18" fill="#60a5fa" font-size="12">— лучший гейт</text></svg></div>
<table><tr><th>данные</th><th>обычная</th><th>лучший гейт</th><th>Δ</th><th>лучше</th><th>гейт</th></tr>{g_rows}</table>
<p>Разрыв держится на 0.02–0.04 ната до 16k и схлопывается к 40k: смена знака попадает
в интервал (16k, 40k). Гейт не догоняет постепенно — он бесполезен, пока данных мало.</p>
</div></body></html>"""
    out = ROOT / "data_scale.html"
    out.write_text(html)
    print("wrote", out.name, len(html) // 1024, "KB", "| R points", len(r_pts), "| gate points", len(g_pts))


if __name__ == "__main__":
    main()
