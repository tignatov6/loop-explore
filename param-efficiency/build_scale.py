"""data_scale.html: the reuse premium and the gate question as a function of data,
with the noise band made explicit. Reads runs/metrics_*.json; static page, no JS."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
REGIMES = [("4k", "3.4k tr", "metrics.json"), ("8k", "6.8k tr", "metrics_8k.json"),
           ("16k", "13.6k tr", "metrics_16k.json"), ("40k", "34k tr", "metrics_40k.json")]
GATES = ["conv_geglu_d48", "conv_swiglu_d48", "conv_swiglu_d48_res"]
PLAIN = "cnn_d48_aug3_ema"
CHAMPION = "shp_h1"


def load(fn: str) -> dict | None:
    p = RUNS / fn
    return json.loads(p.read_text()) if p.exists() else None


def se(a: dict, b: dict) -> float:
    return math.sqrt(a["loss_std_seed"] ** 2 / len(a["runs"]) + b["loss_std_seed"] ** 2 / len(b["runs"]))


def main() -> None:
    r_pts, g_pts, r_rows, g_rows = [], [], [], []
    for reg, label, fn in REGIMES:
        m = load(fn)
        if not m:
            continue
        recs = {r["idea"]: r for r in m["records"]}
        s = recs.get(CHAMPION)
        if s and s.get("R_iso"):
            ci = s.get("R_iso_ci") or s.get("R_ci") or [None, None]
            r_pts.append({"label": label, "a": s["R_iso"], "lo": ci[0], "hi": ci[1]})
            r_rows.append({"label": label, "R": s["R_iso"], "ci": ci, "loss": s["loss_med"],
                           "sd": s["loss_std_seed"], "n": len(s["runs"]),
                           "reached": s["R_iso"] >= 2.5,
                           "ci_has": ci[0] is not None and ci[0] <= 2.5 <= ci[1]})
        p = recs.get(PLAIN)
        gates = [(n, recs[n]) for n in GATES if n in recs]
        if p and gates:
            gn, g = min(gates, key=lambda kv: kv[1]["loss_med"])
            d, e = p["loss_med"] - g["loss_med"], se(p, g)
            g_pts.append({"label": label, "a": p["loss_med"], "b": g["loss_med"], "ea": p["loss_std_seed"],
                          "eb": g["loss_std_seed"]})
            g_rows.append({"label": label, "plain": p["loss_med"], "gate": g["loss_med"], "d": d, "se": e,
                           "gate_id": gn, "verdict": "в шуме" if abs(d) < 2 * e else
                           ("хуже гейта" if d < 0 else "хуже обычной"),
                           "plain_sd": p["loss_std_seed"], "gate_sd": g["loss_std_seed"]})

    W, H, PAD = 760, 320, 52

    def yfn(lo, hi):
        return lambda v: H - PAD - (v - lo) / (hi - lo) * (H - 2 * PAD)

    def axes(points, lo, hi, target=None):
        y = yfn(lo, hi)
        out = []
        step = (W - 2 * PAD) / max(1, len(points) - 1)
        if target is not None and lo <= target <= hi:
            out.append(f'<line x1="{PAD}" y1="{y(target):.1f}" x2="{W-PAD}" y2="{y(target):.1f}" '
                       f'stroke="#f87171" stroke-dasharray="6 4" stroke-width="1.5"/>')
            out.append(f'<text x="{W-PAD-4}" y="{y(target)-6:.1f}" fill="#f87171" font-size="12" '
                       f'text-anchor="end">цель 2.5</text>')
        for i, p in enumerate(points):
            out.append(f'<text x="{PAD+i*step:.0f}" y="{H-16}" fill="#94a3b8" font-size="12" '
                       f'text-anchor="middle">{p["label"]}</text>')
        return out, y, step

    def line(pts, col):
        if len(pts) < 2:
            return []
        d = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{yy:.1f}" for k, (x, yy) in enumerate(pts))
        return [f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.5"/>']

    lo = min([p["lo"] for p in r_pts if p["lo"]] + [2.5]) - 0.1
    hi = max([p["hi"] for p in r_pts if p["hi"]] + [2.5]) + 0.1
    ax, y, step = axes(r_pts, lo, hi, 2.5)
    els = list(ax)
    els += line([(PAD + i * step, y(p["a"])) for i, p in enumerate(r_pts)], "#4ade80")
    for i, p in enumerate(r_pts):
        x = PAD + i * step
        els.append(f'<line x1="{x:.1f}" y1="{y(p["lo"]):.1f}" x2="{x:.1f}" y2="{y(p["hi"]):.1f}" '
                   f'stroke="#4ade80" stroke-width="1.5" opacity="0.55"/>')
        els.append(f'<line x1="{x-6:.1f}" y1="{y(p["lo"]):.1f}" x2="{x+6:.1f}" y2="{y(p["lo"]):.1f}" '
                   f'stroke="#4ade80" stroke-width="1.5" opacity="0.55"/>')
        els.append(f'<line x1="{x-6:.1f}" y1="{y(p["hi"]):.1f}" x2="{x+6:.1f}" y2="{y(p["hi"]):.1f}" '
                   f'stroke="#4ade80" stroke-width="1.5" opacity="0.55"/>')
        els.append(f'<circle cx="{x:.1f}" cy="{y(p["a"]):.1f}" r="4" fill="#4ade80"/>')
        els.append(f'<text x="{x:.0f}" y="{y(p["a"])-10:.1f}" fill="#4ade80" font-size="12" '
                   f'text-anchor="middle">{p["a"]:.2f}</text>')
    r_svg = "\n".join(els)

    if g_pts:
        allv = [v for p in g_pts for v in (p["a"], p["b"])]
        glo, ghi = min(allv) - 0.03, max(allv) + 0.03
        ax, gy, step = axes(g_pts, glo, ghi)
        els = list(ax)
        els.append(f'<text x="{PAD}" y="18" fill="#4ade80" font-size="12">— обычная cnn_d48_aug3_ema</text>')
        els.append(f'<text x="{PAD+250}" y="18" fill="#60a5fa" font-size="12">— лучший гейт</text>')
        els += line([(PAD + i * step, gy(p["a"])) for i, p in enumerate(g_pts)], "#4ade80")
        els += line([(PAD + i * step, gy(p["b"])) for i, p in enumerate(g_pts)], "#60a5fa")
        for i, p in enumerate(g_pts):
            x = PAD + i * step
            for k, col in (("a", "#4ade80"), ("b", "#60a5fa")):
                sd = p["e" + k]
                els.append(f'<line x1="{x:.1f}" y1="{gy(p[k]-sd):.1f}" x2="{x:.1f}" y2="{gy(p[k]+sd):.1f}" '
                           f'stroke="{col}" stroke-width="1.2" opacity="0.5"/>')
                els.append(f'<circle cx="{x:.1f}" cy="{gy(p[k]):.1f}" r="3.5" fill="{col}"/>')
        g_svg = "\n".join(els)
    else:
        g_svg = ""

    r_rows_html = "".join(
        f"<tr><td>{r['label']}</td><td><b>{r['R']:.2f}</b></td>"
        f"<td>[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]</td><td>{r['loss']:.3f}</td>"
        f"<td>{r['sd']:.3f}</td><td>{r['n']}</td>"
        f"<td>{'цель внутри CI' if r['ci_has'] else 'цель вне CI'}</td></tr>" for r in r_rows)
    g_rows_html = "".join(
        f"<tr><td>{g['label']}</td><td>{g['plain']:.3f} ± {g['plain_sd']:.3f}</td>"
        f"<td>{g['gate']:.3f} ± {g['gate_sd']:.3f}</td><td>{g['d']:+.3f}</td>"
        f"<td>{2*g['se']:.3f}</td><td>{g['verdict']}</td>"
        f"<td><code>{g['gate_id'].replace('conv_','')}</code></td></tr>" for g in g_rows)

    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>Эффективность параметров против объёма данных</title>
<style>
:root{{--bg:#0b1120;--fg:#e2e8f0;--mut:#94a3b8;--line:#1e293b}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;
margin:0;padding:32px 20px 64px}}
.wrap{{max-width:920px;margin:0 auto}}
h1{{font-size:26px;margin:0 0 6px}} h2{{font-size:19px;margin:36px 0 8px}}
p{{color:var(--mut);margin:8px 0}} b{{color:var(--fg)}}
.card{{background:#111c33;border:1px solid var(--line);border-radius:12px;padding:14px;margin:14px 0}}
table{{border-collapse:collapse;width:100%;margin-top:10px;font-size:14px}}
th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line)}}
th{{color:var(--mut);font-weight:600}}
code{{background:#0b1120;padding:1px 5px;border-radius:4px;color:#7dd3fc}}
.warn{{border-left:3px solid #f87171;padding-left:12px;color:#fca5a5}}
</style></head><body><div class="wrap">
<h1>Эффективность параметров против объёма данных</h1>
<p>Один и тот же набор из 40 000 последовательностей, урезанный до 4k / 8k / 16k / 40k.
На каждом объёме лестница пересобрана заново, бюджет обучения фиксирован (1500 шагов),
на каждую точку — 6 сидов. Усики на графиках — 95 % интервал по сидам.</p>

<h2>Премия за переиспользование: <span style="color:#4ade80">R_iso</span></h2>
<div class="card"><svg viewBox="0 0 {W} {H}" width="100%" role="img"
 aria-label="R_iso по объёму данных">{r_svg}</svg></div>
<table><tr><th>данные</th><th>R_iso</th><th>95 % CI</th><th>лосс</th><th>sd</th><th>n</th><th>цель 2.5</th></tr>{r_rows_html}</table>
<p>Премия велика на всех объёмах: <b>2.0–2.7</b>, то есть +100…+170 % параметров на тот же лосс.
Но зависимость от объёма данных <b>не разрешается</b>: полуширина интервала 0.58–0.77,
а различия между объёмами 0.03–0.72 — одного порядка. Цель 2.5 попадает внутрь CI на всех
четырёх объёмах, поэтому «достигнута/не достигнута» при таком числе сидов сказать нельзя.</p>
<p class="warn">Поправка: на 3 сидах здесь выходила «ступенька» 2.63 → 2.65 → 2.31 → 2.32.
На 6 сидах она не воспроизводится — это был шум выборки сидов, а не эффект данных.</p>

<h2>Гейты против обычной свёртки d48</h2>
<div class="card"><svg viewBox="0 0 {W} {H}" width="100%" role="img"
 aria-label="Лосс обычной свёртки и лучшего гейта">{g_svg}</svg></div>
<table><tr><th>данные</th><th>обычная d48</th><th>лучший гейт</th><th>Δ</th><th>2·SE(Δ)</th><th>вердикт</th><th>гейт</th></tr>{g_rows_html}</table>
<p>Достоверное различие есть только на 3.4k и только у гейтов без остаточной связи
(<code>geglu</code>, <code>swiglu</code>): −0.15 ната, вне шума. С 8k и далее <b>ни один гейт
не отличается от обычной свёртки за пределами шума</b>. Значит гейт не «выигрывает с данными»,
а «перестаёт мешать»; «лучший результат 40k у GeGLU» (0.187 против 0.189) — это ничья.</p>
</div></body></html>"""
    (ROOT / "data_scale.html").write_text(html)
    print("wrote data_scale.html", len(html) // 1024, "KB |", len(r_pts), "R points,", len(g_pts), "gate points")


if __name__ == "__main__":
    main()
