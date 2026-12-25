#!/usr/bin/env python
"""Build the self-contained progress page: index.html.

Reads runs/metrics.json (produced by src/pe_metric.py) and renders:
  * a progress chart over experiment number with best-so-far line and annotated
    improvement points,
  * the leaderboard sorted by the calibrated parameter-efficiency R,
  * the calibration panel (fit, noise floor, resolution),
  * every raw run.

No external assets: inline CSS + vanilla JS + SVG, so it opens offline.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "runs" / "metrics.json"
OUT = ROOT / "index.html"


def main() -> None:
    m = json.loads(METRICS.read_text())
    recs = m["records"]
    fit = m.get("fit") or {}
    payload = json.dumps(m, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Parameter efficiency — журнал экспериментов</title>
<style>
:root {{ --bg:#0f1216; --panel:#161b22; --line:#243040; --txt:#d7dde5; --dim:#8b96a5;
         --acc:#4c9be8; --good:#3fb950; --bad:#d2603a; --warn:#c9a227; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--txt);
        font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ font-size:23px; margin:0 0 6px; }}
h2 {{ font-size:16px; margin:32px 0 10px; border-bottom:1px solid var(--line); padding-bottom:6px; }}
.sub {{ color:var(--dim); margin:0 0 18px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:18px 0 8px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
.card .k {{ color:var(--dim); font-size:11px; text-transform:uppercase; letter-spacing:.06em; }}
.card .v {{ font-size:20px; font-weight:600; margin-top:4px; }}
.card .n {{ color:var(--dim); font-size:11px; margin-top:2px; }}
.panel {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-size:12.5px; }}
th,td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ color:var(--dim); font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.05em; }}
tr:hover td {{ background:#1b222c; }}
.tag {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; border:1px solid; }}
.ok {{ color:var(--good); border-color:#26502f; background:#122417; }}
.no {{ color:var(--bad); border-color:#4a2a20; background:#20130f; }}
.nn {{ color:var(--warn); border-color:#4a3f14; background:#1d1a0e; }}
.cal {{ color:var(--dim); border-color:var(--line); }}
.num {{ font-variant-numeric:tabular-nums; }}
.bar {{ height:6px; background:#1f2733; border-radius:3px; overflow:hidden; }}
.bar > i {{ display:block; height:100%; background:var(--acc); }}
.note {{ color:var(--dim); font-size:12px; }}
code {{ background:#0b0f14; padding:1px 5px; border-radius:4px; font-size:12px; }}
svg text {{ fill:var(--txt); }}
.tick {{ fill:var(--dim); font-size:10px; }}
</style></head><body><div class="wrap">
<h1>Ум на параметр — журнал экспериментов</h1>
<p class="sub">MNIST-1D как последовательность токенов · фиксированный бюджет · метрика: калиброванные
эффективные параметры <code>R = P_eff / P_core</code>. R&nbsp;=&nbsp;2 значит, что обычной сети нужно
вдвое больше параметров, чтобы достичь того же лосса.</p>

<div class="cards" id="cards"></div>

<h2>Прогресс: лучший лосс по номеру эксперимента</h2>
<p class="note">Точки — эксперименты в хронологическом порядке; ступенчатая линия — лучший результат на
данный момент; подписи — моменты улучшения, в процентах к базовой линии по лоссу.</p>
<div class="panel"><div id="chart"></div></div>

<h2>Таблица лидеров</h2>
<div class="panel"><table id="board"></table></div>

<h2>Калибровка и разрешение метрики</h2>
<div class="panel" id="calib"></div>

<h2>Все прогоны</h2>
<div class="panel"><table id="runs"></table></div>

<h2>Что здесь измеряется</h2>
<div class="panel" style="font-size:13px">
<p><b>U</b> — прирост информации на токен относительно униграммы без параметров (наты).</p>
<p><b>PE_raw</b> = U / P_core — сырая величина, вознаграждает маленькие модели, приведена для отчётности.</p>
<p><b>R</b> — основная метрика: опорная кривая <code>L(P) = c + a·P^(-alpha)</code> фитится на семье
обычных трансформеров, затем лосс идеи обращается в «сколько параметров нужно обычной сети».
Вне диапазона калибровки R помечается как экстраполяция.</p>
<p><b>CE_eff</b> = U / FLOP_step — параметрическая эффективность может покупаться вычислениями, поэтому
идея принимается только если она не ухудшает CE_eff более чем на 20%.</p>
<p><b>Парная метрика</b> — главный инструмент разрешения: одинаковые сиды означают одинаковую
инициализацию и порядок данных, поэтому разность «идея − база» по сидам гасит шум оптимизации
(σ≈0.025 → CI ≈ ±0.005). Решение принимается по 95% бутстрэп-CI этой разности, а не по
независимым средним.</p>
<p><b>Планка шума</b> — разброс по сидам на опорном размере; независимая (незапарная) оценка
используется только если общих сидов нет.</p>
</div>
</div>
<script>
const M = {payload};
const fmt = (v, d=4) => (v===null||v===undefined||Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
const decisions = {{"accepted":["ok","accepted"],"rejected":["no","rejected"],
  "rejected_cost":["no","rejected (cost)"],"within_noise":["nn","within noise"],
  "baseline":["cal","baseline"],"calibration":["cal","calibration"]}};

// ---------- cards ----------
const ideas = M.records.filter(r => !r.idea.startsWith("calib_"));
const accepted = ideas.filter(r => r.decision === "accepted").length;
const withR = ideas.filter(r => r.R_paired);
const bestR = withR.sort((a,b)=>b.R_paired-a.R_paired)[0];
const pct = (R) => (R === null || R === undefined || Number.isNaN(R)) ? "—"
      : ((R - 1) * 100);
const savedPct = (R) => (R === null || R === undefined || Number.isNaN(R)) ? "—"
      : (1 - 1 / R) * 100;
const cardPct = (v) => v === "—" ? "—" : (v >= 0 ? "+" : "") + v.toFixed(0) + "%";
const cards = [
  ["экспериментов", ideas.length, "идей в журнале"],
  ["лучший эффект", M.best_loss_pct ? (M.best_loss_pct>0?"−":"+") + Math.abs(M.best_loss_pct).toFixed(0) + "% лосса" : "—",
   M.best_loss_idea || ""],
  ["эффективность (измеримая)", M.best_identifiable_R ? "+" + ((M.best_identifiable_R-1)*100).toFixed(0) + "%" : "—",
   M.best_identifiable_idea || ""],
  ["цель", "+150%", "эффективность параметров (R=2.5)"],
  ["принято", accepted, "парный CI не накрывает 0"],
  ["базовый лосс", fmt(M.baseline_loss,4), "нат/пример, MNIST-1D test"],
  ["нужно для цели", M.fit ? fmt(M.fit.deltaL_for_target, 4) : "—", "surplus ΔL, нат"],
];
document.getElementById("cards").innerHTML = cards.map(([k,v,n]) =>
  `<div class="card"><div class="k">${{k}}</div><div class="v num">${{v}}</div><div class="n">${{n}}</div></div>`).join("");

// ---------- progress chart ----------
(function() {{
  const W = 1060, H = 420, L = 62, R = 18, T = 22, B = 46;
  const pts = ideas.map((r, i) => ({{ x: i+1, y: r.loss_med, r }}));
  if (!pts.length) {{ document.getElementById("chart").innerHTML = "<p class='note'>пока нет данных</p>"; return; }}
  const ys = pts.map(p => p.y);
  const yMin = Math.min(...ys), yMax = Math.max(...ys);
  const pad = (yMax - yMin) * 0.12 || 0.02;
  const y0 = yMin - pad, y1 = yMax + pad;
  const xMax = Math.max(2, pts.length);
  const sx = v => L + (v - 1) / Math.max(1, xMax - 1) * (W - L - R);
  const sy = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);

  let best = Infinity, step = [], improved = [];
  pts.forEach(p => {{
    if (p.y < best - 1e-9) {{ best = p.y; improved.push(p); }}
    step.push([p.x, best]);
  }});

  const gridY = [];
  for (let i = 0; i <= 5; i++) {{
    const v = y0 + (y1 - y0) * i / 5;
    gridY.push(`<line x1="${{L}}" x2="${{W-R}}" y1="${{sy(v)}}" y2="${{sy(v)}}" stroke="#243040" stroke-dasharray="2 4"/>
      <text class="tick" x="${{L-8}}" y="${{sy(v)+3}}" text-anchor="end">${{v.toFixed(3)}}</text>`);
  }}
  const stepPath = step.map(([x,y],i) => (i? "L" : "M") + sx(x) + "," + sy(y)).join(" ");
  const dots = pts.map(p => {{
    const d = decisions[p.r.decision] || ["cal","—"];
    const color = d[0]==="ok" ? "var(--good)" : d[0]==="no" ? "var(--bad)" : d[0]==="nn" ? "var(--warn)" : "var(--dim)";
    return `<circle cx="${{sx(p.x)}}" cy="${{sy(p.y)}}" r="5" fill="${{color}}" stroke="#0f1216" stroke-width="1.5">
      <title>${{p.r.idea}} — loss ${{fmt(p.y)}} (P=${{p.r.P_core}}, R=${{fmt(p.r.R,2)}})</title></circle>`;
  }}).join("");
  const labels = improved.map((p, i) => {{
    const base = M.baseline_loss || p.y;
    const d = base - p.y;
    const up = i % 2 === 0 ? -14 : 12;
    return `<line x1="${{sx(p.x)}}" y1="${{sy(p.y)}}" x2="${{sx(p.x)}}" y2="${{sy(p.y)+up-4}}" stroke="#3a4757"/>
      <text class="tick" x="${{sx(p.x)}}" y="${{sy(p.y)+up-8}}" text-anchor="middle" fill="#d7dde5">
        №${{p.x}} ${{p.r.idea}}</text>
      const pctImp = base ? (base - p.y) / base * 100 : 0;
      <text class="tick" x="${{sx(p.x)}}" y="${{sy(p.y)+up+4}}" text-anchor="middle" fill="#8b96a5">
        ${{pctImp>=0?"+":""}}${{pctImp.toFixed(2)}}%</text>`;
  }}).join("");

  document.getElementById("chart").innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">
    ${{gridY.join("")}}
    <line x1="${{L}}" x2="${{W-R}}" y1="${{H-B}}" y2="${{H-B}}" stroke="#243040"/>
    <line x1="${{L}}" x2="${{L}}" y1="${{T}}" y2="${{H-B}}" stroke="#243040"/>
    <path d="${{stepPath}}" fill="none" stroke="#4c9be8" stroke-width="2"/>
    ${{dots}}${{labels}}
    <text class="tick" x="${{W/2}}" y="${{H-12}}" text-anchor="middle">номер эксперимента</text>
    <text class="tick" x="14" y="${{T+4}}" transform="rotate(-90 14 ${{T+4}})" text-anchor="end">test loss (нат/пример)</text>
  </svg>`;
}})();

// ---------- leaderboard ----------
(function() {{
  const rows = ideas.slice().sort((a,b) => (b.R_paired||0) - (a.R_paired||0));
  const head = `<tr><th>идея</th><th>Δ лосс</th><th>Δ accuracy</th><th>эффективность парам.</th>
    <th>парный ΔL [95% CI]</th><th>loss ±std</th><th>P_core</th><th>CE_eff</th>
    <th>решение</th><th>гипотеза / механизм</th></tr>`;
  const body = rows.map(r => {{
    const d = decisions[r.decision] || ["cal","—"];
    const rci = r.R_ci ? `<span class="note">[${{fmt(r.R_ci[0],2)}}–${{fmt(r.R_ci[1],2)}}]</span>` : "";
    const pci = r.d_paired_ci ? `${{r.d_paired>0?"+":""}}${{fmt(r.d_paired)}} [${{fmt(r.d_paired_ci[0],4)}}, ${{fmt(r.d_paired_ci[1],4)}}]` : "—";
    const lp = r.loss_improve_pct, ap = r.acc_improve_pp;
    const lossCell = lp === null || lp === undefined ? "—"
      : `<b>${{lp>=0?"−":"+"}}${{Math.abs(lp).toFixed(0)}}%</b>`;
    const accCell = ap === null || ap === undefined ? "—"
      : `${{ap>=0?"+":""}}${{ap.toFixed(1)}} пп`;
    const effCell = r.R_identifiable === false
      ? `<span class="note">вне калибровки</span>`
      : (r.R_paired ? `<b>${{pct(r.R_paired)>=0?"+":""}}${{pct(r.R_paired).toFixed(0)}}%</b>` : "—");
    return `<tr>
      <td><b>${{r.idea}}</b><br><span class="note">${{r.flag}} ${{r.cost_flag||""}}</span></td>
      <td class="num">${{lossCell}}</td>
      <td class="num">${{accCell}}</td>
      <td class="num">${{effCell}}</td>
      <td class="num">${{pci}}</td>
      <td class="num">${{fmt(r.loss_med)}} ± ${{fmt(r.loss_std_seed)}}</td>
      <td class="num">${{r.P_core}}</td>
      <td class="num">${{fmt(r.CE_eff,1)}}</td>
      <td><span class="tag ${{d[0]}}">${{d[1]}}</span></td>
      <td class="note">${{r.note||""}}</td></tr>`;
  }}).join("");
  document.getElementById("board").innerHTML = head + body;
}})();

// ---------- calibration ----------
(function() {{
  const f = M.fit;
  if (!f) {{ document.getElementById("calib").innerHTML = "<p class='note'>калибровка не найдена</p>"; return; }}
  const pts = M.records.filter(r => r.idea.startsWith("calib_")).sort((a,b)=>a.P_core-b.P_core);
  const rows = pts.map(r => `<tr><td>${{r.idea}}</td><td class="num">${{r.P_core}}</td>
     <td class="num">${{fmt(r.test_loss_mean)}}</td><td class="num">${{fmt(r.test_loss_std)}}</td></tr>`).join("");
  document.getElementById("calib").innerHTML = `
    <p class="note">Каждая идея, обогнавшая <b>все</b> обычные модели калибровки, помечается
    «вне калибровки»: в этой точке `R` не идентифицируем, поэтому показываются только проценты
    (Δ лосса и Δ accuracy).</p>
    <p class="note">Локальный фит: L(P) = <b>${{fmt(f.b,4)}}</b> + <b>${{fmt(f.s,4)}}</b> · ln P
    (наклон ${{fmt(f.s,4)}} нат на ln P), R² = ${{fmt(f.r2,3)}}, остаток = ${{fmt(f.residual_std,4)}} нат.
    Диапазон калибровки: ${{Math.round(f.P_range[0])}}…${{Math.round(f.P_range[1])}} параметров,
    лоссы ${{fmt(f.L_range[1],4)}}…${{fmt(f.L_range[0],4)}}.
    Чтобы получить R = ${{M.target_R}}, идее нужно обогнать кривую на <b>${{fmt(f.deltaL_for_80pct,4)}} нат</b>
    при равных параметрах.</p>
    <table><tr><th>точка</th><th>P_core</th><th>loss</th><th>std</th></tr>${{rows}}</table>`;
}})();

// ---------- all runs ----------
(function() {{
  const rows = [];
  M.records.forEach(r => (r.runs||[]).forEach(run => rows.push(`
    <tr><td>${{r.idea}}</td><td class="num">${{run.seed}}</td>
    <td class="num">${{fmt(run.test_loss)}}</td><td class="num">${{(run.test_acc*100).toFixed(1)}}%</td>
    <td class="num">${{fmt(run.val_loss)}}</td><td class="num">${{run.P_core}}</td>
    <td class="num">${{run.P_all}}</td><td class="num">${{fmt(run.flops_step/1e6,1)}}M</td>
    <td class="num">${{fmt(run.wall_s,1)}}s</td></tr>`)));
  document.getElementById("runs").innerHTML =
    `<tr><th>идея</th><th>сид</th><th>test loss</th><th>acc</th><th>val loss</th>
     <th>P_core</th><th>P_all</th><th>FLOP/шаг</th><th>время</th></tr>` + rows.join("");
}})();
</script></body></html>
"""
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(html)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
