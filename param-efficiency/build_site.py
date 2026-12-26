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
METRICS = ROOT / "runs" / "metrics.json"   # overridden below for the 40k regime
REGIME = __import__("os").environ.get("PE_REGIME", "")
SUF = f"_{REGIME}" if REGIME else ""
METRICS = ROOT / "runs" / f"metrics{SUF}.json"
OUT = ROOT / ("index.html" if not REGIME else f"index_{REGIME}.html")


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
<p class="sub">MNIST-1D как последовательность токенов · фиксированный бюджет · метрика: изо-качественное
отношение параметров по <b>лестнице</b> — та же рецептура, обученная на разных ширинах.
<code>R = P_eq(L) / P_core</code>: сколько параметров стандартной рецептуры нужно, чтобы достичь
лосса идеи. В процентах: <code>(R−1)·100</code>, цель +150% (R&nbsp;=&nbsp;2.5).</p>

<div class="cards" id="cards"></div>

<h2>Прогресс: лучший лосс по номеру эксперимента</h2>
<p class="note">Точки — эксперименты в хронологическом порядке; ступенчатая линия — лучший результат на
данный момент; подписи — моменты улучшения, в процентах к базовой линии по лоссу.</p>
<div class="panel"><div id="chart"></div></div>

<h2>Семейства архитектур</h2>
<p class="note">Эффективность относительна: идея сравнивается с лестницей <i>своей</i> архитектуры
(сколько параметров той же рецептуры нужно для её лосса). Но выбор семейства — отдельный,
более крупный фактор. Ниже — лучшая модель каждого семейства и её цена в параметрах; последняя
колонка — во сколько раз трансформеру нужно больше параметров, чтобы достичь того же лосса
(нижняя оценка, если лосс ниже всей трансформерной лестницы).</p>
<div class="panel"><div id="fams"></div></div>

<h2>Лестница и чемпионы</h2>
<p class="note">Точки — ступени лестницы (лучшая рецептура, медианный лосс по сидам). Зелёная точка —
чемпион по эффективности при выполненном пороге качества; штриховые линии показывают, сколько
параметров лестнице нужно, чтобы достичь его лосса (<code>P_eq</code>).</p>
<div class="panel"><div id="ladder"></div></div>

<h2>Таблица лидеров</h2>
<div class="panel"><table id="board"></table></div>

<h2>Лестницы: из чего считается эффективность</h2>
<div class="panel" id="calib"></div>

<h2>Все прогоны</h2>
<div class="panel"><table id="runs"></table></div>

<h2>Что здесь измеряется</h2>
<div class="panel" style="font-size:13px">
<p><b>U</b> — прирост информации на токен относительно униграммы без параметров (наты).</p>
<p><b>PE_raw</b> = U / P_core — сырая величина, вознаграждает маленькие модели, приведена для отчётности.</p>
<p><b>R (лестница)</b> — основная метрика: опорная рецептура обучается на нескольких ширинах,
лосс идеи обращается в параметры интерполяцией внутри лестницы:
<code>R = P_eq / P_core</code>, в процентах <code>(R−1)·100</code>. Экстраполяции нет; идея,
обогнавшая верхнюю ступень, получает нижнюю оценку <code>≥</code>.</p>
<p><b>Семейство</b> — каждая идея меряется по лестнице своей архитектуры: сравнивать CNN
с трансформерной лестницей значит мерить не эффективность, а превосходство семейства. Для
межсемейственного сравнения в таблице семейств приведён отдельный столбец «против трансформерной
лестницы» (нижняя оценка, если лосс ниже всей лестницы).</p>
<p><b>Порог качества</b> — отношение параметров само по себе вознаграждает вырожденные модели
(лестница крутая на малых ширинах), поэтому кандидатом считается только модель с
<code>loss ≤ 0.75 × базовая</code>; остальные остаются в таблице с пометкой.</p>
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
  "unstable":["nn","within noise (wide seeds)"],"invalid":["no","invalid"],
  "baseline":["cal","baseline"],"calibration":["cal","calibration"]}};
const isoText = {{"inside":"внутри лестницы","above_ladder":"≥ верхней ступени",
  "below_ladder":"ниже лестницы"}};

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
const G = M.goal || {{}};
const F = M.families || {{}};
const cards = [
  ["эффективность параметров", G.best_R_iso ? "+" + ((G.best_R_iso-1)*100).toFixed(0) + "%" : "—",
   (G.best_idea || "") + " · " + (G.best_P || "—") + " парам. · R=" + fmt(G.best_R_iso,2)],
  ["цель", "+150%", G.reached ? "достигнута (R=2.5 ⟶ " + fmt(G.best_R_iso,2) + ")" : "пока не достигнута"],
  ["эта модель", fmt(G.best_loss_idea_of_that_model, 3) + " лосс",
   "accuracy " + (G.best_acc ? (G.best_acc*100).toFixed(1) + "%" : "—") + " · " + (G.best_P||"—") + " парам."],
  ["лучшее качество", F.cnn ? fmt(F.cnn.loss, 3) + " лосс" : "—",
   F.cnn ? F.cnn.idea + " · " + (F.cnn.acc*100).toFixed(1) + "% · " + F.cnn.P + " парам." : ""],
  ["CNN против трансформера", F.cnn && F.cnn.R_vs_transformer ? "≥ +" + ((F.cnn.R_vs_transformer-1)*100).toFixed(0) + "%" : "—",
   "столько же параметров нужно трансформеру"],
  ["лучший эффект", M.best_loss_pct ? "−" + Math.abs(M.best_loss_pct).toFixed(0) + "% лосса" : "—",
   M.best_loss_idea || ""],
  ["экспериментов", ideas.length, "идей в журнале"],
  ["базовый лосс", fmt(M.baseline_loss,4), "плоский трансформер d24, нат/пример"],
  ["ступеней в лестнице", (M.ladders && M.ladders.convbest ? M.ladders.convbest.length : 0),
   "ширины 1.8k ⟶ 77k параметров"],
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
    const pctImp = base ? (base - p.y) / base * 100 : 0;
    const up = i % 2 === 0 ? -14 : 12;
    return `<line x1="${{sx(p.x)}}" y1="${{sy(p.y)}}" x2="${{sx(p.x)}}" y2="${{sy(p.y)+up-4}}" stroke="#3a4757"/>
      <text class="tick" x="${{sx(p.x)}}" y="${{sy(p.y)+up-8}}" text-anchor="middle" fill="#d7dde5">
        №${{p.x}} ${{p.r.idea}}</text>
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
  const rows = ideas.slice().sort((a,b) => ((b.usable?1:0)-(a.usable?1:0)) ||
    ((b.R_iso||0) - (a.R_iso||0)));
  const head = `<tr><th>идея</th><th>Δ лосс</th><th>Δ accuracy</th><th>эффективность парам.</th>
    <th>парный ΔL [95% CI]</th><th>loss ±std</th><th>P_core</th>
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
    let effCell = "—";
    if (r.R_iso) {{
      const ci = r.R_iso_ci ? ` <span class="note">[${{((r.R_iso_ci[0]-1)*100).toFixed(0)}}%…${{((r.R_iso_ci[1]-1)*100).toFixed(0)}}%]</span>` : "";
      effCell = `<b>${{r.eff_pct>=0?"+":""}}${{r.eff_pct.toFixed(0)}}%</b>${{ci}}`;
      if (!r.usable) effCell = `<span class="note">${{effCell}} (низкое качество)</span>`;
    }} else if (r.R_iso_lower_bound) {{
      effCell = `≥ +${{((r.R_iso_lower_bound-1)*100).toFixed(0)}}%`;
    }} else if (r.iso_status === "below_ladder") {{
      effCell = `<span class="note">ниже лестницы</span>`;
    }}
    return `<tr>
      <td><b>${{r.idea}}</b><br><span class="note">${{r.ladder_used && r.ladder_used!=="convbest" ? "лестница: "+r.ladder_used+" · " : ""}}${{isoText[r.iso_status]||""}} ${{r.cost_flag||""}}${{r.usable?"":" · низкое качество"}}</span></td>
      <td class="num">${{lossCell}}</td>
      <td class="num">${{accCell}}</td>
      <td class="num">${{effCell}}</td>
      <td class="num">${{pci}}</td>
      <td class="num">${{fmt(r.loss_med)}}<br><span class="note">± ${{fmt(r.loss_std_seed)}}</span></td>
      <td class="num">${{r.P_core}}</td>
      <td><span class="tag ${{d[0]}}">${{d[1]}}</span>${{(r.eff_pct >= 150) ? '<br><span class="tag ok">цель</span>' : ""}}</td>
      <td class="note">${{r.note||""}}</td></tr>`;
  }}).join("");
  document.getElementById("board").innerHTML = head + body;
}})();

// ---------- families ----------
(function() {{
  const F = M.families || {{}};
  const order = ["cnn", "convbest", "plain", "gru", "lstm", "deepset", "mlp"];
  const label = {{"cnn": "CNN (2×Conv1d k=5)", "convbest": "трансформер + свёртка k=9",
                  "plain": "плоский трансформер", "gru": "GRU", "lstm": "LSTM",
                  "deepset": "per-token MLP + mean", "mlp": "MLP по всей последовательности"}};
  const rows = order.filter(k => F[k]).map(k => {{
    const f = F[k];
    const rt = f.R_vs_transformer;
    return `<tr><td><b>${{label[k]||k}}</b></td>
      <td class="num">${{f.idea}}</td>
      <td class="num">${{fmt(f.loss,3)}}</td>
      <td class="num">${{(f.acc*100).toFixed(1)}}%</td>
      <td class="num">${{f.P}}</td>
      <td class="num">${{rt ? (k==="convbest" ? "+"+((rt-1)*100).toFixed(0)+"%" : "≥ +"+((rt-1)*100).toFixed(0)+"%") : "—"}}</td></tr>`;
  }}).join("");
  document.getElementById("fams").innerHTML =
    `<table><tr><th>семейство</th><th>лучшая модель</th><th>loss</th><th>acc</th><th>P_core</th>
     <th>против трансформерной лестницы</th></tr>${{rows}}</table>`;
}})();

// ---------- ladder chart ----------
(function() {{
  const Ld = M.ladders || {{}}, G = M.goal || {{}}, F = M.families || {{}};
  const series = [{{k:"convbest", c:"#4c9be8", name:"трансформер + conv k=9"}},
                  {{k:"cnn", c:"#f0a04b", name:"CNN"}}]
                 .filter(s => (Ld[s.k]||[]).length > 1);
  if (!series.length) {{ document.getElementById("ladder").innerHTML = ""; return; }}
  const all = series.flatMap(s => Ld[s.k]);
  const W = 1060, H = 420, L = 68, R = 170, T = 26, B = 50;
  const xs = all.map(p => Math.log(p.P));
  const x0 = Math.min(...xs) - 0.12, x1 = Math.max(...xs) + 0.12;
  const ls = all.map(p => p.L);
  const y0 = Math.min(...ls) - 0.05, y1 = Math.max(...ls) + 0.05;
  const sxx = v => L + (v - x0) / (x1 - x0) * (W - L - R);
  const sx = v => sxx(Math.log(v));
  const sy = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const grid = [];
  for (let i = 0; i <= 5; i++) {{
    const v = y0 + (y1 - y0) * i / 5;
    grid.push(`<line x1="${{L}}" x2="${{W-R}}" y1="${{sy(v)}}" y2="${{sy(v)}}" stroke="#243040" stroke-dasharray="2 4"/>
      <text class="tick" x="${{L-8}}" y="${{sy(v)+3}}" text-anchor="end">${{v.toFixed(2)}}</text>`);
  }}
  let body = "";
  series.forEach(s => {{
    const pts = Ld[s.k].slice().sort((a,b)=>a.P-b.P);
    body += `<polyline points="${{pts.map(p => sx(p.P)+","+sy(p.L)).join(" ")}}" fill="none"
      stroke="${{s.c}}" stroke-width="2"/>`;
    body += pts.map(p => `<circle cx="${{sx(p.P)}}" cy="${{sy(p.L)}}" r="4" fill="${{s.c}}">
      <title>${{s.name}}: ${{Math.round(p.P)}} парам. — loss ${{fmt(p.L)}}</title></circle>`).join("");
    const last = pts[pts.length-1];
    body += `<text class="tick" x="${{sx(last.P)+10}}" y="${{sy(last.L)+4}}" fill="${{s.c}}">${{s.name}}</text>`;
  }});
  const marks = [];
  if (F.cnn && F.cnn.P) {{
    const cx = sx(F.cnn.P), cy = sy(F.cnn.loss);
    marks.push(`<circle cx="${{cx}}" cy="${{cy}}" r="6" fill="#f0a04b" stroke="#0f1216" stroke-width="1.5"/>
      <text class="tick" x="${{cx+8}}" y="${{cy+16}}" fill="#f0a04b">${{F.cnn.idea}}</text>`);
  }}
  if (G.best_P && G.best_loss_idea_of_that_model) {{
    const cx = sx(G.best_P), cy = sy(G.best_loss_idea_of_that_model);
    marks.push(`<circle cx="${{cx}}" cy="${{cy}}" r="6" fill="#3ddc84" stroke="#0f1216" stroke-width="1.5"/>
      <text class="tick" x="${{cx-9}}" y="${{cy-9}}" text-anchor="end" fill="#3ddc84">${{G.best_idea}} (${{G.best_P}})</text>`);
  }}
  document.getElementById("ladder").innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">
    ${{grid.join("")}}
    <line x1="${{L}}" x2="${{W-R}}" y1="${{H-B}}" y2="${{H-B}}" stroke="#243040"/>
    <line x1="${{L}}" x2="${{L}}" y1="${{T}}" y2="${{H-B}}" stroke="#243040"/>
    ${{body}}${{marks.join("")}}
    <text class="tick" x="${{(L+W-R)/2}}" y="${{H-14}}" text-anchor="middle">параметры (лог. шкала)</text>
    <text class="tick" x="16" y="${{T+4}}" transform="rotate(-90 16 ${{T+4}})" text-anchor="end">медианный test loss</text>
  </svg>`;
}})();

// ---------- calibration ----------
(function() {{
  const L = M.ladders || {{}}, N = M.ladder_labels || {{}};
  if (!L.convbest) {{ document.getElementById("calib").innerHTML = "<p class='note'>лестница не найдена</p>"; return; }}
  const mk = (k) => {{
    const pts = (L[k]||[]).slice().sort((a,b)=>a.P-b.P);
    if (!pts.length) return "";
    const rows = pts.map(p => `<tr><td class="num">${{Math.round(p.P)}}</td>
      <td class="num">${{fmt(p.L)}}</td><td class="num">${{fmt(p.se,3)}}</td></tr>`).join("");
    return `<h3 style="font-size:14px;margin:14px 0 4px">${{N[k]||k}}</h3>
      <table><tr><th>P_core</th><th>медианный loss</th><th>SE</th></tr>${{rows}}</table>`;
  }};
  document.getElementById("calib").innerHTML = `
    <p class="note">Метрика больше не опирается на глобальный степенной фит: он ломается, как только
    идея обгоняет всю калибровочную семью (там R уходил в тысячи). Вместо него — <b>лестница</b>:
    одна и та же рецептура на разных ширинах, и обращение лосса идеи в параметры <i>интерполяцией
    внутри лестницы</i>, без экстраполяции. Идея, обогнавшая верхнюю ступень, помечается
    <code>≥</code> (нижняя оценка).</p>
    <p class="note">Основная лестница — лучшая рецептура (свёртка k=9 + shift-аугментация + EMA),
    потому что именно с ней сравниваются кандидаты. Лестницы послабее дают завышенные проценты и
    приведены только для контекста.</p>
    ${{mk("convbest")}}${{mk("conv9")}}${{mk("plain")}}`;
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
