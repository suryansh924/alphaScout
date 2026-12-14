"""Write docs/dashboard.html: a self-contained page over data/control/results/.

    python scripts/build_dashboard.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "control" / "results"
OUT = ROOT / "docs" / "dashboard.html"

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AlphaScout: search efficiency vs survival</title>
<style>
:root{--bg:#fcfcfb;--ink:#1a1a19;--muted:#666;--grid:#e6e6e3;
  --s0:#257de0;--s1:#f47230;--s2:#00b894;--s3:#f2a600;--s4:#ee7fac;--s5:#8b5cf6}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--muted:#9c9c9c;--grid:#333;
  --s0:#338ced;--s1:#e76624;--s2:#00a888;--s3:#d28e05;--s4:#e24d8b;--s5:#9a6cf7}}
body{background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif;
  max-width:1000px;margin:24px auto;padding:0 16px}
h1{font-size:20px} h2{font-size:16px;margin-top:28px} p{color:var(--muted)}
select{font:inherit;margin-right:16px} .charts{display:flex;flex-wrap:wrap;gap:16px}
.chart{flex:1 1 440px;position:relative} svg{width:100%;height:auto;overflow:visible}
text{fill:var(--muted);font-size:11px} .legend span{margin-right:14px;white-space:nowrap}
.legend i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:5px}
.tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--grid);
  padding:6px 8px;font-size:12px;display:none;white-space:nowrap}
.wrap{overflow-x:auto} table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:4px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
</style></head><body>
<h1>Does faster search find real alpha, and does it survive?</h1>
<p>30 hypotheses &times; 5 seeds, 512+ configs each. A known edge is planted in the returns at one
config per hypothesis. Search sees the train window only.</p>
<label>Market <select id="m"></select></label><label>Planted uplift <select id="u"></select></label>
<p id="note"></p>
<div class="legend" id="legend"></div>
<div class="charts"><div class="chart" id="found"></div><div class="chart" id="oos"></div></div>
<h2>At 50 experiments</h2><div class="wrap" id="summary"></div>
<h2>Primary comparisons (A minus B, paired over 30 hypotheses)</h2>
<div class="wrap" id="tests"></div>
<div id="phase2">
<h2>Phase 2 (US train window): mean experiments to find the edge</h2>
<p>Lower is better; a run that never finds it counts as 100. In the w worlds the gain is set
directly on each config's Sharpe and decays with distance from the planted config; "current" is
the return-level plant used above. Independent of the selectors above.</p>
<div class="wrap" id="p2means"></div>
<h2>Phase 2 pre-specified comparisons (A minus B, Holm over the primary family)</h2>
<div class="wrap" id="p2tests"></div>
</div>
<h2>Power: smallest mean gap Phase 1 could detect (experiments, 80% power)</h2>
<div class="wrap" id="power"></div>
<script>
const D = __DATA__;
const P2 = __PHASE2__;
const POWER = __POWER__;
const S = ["Random","Grid","GP-BO","Neural-BO","Robust-BO","Coarse-grid"];
const NOTE = {nse:"NSE: the 2023+ window was already read by an earlier experiment, so it is not an untouched test.",
  us:"US: first search experiment to read 2023+. The US panel is survivorship-biased."};
const $ = id => document.getElementById(id);
const f = (x,d=3) => x===null ? "\\u2013" : x.toFixed(d);
for (const m in D) $("m").add(new Option(m.toUpperCase(), m));
for (const u of [0,0.5,1,2]) $("u").add(new Option(u ? "+"+u+" Sharpe" : "nothing planted", u));
$("u").value = 1;
$("legend").innerHTML = S.map((s,i)=>`<span><i style="background:var(--s${i})"></i>${s}</span>`).join("");

function chart(el, rows, key, title) {
  if (!rows.some(r => r[key] !== null)) { el.innerHTML = `<b>${title}</b><p>Nothing to find.</p>`; return; }
  const W=460,H=260,L=44,B=28,T=8,R=8;
  const all = D[$("m").value].curves.map(r=>r[key]).filter(v=>v!==null);
  const lo = key==="found" ? 0 : Math.min(...all), hi = key==="found" ? 1 : Math.max(...all);
  const x = s => L+(W-L-R)*(s-1)/99, y = v => T+(H-T-B)*(1-(v-lo)/(hi-lo||1));
  let g = "";
  for (let i=0;i<=4;i++){ const v=lo+(hi-lo)*i/4;
    g += `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/>
          <text x="${L-6}" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`; }
  for (const s of [1,25,50,75,100]) g += `<text x="${x(s)}" y="${H-10}" text-anchor="middle">${s}</text>`;
  const series = S.map(n => rows.filter(r=>r.strategy===n));
  series.forEach((d,i) => g += `<path fill="none" stroke="var(--s${i})" stroke-width="2" d="${
    d.map((r,j)=>(j?"L":"M")+x(r.step)+","+y(r[key])).join("")}"/>`);
  g += `<line class="cross" y1="${T}" y2="${H-B}" stroke="var(--muted)" visibility="hidden"/>`;
  el.innerHTML = `<b>${title}</b><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">${g}</svg><div class="tip"></div>`;
  const svg = el.querySelector("svg"), cross = el.querySelector(".cross"), tip = el.querySelector(".tip");
  svg.onpointermove = e => {
    const box = svg.getBoundingClientRect(), px = (e.clientX-box.left)*W/box.width;
    const step = Math.min(100, Math.max(1, Math.round(1+(px-L)/(W-L-R)*99)));
    cross.setAttribute("x1",x(step)); cross.setAttribute("x2",x(step)); cross.setAttribute("visibility","visible");
    tip.style.display="block"; tip.style.left=Math.min(e.clientX-box.left+12, box.width-150)+"px"; tip.style.top="40px";
    tip.innerHTML = `experiment ${step}<br>` + series.map((d,i)=>
      `<span style="color:var(--s${i})">\\u25a0</span> ${S[i]}: ${d[step-1] ? f(d[step-1][key]) : "\\u2013"}`).join("<br>");
  };
  svg.onpointerleave = () => { tip.style.display="none"; cross.setAttribute("visibility","hidden"); };
}

function table(el, head, rows) {
  el.innerHTML = `<table><tr>${head.map(h=>`<th>${h}</th>`).join("")}</tr>${
    rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
}

function draw() {
  const m = $("m").value, u = +$("u").value, d = D[m];
  $("note").textContent = NOTE[m];
  const rows = d.curves.filter(r=>r.uplift===u);
  chart($("found"), rows, "found", "Share of runs whose current pick is the planted edge");
  chart($("oos"), rows, "oos", "Out-of-sample Sharpe of the current pick");
  table($("summary"), ["Strategy","Found","Steps to find","IS Sharpe","OOS Sharpe","IS \\u2212 OOS","DSR","PBO"],
    d.summary.filter(r=>r.uplift===u && r.budget===50).sort((a,b)=>S.indexOf(a.strategy)-S.indexOf(b.strategy))
     .map(r=>[r.strategy, f(r.discovered,2), f(r.steps_to_discovery,1), f(r.sharpe_is), f(r.sharpe_oos),
              f(r.gap), f(r.dsr,2), f(r.pbo,2)]));
  table($("tests"), ["A vs B","Metric","A \\u2212 B","95% CI","Holm p","Claim?"],
    d.tests.filter(r=>r.uplift===u && r.primary).map(r=>[`${r.a} vs ${r.b}`, r.metric.replaceAll("_"," "),
      f(r.diff), `${f(r.ci_lo)} to ${f(r.ci_hi)}`, f(r.p_holm), r.p_holm<0.05 ? "yes" : "no"]));
}
$("m").onchange = $("u").onchange = draw; draw();

const WORLD = {"w0.00":"needle","w0.10":"small","w0.25":"medium","w0.50":"large",current:"current"};
if (P2.summary) {
  const names = [...new Set(P2.summary.map(r=>r.strategy))];
  const keys = [...new Set(P2.summary.map(r=>`${r.uplift}|${r.world}`))]
    .sort((a,b)=>parseFloat(a)-parseFloat(b) || Object.keys(WORLD).indexOf(a.split("|")[1])-Object.keys(WORLD).indexOf(b.split("|")[1]));
  table($("p2means"), ["Uplift, world", ...names], keys.map(k => {
    const [u,w] = k.split("|");
    return [`+${u} ${WORLD[w]}`, ...names.map(n => {
      const r = P2.summary.find(x=>x.uplift===+u && x.world===w && x.strategy===n);
      return r ? f(r.steps_to_discovery,1) : "\u2013"; })];
  }));
  table($("p2tests"), ["World","Uplift","A vs B","A \u2212 B","95% CI","Holm p","Claim?"],
    P2.tests.filter(r=>r.family==="primary").map(r=>[WORLD[r.world], "+"+r.uplift, `${r.a} vs ${r.b}`,
      f(r.diff,1), `${f(r.ci_lo,1)} to ${f(r.ci_hi,1)}`, f(r.p_holm), r.p_holm<0.05 ? "yes" : "no"]));
} else $("phase2").remove();
table($("power"), ["Market","Uplift","A vs B","Observed A \u2212 B","Detectable, Holm","Detectable, uncorrected"],
  POWER.filter(r=>r.a==="GP-BO" && r.b==="Random").map(r=>[r.market.toUpperCase(), "+"+r.uplift,
    `${r.a} vs ${r.b}`, f(r.observed_gap,1), f(r.mde_holm,1), f(r.mde_uncorrected,1)]));
</script></body></html>
"""


def records(path: Path) -> list[dict]:
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def main() -> None:
    data = {
        m: {"curves": records(RESULTS / f"{m}_curves.csv"),
            "summary": records(RESULTS / f"{m}_summary.csv"),
            "tests": records(RESULTS / f"{m}_comparisons.csv")}
        for m in ["us", "nse"] if (RESULTS / f"{m}_curves.csv").exists()
    }
    phase2 = {}
    if (RESULTS / "phase2_us_summary.csv").exists():
        phase2 = {"summary": records(RESULTS / "phase2_us_summary.csv"),
                  "tests": records(RESULTS / "phase2_us_comparisons.csv")}
    html = TEMPLATE
    for key, value in [("__DATA__", data), ("__PHASE2__", phase2),
                       ("__POWER__", records(RESULTS / "power.csv"))]:
        html = html.replace(key, json.dumps(value, separators=(",", ":")))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html)
    print(f"{OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
