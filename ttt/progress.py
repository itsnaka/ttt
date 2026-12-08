"""Build a training-progress dashboard for a run.

    python3 -m ttt.progress runs/mac1                 # writes runs/mac1/progress.html
    python3 -m ttt.progress runs/mac1 --open
    python3 -m ttt.progress runs/mac1 --refresh 300   # page reloads itself every 5 minutes

It reads runs/<run>/metrics.csv and the sample games (sample_iterXXXX.jsonl),
writes a replay page for each sample into runs/<run>/replays/, and puts it all
in one self-contained page:
  - how many points per game the agent scores against the scripted bots, next to
    the sniper/0.5 baseline and a 1-in-10 share of a point;
  - how it plays itself: teams joined, announcements, AP to teammates, betrayals,
    jury awards, draws;
  - training health: entropy, KL, losses;
  - the sample games, one per evaluation, each opening in the replay viewer.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import os
import re
import time
import webbrowser
from typing import Dict, List, Optional

from .viz import TEMPLATE, build_html

LINEUPS = [("vs_mix", "mixed loyalty"), ("vs_loyal", "loyal bots (0.9)"), ("vs_traitor", "traitor bots (0.1)")]


def _num(v: str):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def read_metrics(run_dir: str) -> List[Dict[str, Optional[float]]]:
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = [{k: _num(v) for k, v in r.items() if k} for r in csv.DictReader(f)]
    # a resumed run can repeat iterations it had started; keep the last of each
    by_iter = {}
    for r in rows:
        if r.get("iter") is not None:
            by_iter[int(r["iter"])] = r
    return [by_iter[k] for k in sorted(by_iter)]


def read_baseline(run_dir: str) -> Dict[str, float]:
    path = os.path.join(run_dir, "baseline.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    out = os.path.join(os.path.dirname(os.path.abspath(run_dir)), os.path.basename(os.path.normpath(run_dir)) + ".out")
    if os.path.exists(out):
        found = None
        with open(out, errors="replace") as f:
            for line in f:
                m = re.search(r"baseline: (\{.*?\})", line)
                if m:
                    found = m.group(1)
        if found:
            try:
                return {k: float(v) for k, v in ast.literal_eval(found).items()}
            except (ValueError, SyntaxError):
                pass
    return {}


KIND_LABELS = {"sample": "eval sample (mixed loyalty)", "selfplay": "self-play", "vs_mix": "vs mixed loyalty",
               "vs_loyal": "vs loyal bots", "vs_traitor": "vs traitor bots"}


def _game_info(path: str, it: int, kind: str, gid: str) -> Optional[dict]:
    header = end = None
    with open(path) as f:
        for line in f:
            if line.startswith('{"type":"header"'):
                header = json.loads(line)
            elif line.startswith('{"type":"end"'):
                end = json.loads(line)
    if not header or not end:
        return None
    pols = header.get("policies", [])
    agents = [i for i, p in enumerate(pols) if p == "rl" or p.startswith("rl-") or p.startswith("rl:")]
    survivors = end.get("survivors") or []
    seat = agents[0] if len(agents) == 1 else None
    stats = end.get("stats") or {}
    info = {
        "id": gid, "iter": it, "kind": kind, "kind_label": KIND_LABELS.get(kind, kind),
        "href": "replays/%s.html" % gid, "outcome": end.get("outcome"), "ticks": end.get("tick"),
        "survivors": survivors, "winner": end.get("winner"), "agents": agents, "seat": seat,
        "policies": pols,
        "stats": {k: stats.get(k, 0) for k in ("joins", "announces", "ap_to_teammates", "betrayal_shots",
                                               "betrayal_kills", "jury_awards")},
    }
    if seat is not None:
        info["points"] = end["points"][seat]
        info["survived"] = seat in survivors
        info["won"] = end.get("winner") == seat
    return info


def read_games(run_dir: str) -> List[dict]:
    """Every logged game of the run (eval samples and gallery games), newest first.
    Writes a replay page for each one if it's missing or stale."""
    rep_dir = os.path.join(run_dir, "replays")
    os.makedirs(rep_dir, exist_ok=True)
    viewer_mtime = os.path.getmtime(TEMPLATE)  # rebuild replays when the viewer changes
    found = []
    for path in glob.glob(os.path.join(run_dir, "sample_iter*.jsonl")):
        it = int(re.search(r"sample_iter(\d+)", path).group(1))
        found.append((path, it, "sample", "iter_%04d_sample" % it))
    for path in glob.glob(os.path.join(run_dir, "games", "iter_*_*.jsonl")):
        m = re.search(r"iter_(\d+)_(\w+)\.jsonl$", path)
        if m:
            found.append((path, int(m.group(1)), m.group(2), "iter_%04d_%s" % (int(m.group(1)), m.group(2))))
    order = list(KIND_LABELS)
    found.sort(key=lambda g: (-g[1], order.index(g[2]) if g[2] in order else 99))
    out = []
    for path, it, kind, gid in found:
        html_path = os.path.join(rep_dir, gid + ".html")
        if not os.path.exists(html_path) or os.path.getmtime(html_path) < max(os.path.getmtime(path), viewer_mtime):
            with open(html_path, "w") as f:
                f.write(build_html(path))
        info = _game_info(path, it, kind, gid)
        if info:
            out.append(info)
    return out


def read_samples(run_dir: str) -> List[dict]:
    """The evaluation sample games only (one per evaluation)."""
    return [g for g in read_games(run_dir) if g["kind"] == "sample"]


def build_catalog(run_dir: str, games: Optional[List[dict]] = None) -> str:
    run = os.path.basename(os.path.normpath(run_dir))
    games = read_games(run_dir) if games is None else games
    blob = json.dumps({"run": run, "games": games, "kinds": KIND_LABELS}).replace("</", "<\\/")
    return CATALOG.replace("__DATA__", blob).replace("__RUN__", run)


def build_page(run_dir: str, refresh: Optional[int] = None, games: Optional[List[dict]] = None) -> str:
    run = os.path.basename(os.path.normpath(run_dir))
    games = read_games(run_dir) if games is None else games
    data = {
        "run": run,
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "rows": read_metrics(run_dir),
        "baseline": read_baseline(run_dir),
        "samples": [g for g in games if g["kind"] == "sample"],
        "n_games": len(games),
        "lineups": LINEUPS,
        "chance": 0.1,
        "eval_games": 60,
        "confirm_games": 0,
        "confirm_top": 3,
        "start": None,
    }
    start_path = os.path.join(run_dir, "start.json")
    if os.path.exists(start_path):
        with open(start_path) as f:
            data["start"] = json.load(f)
    cfg_path = os.path.join(run_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        data["chance"] = 1.0 / cfg.get("game", {}).get("num_players", 10)
        data["eval_games"] = cfg.get("train", {}).get("eval_games", 60)
        data["confirm_games"] = cfg.get("train", {}).get("confirm_games", 0)
        data["confirm_top"] = cfg.get("train", {}).get("confirm_top", 3)
    blob = json.dumps(data).replace("</", "<\\/")
    meta = '<meta http-equiv="refresh" content="%d">' % refresh if refresh else ""
    return PAGE.replace("__META__", meta).replace("__DATA__", blob).replace("__RUN__", run)


def main() -> None:
    ap = argparse.ArgumentParser(description="Make a training-progress page for a run.")
    ap.add_argument("run_dir", help="e.g. runs/mac1")
    ap.add_argument("-o", "--out", help="output .html (default: <run_dir>/progress.html)")
    ap.add_argument("--open", action="store_true", help="open it in a browser")
    ap.add_argument("--refresh", type=int, help="reload the page every N seconds")
    args = ap.parse_args()
    out = args.out or os.path.join(args.run_dir, "progress.html")
    games = read_games(args.run_dir)
    with open(out, "w") as f:
        f.write(build_page(args.run_dir, args.refresh, games))
    cat = os.path.join(os.path.dirname(out), "games.html")
    with open(cat, "w") as f:
        f.write(build_catalog(args.run_dir, games))
    print("wrote", out, "and", cat, "(%d games)" % len(games))
    if args.open:
        webbrowser.open("file://" + os.path.abspath(out))


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
__META__
<title>Training progress · __RUN__</title>
<style>
  .viz-root {
    color-scheme: light;
    --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
    --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
    --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --ref: #8a8a8a;
    --good: #006c10; --bad: #dc3c3d;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root {
      color-scheme: dark;
      --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
      --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
      --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --ref: #8a8a8a;
      --good: #53c556; --bad: #eb6263;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; }
  .viz-root { background: var(--page); color: var(--text-primary); min-height: 100vh;
    font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 28px 32px 48px; }
  h1 { font-size: 20px; font-weight: 600; margin: 0 0 2px; }
  h2 { font-size: 15px; font-weight: 600; margin: 34px 0 4px; }
  .sub { color: var(--text-secondary); margin: 0 0 14px; max-width: 820px; }
  .tiles { display: grid; grid-template-columns: 2fr repeat(4, 1fr); gap: 12px; margin: 18px 0 8px; }
  .tile, .card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .tile .label { color: var(--text-secondary); font-size: 13px; }
  .tile .value { font-size: 28px; font-weight: 600; margin-top: 4px; }
  .tile.hero .value { font-size: 52px; line-height: 1.05; }
  .tile .note { color: var(--text-secondary); font-size: 12.5px; margin-top: 4px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  .card h3 { font-size: 13.5px; font-weight: 600; margin: 0; }
  .card .desc { color: var(--text-secondary); font-size: 12.5px; margin: 1px 0 6px; min-height: 18px; }
  .legend { display: flex; flex-wrap: wrap; gap: 4px 16px; color: var(--text-secondary); font-size: 12.5px; margin: 2px 0 4px; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .legend i { display: inline-block; width: 14px; height: 2px; border-radius: 1px; }
  .legend i.dash { background: repeating-linear-gradient(90deg, var(--ref) 0 4px, transparent 4px 7px) !important; }
  svg { display: block; width: 100%; overflow: visible; }
  svg text { fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
  svg .endlabel { fill: var(--text-primary); font-size: 11.5px; }
  .tip { position: fixed; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12.5px; box-shadow: 0 4px 18px rgba(0,0,0,.18); display: none; z-index: 10; min-width: 150px; }
  .tip .t { color: var(--text-secondary); margin-bottom: 4px; }
  .tip .r { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
  .tip .r b { font-weight: 600; min-width: 44px; font-variant-numeric: tabular-nums; }
  .tip .r i { width: 12px; height: 2px; display: inline-block; }
  .tip .r span { color: var(--text-secondary); }
  .games { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 10px; }
  .game { display: block; text-decoration: none; color: inherit; background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; }
  .game:hover, .game:focus-visible { border-color: var(--series-1); outline: none; }
  .game .it { font-weight: 600; }
  .game .res { color: var(--text-secondary); font-size: 12.5px; }
  .badge { display: inline-block; font-size: 11.5px; padding: 0 7px; border-radius: 9px; border: 1px solid var(--border); margin-top: 4px; }
  .badge.good { color: var(--good); } .badge.bad { color: var(--bad); }
  details { margin-top: 30px; }
  summary { cursor: pointer; color: var(--text-secondary); }
  .tablewrap { overflow-x: auto; margin-top: 8px; background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; }
  table { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { padding: 4px 8px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
  th { color: var(--text-secondary); font-weight: 500; position: sticky; top: 0; background: var(--surface-1); }
  .empty { color: var(--text-secondary); padding: 30px 0; }
  @media (max-width: 1000px) { .tiles { grid-template-columns: 1fr 1fr; } .grid2, .grid3 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="viz-root">
  <h1>Training progress · <span id="runname"></span> <a href="games.html" style="font-size:13px;font-weight:400;color:var(--series-1);margin-left:10px">game catalog →</a></h1>
  <p class="sub" id="subtitle"></p>
  <div id="app"></div>
</div>
<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const SVG = "http://www.w3.org/2000/svg";
const sv = (tag, attrs, parent) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const css = (name) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
const rows = D.rows;
const SER = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];
const fmt = (v, d = 2) => v == null || isNaN(v) ? "–" : (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : (+v).toFixed(d));

$("runname").textContent = D.run;

function smooth(pts, w) {  // trailing mean over the last w points
  const out = [];
  for (let i = 0; i < pts.length; i++) {
    const s = pts.slice(Math.max(0, i - w + 1), i + 1);
    out.push([pts[i][0], s.reduce((a, p) => a + p[1], 0) / s.length]);
  }
  return out;
}
const col = (k) => rows.filter((r) => r[k] != null).map((r) => [r.iter, r[k]]);
const ratio = (a, b) => rows.filter((r) => r[a] != null && r[b]).map((r) => [r.iter, r[a] / r[b]]);

function niceTicks(lo, hi, n = 4) {
  if (hi === lo) { hi = lo + 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.floor(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
  return out;
}

// One shared hover iteration across every chart, so you can line things up.
const charts = [];
let hoverIter = null;
function setHover(it, src, ev) {
  hoverIter = it;
  charts.forEach((c) => c.hover(it, c === src ? ev : null));
  if (it == null) $("tip").style.display = "none";
}

function lineChart(host, opt) {
  // opt: {series:[{name, color, pts, raw?, label?}], refs:[{y, label}], yMin, yMax, yFmt, height}
  const H = opt.height || 170, M = { l: 40, r: opt.endLabels ? 112 : 14, t: 8, b: 22 };
  const wrap = el("div"); host.appendChild(wrap);
  let svg, X, Y, cross, dots = [];
  const allX = [...new Set(opt.series.flatMap((s) => (s.raw || s.pts).map((p) => p[0])))].sort((a, b) => a - b);
  function draw() {
    wrap.innerHTML = "";
    const W = Math.max(260, wrap.clientWidth);
    svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opt.aria || "" }, wrap);
    const xs = allX.length ? allX : [0, 1];
    const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
    const ys = opt.series.flatMap((s) => (s.raw || s.pts).map((p) => p[1])).concat((opt.refs || []).map((r) => r.y));
    let y0 = opt.yMin != null ? opt.yMin : Math.min(0, ...ys), y1 = opt.yMax != null ? opt.yMax : Math.max(...ys, y0 + 1e-6);
    const ticks = niceTicks(y0, y1); y0 = Math.min(y0, ticks[0]); y1 = Math.max(y1, ticks[ticks.length - 1]);
    X = (v) => M.l + (v - x0) / (x1 - x0) * (W - M.l - M.r);
    Y = (v) => H - M.b - (v - y0) / (y1 - y0) * (H - M.t - M.b);
    const step = ticks.length > 1 ? ticks[1] - ticks[0] : 1;
    let dec = Math.max(0, Math.ceil(-Math.log10(step) - 1e-9));
    if (Math.abs(step * Math.pow(10, dec) - Math.round(step * Math.pow(10, dec))) > 1e-6) dec += 1;  // 2.5, 0.25
    const tickFmt = (v) => Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toFixed(dec);
    for (const t of ticks) {
      sv("line", { x1: M.l, x2: W - M.r, y1: Y(t), y2: Y(t), stroke: css(t === 0 ? "--axis" : "--grid"), "stroke-width": 1 }, svg);
      sv("text", { x: M.l - 6, y: Y(t) + 3.5, "text-anchor": "end" }, svg).textContent = (opt.yFmt || tickFmt)(t);
    }
    for (const t of niceTicks(x0, x1, 6)) {
      if (t < x0 || t > x1) continue;
      sv("text", { x: X(t), y: H - 6, "text-anchor": "middle" }, svg).textContent = t;
    }
    const ends = [];
    for (const r of opt.refs || []) {
      sv("line", { x1: M.l, x2: W - M.r, y1: Y(r.y), y2: Y(r.y), stroke: css("--ref"), "stroke-width": 1, "stroke-dasharray": "4 3" }, svg);
      ends.push({ y: Y(r.y), text: r.label, ref: true });
    }
    const path = (pts) => pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("");
    opt.series.forEach((s) => {
      if (s.raw && s.raw.length) sv("path", { d: path(s.raw), fill: "none", stroke: s.color, "stroke-width": 1, opacity: 0.28, "stroke-linejoin": "round" }, svg);
      if (s.pts.length) {
        sv("path", { d: path(s.pts), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        const last = s.pts[s.pts.length - 1];
        for (const p of opt.markers ? s.pts : [last])
          sv("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2 }, svg);
        ends.push({ y: Y(last[1]), text: (s.label || s.name) + " " + (opt.valFmt || fmt)(last[1]) });
      }
    });
    if (opt.endLabels) {  // leader lines when end labels would collide
      ends.sort((a, b) => a.y - b.y);
      let prev = -1e9;
      ends.forEach((e) => { e.ly = Math.max(e.y, prev + 14); prev = e.ly; });
      ends.forEach((e) => {
        if (Math.abs(e.ly - e.y) > 1) sv("line", { x1: W - M.r + 1, x2: W - M.r + 5, y1: e.y, y2: e.ly - 3.5, stroke: css("--axis"), "stroke-width": 1 }, svg);
        sv("text", { x: W - M.r + 6, y: e.ly + 3.5, class: e.ref ? "" : "endlabel" }, svg).textContent = e.text;
      });
    }
    cross = sv("line", { y1: M.t, y2: H - M.b, stroke: css("--axis"), "stroke-width": 1, visibility: "hidden" }, svg);
    dots = opt.series.map((s) => sv("circle", { r: 4, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = sv("rect", { x: M.l, y: 0, width: Math.max(1, W - M.l - M.r), height: H, fill: "transparent", tabindex: 0 }, svg);
    const pick = (cx) => {
      if (!allX.length) return null;
      const r = svg.getBoundingClientRect(), vx = (cx - r.left) * (W / r.width);
      let best = allX[0];
      for (const v of allX) if (Math.abs(X(v) - vx) < Math.abs(X(best) - vx)) best = v;
      return best;
    };
    hit.addEventListener("pointermove", (ev) => setHover(pick(ev.clientX), api, ev));
    hit.addEventListener("pointerleave", () => setHover(null));
    hit.addEventListener("focus", () => { const r = svg.getBoundingClientRect(); setHover(allX[allX.length - 1], api, { clientX: r.right - 120, clientY: r.top + 20 }); });
    hit.addEventListener("blur", () => setHover(null));
    if (hoverIter != null) api.hover(hoverIter, null);
  }
  const api = {
    hover(it, ev) {
      if (!svg) return;
      if (it == null || !allX.length || it < allX[0] || it > allX[allX.length - 1]) {
        cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); return;
      }
      cross.setAttribute("x1", X(it)); cross.setAttribute("x2", X(it)); cross.setAttribute("visibility", "visible");
      const tip = $("tip");
      if (ev) { tip.innerHTML = ""; tip.appendChild(el("div", "t", "iteration " + it)); }
      opt.series.forEach((s, i) => {
        const src = s.raw || s.pts, p = src.find((q) => q[0] === it), sp = s.pts.find((q) => q[0] === it);
        const show = sp || p;
        if (show) { dots[i].setAttribute("cx", X(show[0])); dots[i].setAttribute("cy", Y(show[1])); dots[i].setAttribute("visibility", "visible"); }
        else dots[i].setAttribute("visibility", "hidden");
        if (ev) {
          const r = el("div", "r"); const k = el("i"); k.style.background = s.color; r.appendChild(k);
          r.appendChild(el("b", null, p ? (opt.valFmt || fmt)(p[1]) : "–"));
          r.appendChild(el("span", null, s.name + (s.raw && sp ? " (avg " + (opt.valFmt || fmt)(sp[1]) + ")" : "")));
          tip.appendChild(r);
        }
      });
      if (ev) {
        for (const r of opt.refs || []) {
          const row = el("div", "r"); const k = el("i"); k.style.background = css("--ref"); row.appendChild(k);
          row.appendChild(el("b", null, (opt.valFmt || fmt)(r.y))); row.appendChild(el("span", null, r.label)); tip.appendChild(row);
        }
        for (const extra of (opt.tipExtra ? opt.tipExtra(it) : [])) tip.appendChild(el("div", "r", extra));
        tip.style.display = "block";
        const w = tip.offsetWidth, h = tip.offsetHeight;
        tip.style.left = Math.min(window.innerWidth - w - 8, ev.clientX + 14) + "px";
        tip.style.top = Math.max(8, Math.min(window.innerHeight - h - 8, ev.clientY - h - 10)) + "px";
      }
    },
  };
  charts.push(api);
  draw();
  new ResizeObserver(() => draw()).observe(wrap);
  return api;
}

function card(parent, title, desc, legend) {
  const c = el("div", "card"); c.appendChild(el("h3", null, title));
  if (desc) c.appendChild(el("div", "desc", desc));
  if (legend) {
    const lg = el("div", "legend");
    for (const [name, color, dash] of legend) {
      const s = el("span"); const i = el("i", dash ? "dash" : null); if (!dash) i.style.background = color; s.appendChild(i); s.appendChild(document.createTextNode(name)); lg.appendChild(s);
    }
    c.appendChild(lg);
  }
  parent.appendChild(c); return c;
}

function tile(parent, label, value, note, hero) {
  const t = el("div", "tile" + (hero ? " hero" : ""));
  t.appendChild(el("div", "label", label)); t.appendChild(el("div", "value", value));
  if (note) t.appendChild(el("div", "note", note));
  parent.appendChild(t);
}

const app = $("app");
const evalRows = rows.filter((r) => r.eval_vs_mix != null);
const last = rows[rows.length - 1];
const B = D.baseline, bvals = Object.values(B), bavg = bvals.length ? bvals.reduce((a, b) => a + b, 0) / bvals.length : null;
const evalAvg = (r) => D.lineups.map(([k]) => r["eval_" + k]).reduce((a, b) => a + b, 0) / D.lineups.length;

$("subtitle").textContent = rows.length
  ? `Updated ${D.generated} · ${rows.length} iterations so far (latest ${last.iter}) · about ${Math.round(rows.slice(-10).reduce((a, r) => a + (r.sec_total || 0), 0) / Math.min(10, rows.length))} s per iteration · hover any chart to line up the same iteration everywhere`
  : `Updated ${D.generated}`;

if (!rows.length) {
  app.appendChild(el("div", "empty", "No iterations recorded yet."));
} else {
  // --- headline
  const tiles = el("div", "tiles"); app.appendChild(tiles);
  if (evalRows.length) {
    const le = evalRows[evalRows.length - 1], best = evalRows.reduce((a, r) => (evalAvg(r) > evalAvg(a) ? r : a));
    tile(tiles, `Points per game vs the bots · eval at iteration ${le.iter}`, fmt(evalAvg(le), 3),
      `average of the 3 lineups · sniper/0.5 bot in the same seat: ${fmt(bavg, 3)} · 1/10 of a point: ${fmt(D.chance, 2)}`, true);
    const conf = rows.filter((r) => r.confirm_all != null);
    const st = D.start, bestConf = conf.reduce((a, r) => (!a || r.confirm_all > a.confirm_all ? r : a), null);
    if (conf.length || st) {
      const top = st && (!bestConf || st.confirm_all >= bestConf.confirm_all) ? { iter: st.iter, confirm_all: st.confirm_all } : bestConf;
      tile(tiles, "best.pt (large check)", fmt(top.confirm_all, 3),
        `iteration ${top.iter}${st && top.iter === st.iter ? " (the starting point)" : ""} · ${D.confirm_games} games per lineup`);
    } else {
      tile(tiles, "Best eval so far", fmt(evalAvg(best), 3), `iteration ${best.iter}`);
    }
    const wins = D.lineups.reduce((a, [k]) => a + (le["eval_" + k + "_wins"] || 0), 0);
    tile(tiles, "Outright wins in latest eval", `${wins} / ${D.eval_games * D.lineups.length}`, "games won as the last tank standing");
  } else {
    tile(tiles, "Points per game vs the bots", "–", "the first evaluation runs at iteration 10", true);
    tile(tiles, "Best eval so far", "–", "");
    tile(tiles, "Outright wins in latest eval", "–", "");
  }
  const recent = rows.slice(-10), share = (k) => recent.reduce((a, r) => a + (r[k] || 0), 0) / Math.max(1, recent.reduce((a, r) => a + (r.games || 0), 0));
  tile(tiles, "Training games ending in a draw", Math.round(share("draws") * 100) + "%", "last 10 iterations");
  tile(tiles, "Iteration", String(last.iter), `team bonus now ${fmt(last.team_bonus, 2)}`);

  // --- evaluation
  app.appendChild(el("h2", null, "Against the scripted bots"));
  app.appendChild(el("p", "sub", `Every 10 iterations the agent plays ${D.eval_games} games in one seat of each lineup; the other 9 seats are snipers, aggressive and random bots. Points: 1 for a win, 0.5/n for an n-way draw (draws only with 5 or fewer tanks left). To beat the sniper/0.5 line, it has to do better than the strongest simple bot in the same seat.`));
  const evalSeries = D.lineups.map(([k, name], i) => ({ name, label: name.split(" ")[0], color: SER[i], pts: col("eval_" + k) }));
  const refs = [{ y: D.chance, label: "1/10 point" }];
  if (bavg != null) refs.push({ y: bavg, label: "sniper/0.5 bot" });
  const c1 = card(app, "Points per game, by lineup", null,
    [...D.lineups.map(([, n], i) => [n, SER[i]]), ["sniper/0.5 bot (avg of lineups) and 1/10 of a point", null, true]]);
  lineChart(c1, { series: evalSeries, refs, yMin: 0, height: 240, endLabels: true, valFmt: (v) => fmt(v, 3),
    aria: "Evaluation points per game for each lineup over training iterations",
    tipExtra: () => bvals.length ? ["sniper/0.5 by lineup: " + D.lineups.map(([k]) => fmt(B[k], 3)).join(" · ")] : [] });
  const confRows = rows.filter((r) => r.confirm_all != null);
  if (confRows.length || D.start) {
    const cr = [];
    if (D.start) cr.push({ y: D.start.confirm_all, label: `start, iter ${D.start.iter}` });
    if (bavg != null) cr.push({ y: bavg, label: "sniper/0.5 bot" });
    const cc = card(app, `Large check: points per game, average of the 3 lineups`,
      `${D.confirm_games} games per lineup, run when the quick evaluation is among the ${D.confirm_top} best so far; the highest one is best.pt`,
      [["start and sniper/0.5 bot", null, true]]);
    cc.style.marginTop = "12px";
    lineChart(cc, { series: [{ name: "average of the 3 lineups", label: "average", color: SER[0], pts: col("confirm_all") }], refs: cr, markers: true,
      endLabels: true, valFmt: (v) => fmt(v, 3), aria: "Large-check points per game over training iterations",
      tipExtra: (it) => { const r = confRows.find((q) => q.iter === it); return r ? [D.lineups.map(([k, n]) => n.split(" ")[0] + " " + fmt(r["confirm_" + k], 3)).join(" · ")] : []; } });
  }
  const g2 = el("div", "grid2"); g2.style.marginTop = "12px"; app.appendChild(g2);
  const c2 = card(g2, "Outright wins, by lineup", `of ${D.eval_games} games each`, D.lineups.map(([, n], i) => [n, SER[i]]));
  lineChart(c2, { series: D.lineups.map(([k, name], i) => ({ name, color: SER[i], pts: col("eval_" + k + "_wins") })), yMin: 0, valFmt: (v) => fmt(v, 0) });
  const c3 = card(g2, "Points per game in training games", "all the agent's seats; faint = each iteration, solid = 10-iteration average");
  lineChart(c3, { series: [{ name: "points", color: SER[0], raw: col("train_points"), pts: smooth(col("train_points"), 10) }], yMin: 0, valFmt: (v) => fmt(v, 3),
    refs: [{ y: D.chance, label: "1/10 point" }] });

  // --- self-play behaviour
  app.appendChild(el("h2", null, "How it plays against itself"));
  app.appendChild(el("p", "sub", "Per game, in the training games where all 10 seats are the agent. This is where cooperation and betrayal show up: whether it forms teams, keeps or breaks them, shares AP and uses the jury."));
  const g3 = el("div", "grid3"); app.appendChild(g3);
  const sp = [
    ["sp_joins", "Team joins", "accepted invites per game"],
    ["sp_announces", "Public announcements", "alliance claims per game, true or false"],
    ["sp_ap_to_teammates", "AP given to teammates", "per game"],
    ["sp_betrayal_shots", "Shots at teammates", "per game"],
    ["sp_betrayal_kills", "Teammates killed", "per game"],
    ["sp_jury_awards", "Jury awards", "AP handed out by the dead, per game"],
  ];
  for (const [k, t, d] of sp) {
    const c = card(g3, t, d + " · faint = each iteration, solid = average");
    lineChart(c, { series: [{ name: t.toLowerCase(), color: SER[0], raw: col(k), pts: smooth(col(k), 10) }], yMin: 0, height: 140 });
  }
  const g4 = el("div", "grid2"); g4.style.marginTop = "12px"; app.appendChild(g4);
  const c5 = card(g4, "Training games ending in a draw", "share of all training games");
  const dr = ratio("draws", "games");
  lineChart(c5, { series: [{ name: "draw share", color: SER[0], raw: dr, pts: smooth(dr, 10) }], yMin: 0, yMax: 1,
    yFmt: (v) => Math.round(v * 100) + "%", valFmt: (v) => Math.round(v * 100) + "%" });
  const c6 = card(g4, "Game length", "average ticks per training game (a day is 100 ticks)");
  lineChart(c6, { series: [{ name: "ticks", color: SER[0], raw: col("mean_ticks"), pts: smooth(col("mean_ticks"), 10) }], yMin: 0, valFmt: (v) => fmt(v, 0) });

  // --- health
  app.appendChild(el("h2", null, "Training health"));
  app.appendChild(el("p", "sub", "Entropy falling slowly means the agent is settling on choices; a sudden collapse or a KL spike means updates are too big. The friendliness loss is how far its 0–10 scores are from how tanks actually treated it."));
  const g5 = el("div", "grid3"); app.appendChild(g5);
  for (const [k, t, d] of [["entropy", "Entropy", "how spread out its choices are"], ["approx_kl", "KL per update", "how far each update moves the policy"],
                          ["v_loss", "Value loss", "error predicting its own result"], ["f_loss", "Friendliness loss", "error predicting how each tank will treat it"],
                          ["clipfrac", "Clipped fraction", "share of decisions PPO clipped"], ["steps", "Decisions per iteration", "training data collected"]]) {
    const c = card(g5, t, d);
    lineChart(c, { series: [{ name: t.toLowerCase(), color: SER[0], pts: col(k) }], height: 130, valFmt: (v) => fmt(v, k === "steps" ? 0 : 4) });
  }
}

// --- sample games
app.appendChild(el("h2", null, "Sample games"));
{
  const p = el("p", "sub", `One game per evaluation, the agent (shown as rl) against the mixed-loyalty lineup. Click one to watch it. The catalog has all ${D.n_games} games, including the agent playing itself: `);
  const a = el("a", null, "open the game catalog"); a.href = "games.html"; a.style.color = "var(--series-1)"; p.appendChild(a);
  app.appendChild(p);
}
if (!D.samples.length) app.appendChild(el("div", "empty", "No sample games yet."));
else {
  const gl = el("div", "games"); app.appendChild(gl);
  for (const s of D.samples.slice().reverse()) {
    const a = el("a", "game"); a.href = "games.html#" + s.id;
    a.appendChild(el("div", "it", "Iteration " + s.iter));
    const what = s.outcome === "draw" ? `${s.survivors}-way draw` : s.outcome === "win" ? "won by one tank" : s.outcome;
    a.appendChild(el("div", "res", `${what} · tick ${s.ticks} · agent in seat P${s.seat}`));
    const b = s.won ? ["won the game", "good"] : s.survived ? [`survived · ${fmt(s.points, 2)} pts`, "good"] : ["destroyed · 0 pts", "bad"];
    a.appendChild(el("span", "badge " + b[1], b[0]));
    gl.appendChild(a);
  }
}

// --- table view
if (rows.length) {
  const det = el("details"); det.appendChild(el("summary", null, "Table view: every metric, every iteration"));
  const wrap = el("div", "tablewrap"); const tb = el("table");
  const keys = Object.keys(rows[0]);
  const hr = el("tr"); keys.forEach((k) => hr.appendChild(el("th", null, k))); tb.appendChild(hr);
  for (const r of rows.slice().reverse()) {
    const tr = el("tr"); keys.forEach((k) => tr.appendChild(el("td", null, r[k] == null ? "" : (Number.isInteger(r[k]) ? String(r[k]) : fmt(r[k], 4))))); tb.appendChild(tr);
  }
  wrap.appendChild(tb); det.appendChild(wrap); app.appendChild(det);
}
</script>
</body>
</html>
"""

CATALOG = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Games · __RUN__</title>
<style>
  .viz-root {
    color-scheme: light;
    --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
    --grid: #e7e7e7; --border: rgba(11,11,11,0.10); --accent: #257de0; --good: #006c10; --bad: #dc3c3d; --sel: rgba(37,125,224,0.10);
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root {
      color-scheme: dark;
      --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
      --grid: #303030; --border: rgba(255,255,255,0.10); --accent: #338ced; --good: #53c556; --bad: #eb6263; --sel: rgba(51,140,237,0.16);
    }
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; }
  .viz-root { height: 100%; display: flex; flex-direction: column; background: var(--page); color: var(--text-primary);
    font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { padding: 12px 18px 10px; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; }
  header h1 { font-size: 17px; font-weight: 600; margin: 0 8px 0 0; }
  header a { color: var(--accent); text-decoration: none; font-size: 13px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary); border-radius: 14px; padding: 3px 11px; font: inherit; font-size: 12.5px; cursor: pointer; }
  .chip[aria-pressed="true"] { border-color: var(--accent); background: var(--sel); }
  select { font: inherit; font-size: 12.5px; padding: 3px 6px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary); }
  .count { color: var(--text-secondary); font-size: 12.5px; margin-left: auto; }
  main { flex: 1; display: grid; grid-template-columns: 300px 1fr; min-height: 0; }
  #list { overflow-y: auto; border-right: 1px solid var(--border); padding: 6px 0; }
  .iterhead { position: sticky; top: -6px; background: var(--page); color: var(--text-secondary); font-size: 12px; font-weight: 600; padding: 8px 16px 4px; z-index: 1; }
  .row { display: block; width: 100%; text-align: left; background: none; border: 0; border-left: 3px solid transparent; color: inherit; font: inherit;
    padding: 7px 14px 7px 13px; cursor: pointer; }
  .row:hover { background: var(--sel); }
  .row:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
  .row[aria-current="true"] { background: var(--sel); border-left-color: var(--accent); }
  .row .k { font-weight: 600; font-size: 13px; }
  .row .o { color: var(--text-secondary); font-size: 12.5px; }
  .row .s { color: var(--text-secondary); font-size: 11.5px; margin-top: 2px; }
  .badge { display: inline-block; font-size: 11px; padding: 0 6px; border-radius: 8px; border: 1px solid var(--border); margin-left: 6px; font-weight: 500; }
  .badge.good { color: var(--good); } .badge.bad { color: var(--bad); }
  #stage { display: flex; flex-direction: column; min-width: 0; }
  #bar { display: flex; align-items: center; gap: 10px; padding: 7px 14px; border-bottom: 1px solid var(--border); font-size: 13px; }
  #bar .t { font-weight: 600; } #bar .d { color: var(--text-secondary); }
  #bar button { font: inherit; font-size: 12.5px; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary); border-radius: 6px; padding: 3px 9px; cursor: pointer; }
  #bar .sp { flex: 1; }
  iframe { flex: 1; width: 100%; border: 0; background: #0d1117; }
  .empty { color: var(--text-secondary); padding: 30px 18px; }
  kbd { font: 11px ui-monospace, monospace; border: 1px solid var(--border); border-radius: 4px; padding: 0 4px; }
</style>
</head>
<body>
<div class="viz-root">
  <header>
    <h1>Games · <span id="run"></span></h1>
    <a href="progress.html">← training progress</a>
    <div class="chips" id="kinds" role="group" aria-label="Game type"></div>
    <select id="result" aria-label="Result">
      <option value="">any result</option>
      <option value="won">agent won</option>
      <option value="survived">agent survived (win or draw)</option>
      <option value="destroyed">agent destroyed</option>
      <option value="draw">ended in a draw</option>
      <option value="win">won by one tank</option>
      <option value="betrayal">teammate killed a teammate</option>
    </select>
    <span class="count" id="count"></span>
  </header>
  <main>
    <nav id="list" aria-label="Games"></nav>
    <section id="stage">
      <div id="bar">
        <button id="prev" title="previous game ( [ )">◀ prev</button>
        <button id="next" title="next game ( ] )">next ▶</button>
        <span class="t" id="title"></span><span class="d" id="desc"></span>
        <span class="sp"></span>
        <label class="d"><input type="checkbox" id="agentview"> start in the agent's view</label>
        <a id="newtab" target="_blank" style="color:var(--accent);font-size:12.5px;text-decoration:none">open in new tab ↗</a>
      </div>
      <iframe id="frame" title="Game replay"></iframe>
    </section>
  </main>
</div>
<script>
const D = __DATA__;
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
$("run").textContent = D.run;
const kinds = [["", "all"], ...Object.entries(D.kinds).map(([k, v]) => [k, v.replace(" (mixed loyalty)", "")])];
let kind = "", current = null;
for (const [k, label] of kinds) {
  if (k && !D.games.some((g) => g.kind === k)) continue;
  const b = el("button", "chip", label); b.dataset.kind = k; b.setAttribute("aria-pressed", String(k === kind));
  b.onclick = () => { kind = k; document.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", String(c.dataset.kind === kind))); render(); };
  $("kinds").appendChild(b);
}
$("result").onchange = render;
$("agentview").onchange = () => current && show(current, true);

function outcomeText(g) {
  const P = (i) => "P" + i;
  if (g.outcome === "draw") return `${g.survivors.length}-way draw (${g.survivors.map(P).join(", ")})`;
  if (g.outcome === "win") return `won by ${P(g.winner)}${g.agents.length > 1 ? "" : g.winner === g.seat ? " (the agent)" : " · " + g.policies[g.winner]}`;
  return g.outcome === "timeout" ? "timed out (no points)" : g.outcome;
}
function badge(g) {
  if (g.seat == null) return null;
  if (g.won) return ["won", "good"];
  if (g.survived) return [`survived · ${(+g.points).toFixed(2)} pts`, "good"];
  return ["destroyed", "bad"];
}
function matches(g) {
  if (kind && g.kind !== kind) return false;
  const r = $("result").value;
  if (r === "won") return !!g.won;
  if (r === "survived") return !!g.survived;
  if (r === "destroyed") return g.seat != null && !g.survived;
  if (r === "draw" || r === "win") return g.outcome === r;
  if (r === "betrayal") return g.stats.betrayal_kills > 0;
  return true;
}
let shown = [];
function render() {
  shown = D.games.filter(matches);
  $("count").textContent = `${shown.length} of ${D.games.length} games`;
  const list = $("list"); list.innerHTML = "";
  if (!shown.length) { list.appendChild(el("div", "empty", D.games.length ? "No games match." : "No games logged yet.")); return; }
  let lastIter = null;
  for (const g of shown) {
    if (g.iter !== lastIter) { list.appendChild(el("div", "iterhead", "Iteration " + g.iter)); lastIter = g.iter; }
    const b = el("button", "row"); b.dataset.id = g.id;
    const k = el("div", "k", g.kind_label); const bd = badge(g);
    if (bd) k.appendChild(el("span", "badge " + bd[1], bd[0]));
    b.appendChild(k);
    b.appendChild(el("div", "o", `${outcomeText(g)} · day ${Math.floor(g.ticks / 100)}`));
    const st = g.stats;
    b.appendChild(el("div", "s", `${st.joins} joins · ${st.ap_to_teammates} AP to teammates · ${st.betrayal_kills} teammate kills · ${st.jury_awards} jury awards`));
    b.onclick = () => show(g);
    if (current && current.id === g.id) b.setAttribute("aria-current", "true");
    list.appendChild(b);
  }
  if (!current || !shown.includes(current)) show(shown[0], false, true);
}
function show(g, force, quiet) {
  if (!g) return;
  const changed = !current || current.id !== g.id;
  current = g;
  document.querySelectorAll(".row").forEach((r) => r.setAttribute("aria-current", String(r.dataset.id === g.id)));
  const src = g.href + ($("agentview").checked && g.seat != null ? "?lens=" + g.seat : "");
  if (changed || force) $("frame").src = src;
  $("newtab").href = src;
  $("title").textContent = `Iteration ${g.iter} · ${g.kind_label}`;
  $("desc").textContent = " · " + outcomeText(g) + (g.seat != null ? ` · agent is P${g.seat}` : " · every tank is the agent");
  if (location.hash.slice(1) !== g.id) history.replaceState(null, "", "#" + g.id);
  const row = document.querySelector(`.row[data-id="${g.id}"]`);
  if (row && !quiet) row.scrollIntoView({ block: "nearest" });
}
function step(d) {
  if (!shown.length) return;
  const i = Math.max(0, shown.indexOf(current));
  show(shown[Math.min(shown.length - 1, Math.max(0, i + d))]);
}
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.key === "[") { step(-1); e.preventDefault(); }
  if (e.key === "]") { step(1); e.preventDefault(); }
});
const start = D.games.find((g) => g.id === location.hash.slice(1));
if (start) current = start;
render();
if (start) show(start, true);
window.addEventListener("hashchange", () => { const g = D.games.find((x) => x.id === location.hash.slice(1)); if (g && g !== current) show(g); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
