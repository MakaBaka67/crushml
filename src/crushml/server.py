"""FastAPI local web UI for crushml Pareto compression & deploy bundle."""

from __future__ import annotations

import json
import threading
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>crushml — Quantization &amp; Edge Deployment</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #080708;
      --surface: #0e0c0d;
      --surface-2: #151113;
      --surface-3: #1e171a;
      --border: rgba(255, 255, 255, 0.1);
      --border-strong: rgba(190, 18, 60, 0.55);
      --text: #ffffff;
      --text-soft: #d6ced2;
      --muted: #8a7e83;
      --accent: #9f1239;
      --accent-bright: #e11d48;
      --accent-soft: rgba(159, 18, 57, 0.14);
    }
    html[data-mode="light"] {
      --bg: #ffffff;
      --surface: #fcfbfc;
      --surface-2: #f6f2f4;
      --surface-3: #ede5e8;
      --border: rgba(12, 9, 10, 0.11);
      --border-strong: rgba(136, 19, 55, 0.45);
      --text: #0a0809;
      --text-soft: #2e2428;
      --muted: #6d5e64;
      --accent: #881337;
      --accent-bright: #9f1239;
      --accent-soft: rgba(136, 19, 55, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      font-size: 13.5px;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }
    .mono {
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 30;
      background: color-mix(in srgb, var(--bg) 88%, transparent);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }
    .header-inner {
      max-width: 1320px;
      margin: 0 auto;
      padding: 12px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    .brand { display: flex; align-items: baseline; gap: 12px; }
    .wordmark {
      font-family: "Instrument Serif", "Newsreader", Georgia, serif;
      font-style: italic;
      font-weight: 400;
      font-size: 27px;
      line-height: 1;
      letter-spacing: -0.02em;
      color: var(--text);
    }
    .wordmark-dot { color: var(--accent-bright); }
    .nav-divider { color: var(--border); font-size: 16px; user-select: none; }
    .nav-scope {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11.5px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--muted);
    }
    .header-right { display: flex; align-items: center; gap: 14px; }
    .meta-text { color: var(--muted); font-size: 12px; }
    .icon-btn {
      width: 32px;
      height: 32px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      display: grid;
      place-items: center;
      cursor: pointer;
      transition: border-color .15s, background .15s;
    }
    .icon-btn:hover { border-color: var(--border-strong); background: var(--surface-2); }
    main {
      max-width: 1320px;
      margin: 0 auto;
      padding: 22px 24px 48px;
      display: grid;
      gap: 18px;
    }
    .stat-strip {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    @media (max-width: 820px) {
      .stat-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .stat-cell {
      padding: 16px 20px;
      border-right: 1px solid var(--border);
    }
    .stat-cell:last-child { border-right: 0; }
    .stat-cell.lead { border-top: 2px solid var(--accent-bright); }
    .k-label {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      color: var(--muted);
      font-size: 10.5px;
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.09em;
    }
    .k-val {
      font-size: 22px;
      font-weight: 600;
      letter-spacing: -0.025em;
      margin-top: 6px;
      line-height: 1.2;
    }
    .k-sub { color: var(--muted); font-size: 11.5px; margin-top: 4px; }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 18px;
    }
    @media (max-width: 960px) {
      .grid-2 { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 20px;
    }
    .panel-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      padding-bottom: 12px;
      margin-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    h2 { font-size: 13px; font-weight: 600; letter-spacing: 0.01em; margin: 0; }
    .tag {
      display: inline-flex;
      align-items: center;
      padding: 2px 7px;
      border-radius: 4px;
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11px;
      font-weight: 500;
      background: var(--surface-2);
      color: var(--text-soft);
      border: 1px solid var(--border);
    }
    .tag.accent {
      background: var(--accent-soft);
      color: var(--accent-bright);
      border-color: var(--border-strong);
    }
    .tag.solid {
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
    th {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      color: var(--muted);
      font-weight: 500;
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.07em;
    }
    tbody tr:last-child td { border-bottom: 0; }
    tbody tr:hover { background: var(--surface-2); }
    tr.rec { background: var(--accent-soft); }
    tr.rec td:first-child { box-shadow: inset 3px 0 0 var(--accent-bright); }
    .bar-row {
      display: grid;
      grid-template-columns: 112px 1fr 78px;
      gap: 10px;
      align-items: center;
      margin: 10px 0;
      font-size: 12px;
    }
    .bar-track {
      background: var(--surface-3);
      height: 6px;
      border-radius: 2px;
      overflow: hidden;
    }
    .bar-fill { height: 100%; background: var(--accent-bright); }
    .tabs {
      display: inline-flex;
      border-radius: 6px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      padding: 2px;
      gap: 2px;
    }
    button.tab {
      background: transparent;
      color: var(--muted);
      border: 0;
      padding: 5px 12px;
      border-radius: 4px;
      cursor: pointer;
      font-size: 12px;
      font-weight: 500;
    }
    button.tab.active { color: #ffffff; background: var(--accent); }
    .copy-btn {
      background: var(--surface-3);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 5px 11px;
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11px;
      font-weight: 500;
      cursor: pointer;
    }
    .copy-btn:hover {
      border-color: var(--border-strong);
      background: var(--accent);
      color: #ffffff;
    }
    pre {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      overflow-x: auto;
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 12px;
      line-height: 1.6;
      color: var(--text);
      margin: 0;
    }
    svg.chart {
      width: 100%;
      height: 265px;
      display: block;
      background: var(--surface-2);
      border-radius: 6px;
      border: 1px solid var(--border);
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <span class="wordmark">crushml<span class="wordmark-dot">.</span></span>
        <span class="nav-divider">/</span>
        <span class="nav-scope" id="backend-badge">initializing</span>
      </div>
      <div class="header-right">
        <span class="meta-text mono" id="source-info"></span>
        <button class="icon-btn" onclick="toggleMode()" aria-label="Switch contrast mode" title="Switch display mode">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
            <circle cx="12" cy="12" r="4"></circle>
            <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>
          </svg>
        </button>
      </div>
    </div>
  </header>

  <main>
    <section class="stat-strip">
      <div class="stat-cell lead">
        <div class="k-label">Recommended Variant</div>
        <div class="k-val mono" id="kpi-rec">—</div>
        <div class="k-sub">Pareto optimal selection</div>
      </div>
      <div class="stat-cell">
        <div class="k-label">Artifact Footprint</div>
        <div class="k-val mono" id="kpi-size">—</div>
        <div class="k-sub" id="kpi-saved-sub">Disk reduction</div>
      </div>
      <div class="stat-cell">
        <div class="k-label">Compression Ratio</div>
        <div class="k-val mono" id="kpi-ratio">—</div>
        <div class="k-sub" id="kpi-lat-sub">Inference p50</div>
      </div>
      <div class="stat-cell">
        <div class="k-label">Output Fidelity</div>
        <div class="k-val mono" id="kpi-fidelity">—</div>
        <div class="k-sub" id="kpi-flips-sub">Validation flips</div>
      </div>
    </section>

    <section class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <h2>Size vs. Fidelity Pareto Frontier</h2>
          <span class="meta-text mono" id="pareto-info">hover point</span>
        </div>
        <svg id="pareto-svg" class="chart" viewBox="0 0 640 265"></svg>
      </div>
      <div class="panel">
        <div class="panel-head">
          <h2>Footprint Breakdown</h2>
          <span class="meta-text mono">KB serialized</span>
        </div>
        <div id="size-bars"></div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>Quantization Sweep Matrix</h2>
        <span class="tag" id="artifact-pill">variants</span>
      </div>
      <div style="overflow-x:auto;"><table id="var-table"></table></div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div class="tabs">
          <button class="tab active" onclick="showCode('ts', this)">infer.ts (onnxruntime-web)</button>
          <button class="tab" onclick="showCode('py', this)">infer.py (CPU / Edge)</button>
        </div>
        <button class="copy-btn" onclick="copyCode(this)">copy</button>
      </div>
      <pre id="code-pre">loading...</pre>
    </section>

    <section class="panel" id="flips-card">
      <div class="panel-head">
        <h2>Prediction Flip Audit</h2>
      </div>
      <div style="overflow-x:auto;"><table id="flips-table"></table></div>
    </section>
  </main>

  <script>
    let DATA = null;

    function toggleMode() {
      const root = document.documentElement;
      if (root.getAttribute('data-mode') === 'light') {
        root.removeAttribute('data-mode');
      } else {
        root.setAttribute('data-mode', 'light');
      }
      if (DATA) renderPareto();
    }

    async function load() {
      const res = await fetch('/api/results');
      DATA = await res.json();
      const rec = (DATA.variants || []).find(v => v.variant === DATA.recommended_variant) || DATA.variants[0] || {};
      document.getElementById('backend-badge').textContent = DATA.backend;
      document.getElementById('source-info').textContent = `${DATA.source_model} · ${DATA.run_id}`;
      document.getElementById('kpi-rec').textContent = DATA.recommended_variant;
      document.getElementById('kpi-size').textContent = `${DATA.baseline_size_kb} -> ${DATA.best_size_kb} KB`;
      document.getElementById('kpi-saved-sub').textContent = `${rec.size_reduction_pct ?? 0}% reduced`;
      document.getElementById('kpi-ratio').textContent = `${DATA.compression_ratio}x`;
      document.getElementById('kpi-lat-sub').textContent = `p50=${rec.p50_ms ?? '—'}ms`;
      document.getElementById('kpi-fidelity').textContent = rec.cosine_sim !== undefined ? `${rec.cosine_sim}` : '—';
      document.getElementById('kpi-flips-sub').textContent = `${rec.flipped_samples ?? 0} sample flips`;
      document.getElementById('artifact-pill').textContent = `${DATA.variants.length} precisions`;

      renderTable();
      renderPareto();
      renderSizeBars();
      renderFlips();
      document.getElementById('code-pre').textContent = DATA.ts_snippet || '';
    }

    function renderTable() {
      const cols = ['variant','dtype','size_kb','size_reduction_pct','accuracy','accuracy_delta','cosine_sim','flipped_samples','p50_ms'];
      const thead = '<thead><tr>' + cols.map(c => `<th>${c.replace('_',' ')}</th>`).join('') + '</tr></thead>';
      const tbody = '<tbody>' + DATA.variants.map(v => {
        const isRec = v.variant === DATA.recommended_variant;
        return `<tr class="${isRec?'rec':''}">` + cols.map(c => {
          const val = v[c] ?? 'n/a';
          if (c === 'variant') {
            return `<td class="mono"><strong>${val}</strong> ${isRec?'<span class="tag solid" style="margin-left:6px;">best</span>':''}</td>`;
          }
          if (c === 'size_reduction_pct') return `<td class="mono">${val}%</td>`;
          return `<td class="mono">${val}</td>`;
        }).join('') + '</tr>';
      }).join('') + '</tbody>';
      document.getElementById('var-table').innerHTML = thead + tbody;
    }

    function renderSizeBars() {
      const vars = DATA.variants || [];
      const maxSz = Math.max(...vars.map(v => v.size_kb), 1);
      document.getElementById('size-bars').innerHTML = vars.map(v => {
        const w = Math.max(3, Math.round((v.size_kb / maxSz) * 100));
        return `<div class="bar-row mono"><span>${v.variant}</span><div class="bar-track"><div class="bar-fill" style="width:${w}%"></div></div><span>${v.size_kb} KB</span></div>`;
      }).join('');
    }

    function renderPareto() {
      const svg = document.getElementById('pareto-svg');
      const vars = DATA.variants || [];
      if (!vars.length) return;
      const sizes = vars.map(v => Math.max(Number(v.size_kb) || 0.01, 0.01));
      const minSz = Math.min(...sizes);
      const maxSz = Math.max(...sizes);
      const useLog = (maxSz / Math.max(minSz, 0.01)) >= 4;
      const xTransform = (s) => useLog ? Math.log10(Math.max(s, 0.01)) : s;
      const xMinRaw = xTransform(minSz);
      const xMaxRaw = xTransform(maxSz);
      const xPad = Math.max((xMaxRaw - xMinRaw) * 0.14, useLog ? 0.12 : 1);
      const xLo = xMinRaw - xPad;
      const xHi = xMaxRaw + xPad;

      const yVals = vars.map(v => Number(v.accuracy ?? v.cosine_sim ?? 0));
      const yMinV = Math.min(...yVals);
      const yMaxV = Math.max(...yVals);
      const ySpread = Math.max(yMaxV - yMinV, 0.02);
      const minY = Math.max(0, yMinV - ySpread * 0.35);
      const maxY = Math.min(1.0, yMaxV + ySpread * 0.35);
      const spanY = Math.max(maxY - minY, 0.02);

      const L = 62, R = 608, T = 28, B = 222;
      const W = R - L, H = B - T;
      const toX = (s) => L + ((xTransform(s) - xLo) / Math.max(xHi - xLo, 1e-6)) * W;
      const toY = (val) => B - ((val - minY) / spanY) * H;

      const isLight = document.documentElement.getAttribute('data-mode') === 'light';
      const gridColor = isLight ? 'rgba(10,8,9,0.08)' : 'rgba(255,255,255,0.08)';
      const axisColor = isLight ? 'rgba(10,8,9,0.22)' : 'rgba(255,255,255,0.22)';
      const labelColor = isLight ? '#2e2428' : '#e6dde1';
      const mutedColor = isLight ? '#6d5e64' : '#8a7e83';

      let out = `<text x="${L}" y="17" fill="${mutedColor}" font-family="JetBrains Mono, monospace" font-size="10">${vars[0].accuracy !== null && vars[0].accuracy !== undefined ? 'accuracy' : 'cosine_sim'} vs size_kb${useLog ? ' (log10)' : ''}</text>`;

      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const yv = minY + frac * spanY;
        const py = B - frac * H;
        out += `<line x1="${L}" y1="${py.toFixed(1)}" x2="${R}" y2="${py.toFixed(1)}" stroke="${gridColor}" stroke-dasharray="2 3" />`;
        out += `<text x="${L - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-family="JetBrains Mono, monospace" font-size="10">${yv.toFixed(3)}</text>`;
      }

      for (let i = 0; i <= 3; i++) {
        const frac = i / 3;
        const xvRaw = xLo + frac * (xHi - xLo);
        const kbVal = useLog ? Math.pow(10, xvRaw) : xvRaw;
        const px = L + frac * W;
        out += `<line x1="${px.toFixed(1)}" y1="${T}" x2="${px.toFixed(1)}" y2="${B}" stroke="${gridColor}" stroke-dasharray="2 3" />`;
        out += `<text x="${px.toFixed(1)}" y="${B + 16}" text-anchor="middle" fill="${mutedColor}" font-family="JetBrains Mono, monospace" font-size="10">${kbVal >= 100 ? Math.round(kbVal) : kbVal.toFixed(1)}KB</text>`;
      }

      out += `<line x1="${L}" y1="${T}" x2="${L}" y2="${B}" stroke="${axisColor}" />`;
      out += `<line x1="${L}" y1="${B}" x2="${R}" y2="${B}" stroke="${axisColor}" />`;

      const points = vars.map((v, idx) => {
        const sz = Math.max(Number(v.size_kb) || 0.01, 0.01);
        const ym = Number(v.accuracy ?? v.cosine_sim ?? 0);
        return { v, idx, x: toX(sz), y: toY(ym), sz, ym };
      }).sort((a, b) => a.x - b.x);

      const linePts = points.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      out += `<polyline fill="none" stroke="rgba(225,29,72,0.45)" stroke-width="1.8" points="${linePts}" />`;

      const placed = [];
      const offsets = [-20, 24, -40, 44, -58, 62];
      points.forEach(p => {
        const anchorEnd = p.x > (R - 125);
        let chosenDy = offsets[0];
        for (const dy of offsets) {
          const ly = p.y + dy;
          if (ly < T + 12 || ly > B - 8) continue;
          const lx = anchorEnd ? p.x - 10 : p.x + 10;
          const collides = placed.some(q => Math.abs(q.x - lx) < 125 && Math.abs(q.y - ly) < 18);
          if (!collides) { chosenDy = dy; break; }
        }
        const ly = Math.max(T + 12, Math.min(B - 8, p.y + chosenDy));
        const lx = anchorEnd ? p.x - 10 : p.x + 10;
        placed.push({ x: lx, y: ly });

        const isRec = p.v.variant === DATA.recommended_variant;
        const fill = isRec ? '#e11d48' : (isLight ? '#0a0809' : '#ffffff');
        const halo = isRec ? `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="10" fill="rgba(225,29,72,0.2)" />` : '';

        out += `<line x1="${p.x.toFixed(1)}" y1="${p.y.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${(ly - 3).toFixed(1)}" stroke="${axisColor}" stroke-width="1" />`;
        out += `<g style="cursor:pointer" onmouseenter="showParetoInfo(${p.idx})">`;
        out += `${halo}<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5.5" fill="${fill}" stroke="${isLight ? '#ffffff' : '#0e0c0d'}" stroke-width="1.5" />`;
        out += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchorEnd ? 'end' : 'start'}" fill="${labelColor}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="${isRec ? '600' : '400'}">${p.v.variant} (${p.v.size_kb}KB)</text>`;
        out += `</g>`;
      });
      svg.innerHTML = out;
    }

    function showParetoInfo(idx) {
      const v = (DATA.variants || [])[idx];
      if (!v) return;
      const acc = v.accuracy !== null && v.accuracy !== undefined ? `acc=${v.accuracy}` : `cos=${v.cosine_sim}`;
      document.getElementById('pareto-info').textContent =
        `${v.variant} · ${v.size_kb}KB (-${v.size_reduction_pct}%) · ${acc} · p50=${v.p50_ms}ms`;
    }

    function renderFlips() {
      const flips = DATA.flips || [];
      const tbl = document.getElementById('flips-table');
      if (!flips.length) {
        tbl.innerHTML = '<tr><td><span class="tag accent">0 prediction flips against baseline</span></td></tr>';
        return;
      }
      const cols = ['sample_id','true_label','baseline_pred','compressed_pred','baseline_conf','compressed_conf'];
      tbl.innerHTML = '<thead><tr>' + cols.map(c => `<th>${c.replace('_',' ')}</th>`).join('') + '</tr></thead><tbody>'
        + flips.map(f => '<tr>' + cols.map(c => `<td class="mono">${f[c]}</td>`).join('') + '</tr>').join('') + '</tbody>';
    }

    function showCode(kind, btn) {
      document.querySelectorAll('button.tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('code-pre').textContent = kind === 'ts' ? DATA.ts_snippet : DATA.python_snippet;
    }

    async function copyCode(btn) {
      const txt = document.getElementById('code-pre').textContent;
      try {
        await navigator.clipboard.writeText(txt);
        btn.textContent = 'copied';
        setTimeout(() => { btn.textContent = 'copy'; }, 1400);
      } catch {}
    }

    load();
  </script>
</body>
</html>
"""


def create_app(results_path: Path) -> FastAPI:
    """Create FastAPI dashboard app serving compression results and generated code."""
    app = FastAPI(title="crushml Studio", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/results", response_class=JSONResponse)
    def get_results() -> dict[str, Any]:
        data = json.loads(results_path.read_text(encoding="utf-8"))
        py_path = Path(data["python_snippet_path"])
        ts_path = Path(data["ts_snippet_path"])
        data["python_snippet"] = py_path.read_text(encoding="utf-8") if py_path.exists() else ""
        data["ts_snippet"] = ts_path.read_text(encoding="utf-8") if ts_path.exists() else ""
        return data

    return app


def serve_dashboard(
    results_path: Path,
    host: str = "127.0.0.1",
    port: int = 8585,
    open_browser: bool = True,
) -> None:
    """Serve the crushml dashboard locally."""
    app = create_app(results_path)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
