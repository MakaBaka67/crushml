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
  <title>crushml — Quantization & Edge Deployment Studio</title>
  <style>
    :root {
      --bg: #070709;
      --bg-glow: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(136, 19, 55, 0.3), transparent 70%);
      --surface: #0f0d10;
      --surface-2: #171216;
      --surface-3: #22191f;
      --border: rgba(255, 255, 255, 0.09);
      --border-strong: rgba(190, 18, 60, 0.48);
      --text: #ffffff;
      --text-soft: #d7cfd3;
      --muted: #93868c;
      --accent: #be123c;
      --accent-bright: #fb7185;
      --accent-soft: rgba(190, 18, 60, 0.16);
      --accent-deep: #4c0519;
      --shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
    }
    html[data-mode="light"] {
      --bg: #ffffff;
      --bg-glow: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(136, 19, 55, 0.09), transparent 70%);
      --surface: #fcfafb;
      --surface-2: #f6f1f3;
      --surface-3: #efe6e9;
      --border: rgba(15, 10, 12, 0.1);
      --border-strong: rgba(136, 19, 55, 0.45);
      --text: #0a0809;
      --text-soft: #2e2428;
      --muted: #6e5d64;
      --accent: #881337;
      --accent-bright: #9f1239;
      --accent-soft: rgba(136, 19, 55, 0.09);
      --accent-deep: #4c0519;
      --shadow: 0 12px 32px rgba(24, 10, 16, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: var(--bg);
      background-image: var(--bg-glow);
      background-attachment: fixed;
      color: var(--text);
      line-height: 1.5;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      background: color-mix(in srgb, var(--bg) 82%, transparent);
      border-bottom: 1px solid var(--border);
    }
    .header-inner {
      max-width: 1260px;
      margin: 0 auto;
      padding: 14px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .logo-mark {
      width: 30px;
      height: 30px;
      border-radius: 8px;
      background: linear-gradient(135deg, var(--accent), var(--accent-deep));
      border: 1px solid rgba(255, 255, 255, 0.18);
      display: grid;
      place-items: center;
      color: #ffffff;
      font-weight: 800;
      font-size: 14px;
      letter-spacing: -0.04em;
      box-shadow: 0 6px 18px rgba(136, 19, 55, 0.35);
    }
    .brand-name { font-size: 17px; font-weight: 700; letter-spacing: -0.03em; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 500;
      background: var(--surface-2);
      color: var(--text-soft);
      border: 1px solid var(--border);
    }
    .pill.accent {
      background: var(--accent-soft);
      color: var(--accent-bright);
      border-color: var(--border-strong);
    }
    .pill.solid {
      background: var(--accent);
      color: #ffffff;
      border-color: transparent;
    }
    .header-right { display: flex; align-items: center; gap: 12px; }
    .meta-text { color: var(--muted); font-size: 12.5px; }
    .icon-btn {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      display: grid;
      place-items: center;
      cursor: pointer;
      transition: border-color .15s, background .15s, transform .15s;
    }
    .icon-btn:hover {
      border-color: var(--border-strong);
      background: var(--surface-3);
      transform: translateY(-1px);
    }
    main {
      max-width: 1260px;
      margin: 0 auto;
      padding: 26px 24px 48px;
      display: grid;
      gap: 20px;
    }
    .bento-4 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
      gap: 14px;
    }
    .bento-2 {
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      gap: 20px;
    }
    @media (max-width: 920px) {
      .bento-2 { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px;
      box-shadow: var(--shadow);
    }
    .card.highlight {
      border-color: var(--border-strong);
      background: linear-gradient(160deg, var(--accent-soft), var(--surface) 55%);
    }
    .kpi-label {
      color: var(--muted);
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: .08em;
    }
    .kpi-val {
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.03em;
      margin-top: 8px;
      line-height: 1.15;
    }
    .kpi-sub { color: var(--muted); font-size: 12.5px; margin-top: 6px; }
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    h2 { font-size: 15px; font-weight: 650; letter-spacing: -0.015em; margin: 0; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 11px 12px; border-bottom: 1px solid var(--border); }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: .06em;
    }
    tbody tr { transition: background .12s; }
    tbody tr:hover { background: var(--surface-2); }
    tr.rec { background: var(--accent-soft); }
    .bar-row {
      display: grid;
      grid-template-columns: 118px 1fr 78px;
      gap: 10px;
      align-items: center;
      margin: 10px 0;
      font-size: 12.5px;
    }
    .bar-track {
      background: var(--surface-3);
      height: 10px;
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--accent-bright));
    }
    .tabs {
      display: inline-flex;
      padding: 4px;
      border-radius: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      gap: 4px;
    }
    button.tab {
      background: transparent;
      color: var(--muted);
      border: 0;
      padding: 7px 14px;
      border-radius: 7px;
      cursor: pointer;
      font-size: 12.5px;
      font-weight: 600;
      transition: background .15s, color .15s;
    }
    button.tab.active { color: #ffffff; background: var(--accent); }
    .copy-btn {
      background: var(--accent);
      color: #ffffff;
      border: 0;
      border-radius: 8px;
      padding: 7px 13px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .copy-btn:hover { filter: brightness(1.12); }
    pre {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      overflow-x: auto;
      font-size: 12.5px;
      line-height: 1.55;
      color: var(--text);
      margin: 0;
    }
    svg.chart {
      width: 100%;
      height: 270px;
      display: block;
      background: var(--surface-2);
      border-radius: 12px;
      border: 1px solid var(--border);
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <div class="logo-mark">C</div>
        <span class="brand-name">crushml</span>
        <span class="pill accent" id="backend-badge">loading</span>
      </div>
      <div class="header-right">
        <span class="meta-text" id="source-info"></span>
        <button class="icon-btn" onclick="toggleMode()" aria-label="Switch contrast mode" title="Switch display mode">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="4"></circle>
            <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>
          </svg>
        </button>
      </div>
    </div>
  </header>

  <main>
    <section class="bento-4">
      <div class="card highlight">
        <div class="kpi-label">Recommended Variant</div>
        <div class="kpi-val" id="kpi-rec">—</div>
        <div class="kpi-sub">Optimal size / accuracy frontier</div>
      </div>
      <div class="card">
        <div class="kpi-label">Size Footprint</div>
        <div class="kpi-val" id="kpi-size">—</div>
        <div class="kpi-sub" id="kpi-saved-sub">Serialized artifact</div>
      </div>
      <div class="card">
        <div class="kpi-label">Compression Ratio</div>
        <div class="kpi-val" id="kpi-ratio">—</div>
        <div class="kpi-sub" id="kpi-lat-sub">CPU per-sample p50</div>
      </div>
      <div class="card">
        <div class="kpi-label">Output Fidelity</div>
        <div class="kpi-val" id="kpi-fidelity">—</div>
        <div class="kpi-sub" id="kpi-flips-sub">Prediction flips</div>
      </div>
    </section>

    <section class="bento-2">
      <div class="card">
        <div class="section-head">
          <h2>Size vs. Fidelity Pareto Frontier</h2>
          <span class="meta-text">Top-left = smallest &amp; most faithful</span>
        </div>
        <svg id="pareto-svg" class="chart" viewBox="0 0 640 270"></svg>
        <div id="pareto-info" class="meta-text" style="margin-top:8px;min-height:18px;">Hover any point to inspect exact metrics.</div>
      </div>
      <div class="card">
        <div class="section-head">
          <h2>Footprint Comparison</h2>
          <span class="meta-text">Serialized KB</span>
        </div>
        <div id="size-bars"></div>
      </div>
    </section>

    <section class="card">
      <div class="section-head">
        <h2>Quantization Sweep Matrix</h2>
        <span class="pill" id="artifact-pill">4 precisions evaluated</span>
      </div>
      <div style="overflow-x:auto;"><table id="var-table"></table></div>
    </section>

    <section class="card">
      <div class="section-head">
        <div class="tabs">
          <button class="tab active" onclick="showCode('ts', this)">TypeScript (onnxruntime-web / Next.js)</button>
          <button class="tab" onclick="showCode('py', this)">Python (CPU / Edge)</button>
        </div>
        <button class="copy-btn" onclick="copyCode(this)">Copy Snippet</button>
      </div>
      <pre id="code-pre">loading...</pre>
    </section>

    <section class="card" id="flips-card">
      <div class="section-head">
        <h2>Sample Prediction Flips After Compression</h2>
      </div>
      <div style="overflow-x:auto;"><table id="flips-table"></table></div>
    </section>
  </main>

  <script>
    let DATA = null;
    let ACTIVE_LANG = 'ts';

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
      document.getElementById('kpi-saved-sub').textContent = `${rec.size_reduction_pct ?? 0}% disk reduction`;
      document.getElementById('kpi-ratio').textContent = `${DATA.compression_ratio}x smaller`;
      document.getElementById('kpi-lat-sub').textContent = `p50 latency: ${rec.p50_ms ?? '—'} ms`;
      document.getElementById('kpi-fidelity').textContent = rec.cosine_sim !== undefined ? `${rec.cosine_sim}` : '—';
      document.getElementById('kpi-flips-sub').textContent = `${rec.flipped_samples ?? 0} sample flips vs baseline`;
      document.getElementById('artifact-pill').textContent = `${DATA.variants.length} precisions evaluated`;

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
            return `<td><strong>${val}</strong> ${isRec?'<span class="pill solid" style="margin-left:6px;">recommended</span>':''}</td>`;
          }
          if (c === 'size_reduction_pct') return `<td>${val}%</td>`;
          return `<td>${val}</td>`;
        }).join('') + '</tr>';
      }).join('') + '</tbody>';
      document.getElementById('var-table').innerHTML = thead + tbody;
    }

    function renderSizeBars() {
      const vars = DATA.variants || [];
      const maxSz = Math.max(...vars.map(v => v.size_kb), 1);
      document.getElementById('size-bars').innerHTML = vars.map(v => {
        const w = Math.max(3, Math.round((v.size_kb / maxSz) * 100));
        return `<div class="bar-row"><span>${v.variant}</span><div class="bar-track"><div class="bar-fill" style="width:${w}%"></div></div><span>${v.size_kb} KB</span></div>`;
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

      const L = 62, R = 608, T = 30, B = 224;
      const W = R - L, H = B - T;
      const toX = (s) => L + ((xTransform(s) - xLo) / Math.max(xHi - xLo, 1e-6)) * W;
      const toY = (val) => B - ((val - minY) / spanY) * H;

      const isLight = document.documentElement.getAttribute('data-mode') === 'light';
      const gridColor = isLight ? 'rgba(10,8,9,0.09)' : 'rgba(255,255,255,0.09)';
      const axisColor = isLight ? 'rgba(10,8,9,0.22)' : 'rgba(255,255,255,0.22)';
      const labelColor = isLight ? '#2e2428' : '#e6dde1';
      const mutedColor = isLight ? '#6e5d64' : '#93868c';

      let out = `<text x="${L}" y="17" fill="${mutedColor}" font-size="11">${vars[0].accuracy !== null && vars[0].accuracy !== undefined ? 'Accuracy' : 'Cosine Sim'} vs. Size KB${useLog ? ' (log scale)' : ''}</text>`;

      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const yv = minY + frac * spanY;
        const py = B - frac * H;
        out += `<line x1="${L}" y1="${py.toFixed(1)}" x2="${R}" y2="${py.toFixed(1)}" stroke="${gridColor}" stroke-dasharray="3 3" />`;
        out += `<text x="${L - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-size="10.5">${yv.toFixed(3)}</text>`;
      }

      for (let i = 0; i <= 3; i++) {
        const frac = i / 3;
        const xvRaw = xLo + frac * (xHi - xLo);
        const kbVal = useLog ? Math.pow(10, xvRaw) : xvRaw;
        const px = L + frac * W;
        out += `<line x1="${px.toFixed(1)}" y1="${T}" x2="${px.toFixed(1)}" y2="${B}" stroke="${gridColor}" stroke-dasharray="3 3" />`;
        out += `<text x="${px.toFixed(1)}" y="${B + 16}" text-anchor="middle" fill="${mutedColor}" font-size="10.5">${kbVal >= 100 ? Math.round(kbVal) : kbVal.toFixed(1)} KB</text>`;
      }

      out += `<line x1="${L}" y1="${T}" x2="${L}" y2="${B}" stroke="${axisColor}" />`;
      out += `<line x1="${L}" y1="${B}" x2="${R}" y2="${B}" stroke="${axisColor}" />`;

      const points = vars.map((v, idx) => {
        const sz = Math.max(Number(v.size_kb) || 0.01, 0.01);
        const ym = Number(v.accuracy ?? v.cosine_sim ?? 0);
        return { v, idx, x: toX(sz), y: toY(ym), sz, ym };
      }).sort((a, b) => a.x - b.x);

      const linePts = points.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      out += `<polyline fill="none" stroke="rgba(190,18,60,0.55)" stroke-width="2" points="${linePts}" />`;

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
        const fill = isRec ? '#be123c' : (isLight ? '#0a0809' : '#ffffff');
        const halo = isRec ? `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="12" fill="rgba(190,18,60,0.22)" />` : '';

        out += `<line x1="${p.x.toFixed(1)}" y1="${p.y.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${(ly - 3).toFixed(1)}" stroke="${axisColor}" stroke-width="1" />`;
        out += `<g style="cursor:pointer" onmouseenter="showParetoInfo(${p.idx})">`;
        out += `${halo}<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="6.5" fill="${fill}" stroke="${isLight ? '#ffffff' : '#0f0d10'}" stroke-width="1.5" />`;
        out += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchorEnd ? 'end' : 'start'}" fill="${labelColor}" font-size="11" font-weight="${isRec ? '700' : '500'}">${p.v.variant} (${p.v.size_kb} KB)</text>`;
        out += `</g>`;
      });
      svg.innerHTML = out;
    }

    function showParetoInfo(idx) {
      const v = (DATA.variants || [])[idx];
      if (!v) return;
      const acc = v.accuracy !== null && v.accuracy !== undefined ? `acc ${v.accuracy}` : `cos ${v.cosine_sim}`;
      document.getElementById('pareto-info').textContent =
        `${v.variant} (${v.dtype}) · ${v.size_kb} KB (${v.size_reduction_pct}% saved) · ${acc} · p50 ${v.p50_ms} ms · ${v.flipped_samples} flips`;
    }

    function renderFlips() {
      const flips = DATA.flips || [];
      const tbl = document.getElementById('flips-table');
      if (!flips.length) {
        tbl.innerHTML = '<tr><td><span class="pill accent">0 prediction flips detected against baseline</span></td></tr>';
        return;
      }
      const cols = ['sample_id','true_label','baseline_pred','compressed_pred','baseline_conf','compressed_conf'];
      tbl.innerHTML = '<thead><tr>' + cols.map(c => `<th>${c.replace('_',' ')}</th>`).join('') + '</tr></thead><tbody>'
        + flips.map(f => '<tr>' + cols.map(c => `<td>${f[c]}</td>`).join('') + '</tr>').join('') + '</tbody>';
    }

    function showCode(kind, btn) {
      ACTIVE_LANG = kind;
      document.querySelectorAll('button.tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('code-pre').textContent = kind === 'ts' ? DATA.ts_snippet : DATA.python_snippet;
    }

    async function copyCode(btn) {
      const txt = document.getElementById('code-pre').textContent;
      try {
        await navigator.clipboard.writeText(txt);
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = 'Copy Snippet'; }, 1400);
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
