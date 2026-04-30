# ruff: noqa: E501
"""Standalone HTML renderer for the interactive VaR/CVaR report."""

from __future__ import annotations

import json
from typing import Any


def render_report(manifest: dict[str, Any]) -> str:
    """Render a standalone HTML document with embedded manifest data."""
    payload = json.dumps(manifest, separators=(",", ":"), sort_keys=True)
    payload = payload.replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__MANIFEST_JSON__", payload)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Interactive VaR/CVaR Report</title>
  <style>
    :root {
      color-scheme: dark;
      --ink: #e7eaee;
      --muted: #aab2bf;
      --line: #343b46;
      --panel: #1c2027;
      --surface: #242a33;
      --surface-soft: #2b313b;
      --band: #12161c;
      --accent: #78c6c8;
      --var: #8fa2ff;
      --cvar: #ef87ad;
      --pass: #3fa66b;
      --watch: #c98928;
      --fail: #d95d59;
      --missing: #7f8792;
    }
    * { box-sizing: border-box; }
    html { -webkit-text-size-adjust: 100%; }
    body {
      margin: 0;
      color: var(--ink);
      background: var(--band);
      font: 14px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      overflow-x: hidden;
    }
    header {
      background: #181c23;
      border-bottom: 1px solid var(--line);
      padding: 18px 28px 14px;
    }
    h1, h2, h3 { margin: 0; letter-spacing: 0; }
    h1 { font-size: 24px; }
    h2 { font-size: 18px; margin-bottom: 12px; }
    h3 { font-size: 15px; }
    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 18px;
      color: var(--muted);
      margin-top: 8px;
      font-size: 13px;
    }
    .controls {
      position: sticky;
      top: 0;
      z-index: 10;
      display: flex;
      align-items: center;
      gap: 18px;
      padding: 10px 28px;
      background: rgba(24, 28, 35, 0.94);
      border-bottom: 1px solid var(--line);
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
      backdrop-filter: blur(10px);
    }
    label { color: var(--muted); font-size: 12px; font-weight: 700; text-transform: uppercase; }
    select,
    button {
      min-width: 120px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--surface);
      padding: 7px 28px 7px 10px;
      color: var(--ink);
      font: inherit;
    }
    button {
      min-width: 98px;
      padding: 7px 12px;
      cursor: pointer;
    }
    button:hover,
    button:focus-visible {
      border-color: var(--accent);
      color: #ffffff;
    }
    .button-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .section-title-row {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 12px;
    }
    .section-title-row h2 { margin-bottom: 0; }
    .range-control {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 220px;
    }
    input[type="range"] {
      width: 170px;
      accent-color: var(--accent);
      cursor: pointer;
    }
    output {
      min-width: 38px;
      color: var(--ink);
      font-weight: 700;
      text-align: right;
    }
    main { padding: 20px 28px 36px; }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 18px;
      overflow: hidden;
    }
    .warning {
      border-color: rgba(201, 137, 40, 0.56);
      background: #2b2418;
      color: #f3d59a;
    }
    .summary-grid {
      display: grid;
      grid-template-columns: minmax(260px, 1.2fr) minmax(320px, 2fr);
      gap: 16px;
      align-items: start;
    }
    .recommendation {
      border-left: 4px solid var(--accent);
      background: #1a3033;
      padding: 12px;
      border-radius: 6px;
      font-size: 15px;
      margin-bottom: 14px;
    }
    .decision-note {
      color: var(--muted);
      margin: -4px 0 12px;
      max-width: 1160px;
    }
    .decision-matrix-section.is-compact .decision-note,
    .decision-matrix-section.is-compact .ranking-explorer {
      display: none;
    }
    .decision-note p {
      margin: 0 0 10px;
    }
    .decision-note code {
      color: var(--ink);
      font-size: 12px;
    }
    .decision-criteria {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));
      gap: 8px;
      margin: 10px 0;
    }
    .decision-rule {
      display: grid;
      grid-template-columns: 72px minmax(0, 1fr);
      gap: 10px;
      align-items: start;
      min-height: 118px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--surface);
      padding: 10px;
      color: var(--ink);
    }
    .decision-status {
      font-weight: 800;
    }
    .decision-rule span {
      color: var(--muted);
      font-size: 13px;
    }
    .decision-footnote {
      font-size: 13px;
    }
    .ranking-explorer {
      margin: 12px 0 14px;
    }
    .ranking-explorer-title {
      display: flex;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 8px;
    }
    .ranking-explorer-title h3 {
      font-size: 15px;
    }
    .ranking-explorer-title span {
      color: var(--muted);
      font-size: 12px;
    }
    .ranking-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }
    .ranking-panel {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #191e25;
      padding: 10px;
      min-height: 312px;
    }
    .ranking-panel h3 {
      font-size: 13px;
      margin-bottom: 4px;
    }
    .ranking-panel p {
      min-height: 38px;
      margin: 0 0 8px;
      color: var(--muted);
      font-size: 12px;
    }
    .ranking-chart {
      min-height: 226px;
      overflow-x: auto;
    }
    .ranking-chart svg {
      display: block;
      min-width: 100%;
    }
    .rank-mark {
      cursor: pointer;
    }
    .rank-mark rect {
      stroke: transparent;
      stroke-width: 2;
      transition: opacity 120ms ease, stroke 120ms ease;
    }
    .rank-mark:hover rect,
    .rank-mark[data-selected="true"] rect {
      stroke: #ffffff;
      opacity: 0.96;
    }
    .rank-mark text {
      pointer-events: none;
    }
    .ranking-row-selected {
      background: rgba(120, 198, 200, 0.14);
      outline: 1px solid rgba(120, 198, 200, 0.55);
      outline-offset: -1px;
    }
    .rank-tooltip {
      position: fixed;
      z-index: 80;
      max-width: 260px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #10141a;
      color: var(--ink);
      padding: 8px 9px;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.38);
      pointer-events: none;
      white-space: pre-line;
      font-size: 12px;
      line-height: 1.35;
    }
    .rank-tooltip[hidden] {
      display: none;
    }
    .status-pass { color: var(--pass); }
    .status-watch { color: var(--watch); }
    .status-fail { color: var(--fail); }
    .status-missing { color: var(--missing); }
    table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      background: var(--panel);
    }
    .table-scroll {
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }
    .table-scroll table { min-width: 800px; }
    th, td {
      padding: 8px 9px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
      overflow-wrap: break-word;
    }
    th {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      background: var(--surface-soft);
    }
    tbody tr:hover { background: rgba(120, 198, 200, 0.06); }
    .pill {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 64px;
      height: 24px;
      border-radius: 999px;
      color: white;
      font-size: 12px;
      font-weight: 700;
    }
    .Pass { background: var(--pass); }
    .Watch { background: var(--watch); }
    .Fail { background: var(--fail); }
    .Missing { background: var(--missing); }
    .chart {
      width: 100%;
      min-height: 260px;
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #191e25;
      padding: 10px;
    }
    .chart svg { color: var(--ink); }
    .chart line { stroke: var(--line); }
    .chart text { fill: var(--muted); }
    .chart-tall { min-height: 340px; }
    .chart-grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 14px;
      align-items: stretch;
    }
    .chart-block h3 { margin-bottom: 8px; }
    .legend { display: flex; gap: 14px; color: var(--muted); font-size: 12px; margin-bottom: 8px; }
    .leaderboard-note {
      color: var(--muted);
      margin: -4px 0 10px;
      max-width: 760px;
    }
    .swatch { display: inline-block; width: 11px; height: 11px; margin-right: 5px; border-radius: 2px; }
    .families {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
      gap: 16px;
    }
    .family-panel { margin: 0; }
    .model-card {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      margin-top: 12px;
      background: var(--surface);
    }
    .model-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
    }
    .assumption { color: var(--muted); margin: 7px 0 10px; }
    .metric-row {
      display: grid;
      grid-template-columns: repeat(3, minmax(86px, 1fr));
      gap: 8px;
      margin: 10px 0;
    }
    .metric {
      background: var(--surface-soft);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
    }
    .metric span { display: block; color: var(--muted); font-size: 12px; }
    .metric strong { display: block; font-size: 16px; margin-top: 2px; }
    .bar-row {
      display: grid;
      grid-template-columns: minmax(82px, 120px) 1fr minmax(62px, 80px);
      gap: 8px;
      align-items: center;
      margin: 7px 0;
      font-size: 13px;
    }
    .track {
      height: 10px;
      background: #151a21;
      border-radius: 999px;
      overflow: hidden;
    }
    .fill { height: 100%; background: var(--accent); }
    details {
      border-top: 1px solid var(--line);
      margin-top: 10px;
      padding-top: 8px;
    }
    summary { cursor: pointer; color: var(--accent); font-weight: 700; }
    .figure-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr));
      gap: 12px;
      margin-top: 10px;
    }
    figure { margin: 0; }
    figure img {
      display: block;
      width: 100%;
      max-height: 260px;
      object-fit: contain;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #eef1f4;
    }
    .figure-preview-trigger {
      display: block;
      width: 100%;
      min-width: 0;
      padding: 0;
      border: 0;
      border-radius: 6px;
      background: transparent;
      cursor: zoom-in;
    }
    .figure-preview-trigger:hover,
    .figure-preview-trigger:focus-visible {
      outline: 2px solid var(--accent);
      outline-offset: 2px;
    }
    .figure-preview-trigger img { pointer-events: none; }
    figcaption { color: var(--muted); font-size: 12px; margin-top: 4px; }
    body.preview-open { overflow: hidden; }
    .image-preview {
      position: fixed;
      inset: 0;
      z-index: 100;
      display: grid;
      place-items: center;
      padding: 24px;
      background: rgba(0, 0, 0, 0.78);
    }
    .image-preview[hidden] { display: none; }
    .image-preview-panel {
      position: relative;
      max-width: min(1180px, 96vw);
      max-height: 92vh;
    }
    .image-preview-panel img {
      display: block;
      max-width: 100%;
      max-height: 84vh;
      object-fit: contain;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #eef1f4;
      box-shadow: 0 18px 54px rgba(0, 0, 0, 0.42);
    }
    .image-preview-close {
      position: absolute;
      top: -14px;
      right: -14px;
      width: 36px;
      height: 36px;
      min-width: 36px;
      padding: 0;
      border-radius: 50%;
      background: var(--surface);
      font-weight: 800;
      line-height: 1;
    }
    .image-preview-caption {
      max-width: 100%;
      margin-top: 8px;
      color: var(--ink);
      text-align: center;
      font-size: 13px;
      overflow-wrap: anywhere;
    }
    @media (max-width: 780px) {
      header, .controls, main { padding-left: 14px; padding-right: 14px; }
      .summary-grid { grid-template-columns: 1fr; }
      .ranking-grid { grid-template-columns: 1fr; }
      .controls { align-items: flex-start; flex-direction: column; gap: 8px; }
      .metric-row { grid-template-columns: 1fr; }
    }
    @media (max-width: 640px) {
      header { padding-top: 14px; padding-bottom: 12px; }
      h1 { font-size: 22px; }
      main { padding-top: 14px; padding-bottom: 24px; }
      section { padding: 12px; margin-bottom: 14px; }
      .controls > div { width: 100%; }
      .range-control { min-width: 0; width: 100%; }
      input[type="range"],
      select { width: 100%; }
      .button-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); width: 100%; }
      button { width: 100%; min-width: 0; }
      .legend { flex-wrap: wrap; gap: 8px 12px; }
      .model-head { align-items: stretch; flex-direction: column; }
      .pill { align-self: flex-start; }
      .bar-row { grid-template-columns: minmax(0, 82px) minmax(72px, 1fr) minmax(54px, 72px); }
      .image-preview { padding: 12px; }
      .image-preview-close { top: 8px; right: 8px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Interactive VaR/CVaR Report</h1>
    <div class="meta" id="header-meta"></div>
  </header>
  <div class="controls">
    <div>
      <label for="confidence-slider">Confidence</label><br>
      <div class="range-control">
        <input id="confidence-slider" type="range" min="0" step="1">
        <output id="confidence-value" for="confidence-slider"></output>
      </div>
    </div>
    <div id="series-control" hidden>
      <label for="series-select">Series</label><br>
      <select id="series-select"></select>
    </div>
  </div>
  <main>
    <section class="warning" id="warning-section" hidden></section>
    <section class="decision-matrix-section" id="decision-matrix-section">
      <div class="section-title-row">
        <h2>Decision Matrix</h2>
        <div class="button-row">
          <button type="button" id="decision-matrix-toggle" aria-controls="decision-note ranking-explorer" aria-pressed="false">Compact view</button>
        </div>
      </div>
      <div class="decision-note" id="decision-note">
        <p>Status tiers are recalculated for the selected confidence level from coverage, independence, and tail-loss diagnostics. Within each tier, models are ranked by calibration gap, then pinball loss, then max(0, mean_tail_residual).</p>
        <div class="decision-criteria" aria-label="Status decision criteria">
          <div class="decision-rule">
            <strong class="decision-status status-missing">Missing</strong>
            <span>A required diagnostic is absent with no valid not-applicable reason. Missing models remain visible but are not ranked.</span>
          </div>
          <div class="decision-rule">
            <strong class="decision-status status-fail">Fail</strong>
            <span>Coverage p-value (Kupiec) is below 5% and the violation rate is above the expected rate. Independence and tail-loss tests do not trigger Fail — only Watch.</span>
          </div>
          <div class="decision-rule">
            <strong class="decision-status status-watch">Watch</strong>
            <span>Coverage p-value is between 5-10%, or independence/tail-loss p-values are below 5% (violation clustering or CVaR bias detected).</span>
          </div>
          <div class="decision-rule">
            <strong class="decision-status status-pass">Pass</strong>
            <span>No missing, fail, or watch rule fires: all applicable required p-values are at least 10%.</span>
          </div>
        </div>
        <p class="decision-footnote">Backtests use a 1-quarter-ahead design: at each step the model is fit on all prior quarters, then one quarter is simulated and predicted VaR is compared against the actual next-quarter portfolio loss. This produces independent observations suitable for coverage and independence testing, regardless of the portfolio horizon. Required p-values are <code>coverage_p_value</code>, <code>independence_p_value</code>, and <code>tail_loss_p_value</code>. Low-breach tests can be not applicable rather than missing: independence needs at least 3 backtest windows, 2 exceedances, and 2 non-exceedances; tail-loss needs at least 2 exceedances.</p>
      </div>
      <div class="ranking-explorer" id="ranking-explorer" aria-label="Ranking criteria explorer">
        <div class="ranking-explorer-title">
          <h3>Ranking Criteria Explorer</h3>
          <span>Sort order: status tier -> calibration gap -> pinball loss -> positive tail residual</span>
        </div>
        <div class="ranking-grid">
          <div class="ranking-panel">
            <h3>Step 1 - Status Tier</h3>
            <p>Only Kupiec coverage can trigger Fail. Christoffersen independence and McNeil-Frey tail-loss can raise Watch.</p>
            <div class="ranking-chart" id="ranking-status-chart"></div>
          </div>
          <div class="ranking-panel">
            <h3>Step 2 - Calibration Gap</h3>
            <p>|violation_rate - expected_violation_rate|. Smaller bars rank higher within each status tier.</p>
            <div class="ranking-chart" id="ranking-calibration-chart"></div>
          </div>
          <div class="ranking-panel">
            <h3>Step 3 - Mean Pinball Loss</h3>
            <p>Mean quantile loss across all backtest quarters. Smaller bars rank higher.</p>
            <div class="ranking-chart" id="ranking-pinball-chart"></div>
          </div>
          <div class="ranking-panel">
            <h3>Step 4 - Positive Tail Residual</h3>
            <p>max(0, mean(actual_loss - predicted_ES | violation)). Smaller bars rank higher.</p>
            <div class="ranking-chart" id="ranking-tail-residual-chart"></div>
          </div>
        </div>
      </div>
      <div class="recommendation" id="recommendation"></div>
      <div class="table-scroll" id="decision-matrix"></div>
    </section>
    <section>
      <h2>Risk Leaderboard</h2>
      <p class="leaderboard-note">
        <div>Ranks are assigned within status tiers: Pass, then Watch, then Fail.</div>
        <div>Missing models are shown without a rank.</div>
        <div>Within each tier, ranking uses calibration gap, then pinball loss, then positive tail residual.</div>
      </p>
      <div class="legend">
        <span><i class="swatch" style="background: var(--var)"></i>VaR</span>
        <span><i class="swatch" style="background: var(--cvar)"></i>CVaR</span>
      </div>
      <div class="chart" id="risk-chart"></div>
    </section>
    <section>
      <h2>Comparison Charts</h2>
      <div class="chart-grid">
        <div class="chart-block">
          <h3>CVaR Contribution By Model And Asset</h3>
          <div class="chart chart-tall" id="cvar-contribution-chart"></div>
        </div>
        <div class="chart-block">
          <h3>VaR Contribution By Model And Asset</h3>
          <div class="chart chart-tall" id="var-contribution-chart"></div>
        </div>
        <div class="chart-block">
          <h3>CVaR-VaR Tail Excess By Model</h3>
          <div class="chart" id="tail-excess-chart"></div>
        </div>
      </div>
      <details>
        <summary>Generated comparison artifact snapshots</summary>
        <div id="comparison-artifacts"></div>
      </details>
    </section>
    <section>
      <div class="section-title-row">
        <h2>Family Drilldowns</h2>
        <div class="button-row">
          <button type="button" id="expand-all-details">Expand all</button>
          <button type="button" id="collapse-all-details">Collapse all</button>
        </div>
      </div>
      <div class="families" id="family-panels"></div>
    </section>
  </main>
  <div class="rank-tooltip" id="rank-tooltip" hidden></div>
  <div id="image-preview" class="image-preview" hidden>
    <div class="image-preview-panel" role="dialog" aria-modal="true" aria-label="Expanded artifact image">
      <button type="button" class="image-preview-close" aria-label="Close expanded image" data-preview-close>X</button>
      <img id="image-preview-img" src="" alt="">
      <div id="image-preview-caption" class="image-preview-caption"></div>
    </div>
  </div>
  <script id="manifest-data" type="application/json">__MANIFEST_JSON__</script>
  <script>
    const manifest = JSON.parse(document.getElementById("manifest-data").textContent);
    const state = {
      confidence: confidenceKey(manifest.provenance.default_confidence),
      diagnosticsExpanded: true,
      decisionMatrixCompact: false,
      selectedRankingModelId: null
    };
    const confidenceGrid = manifest.provenance.confidence_grid.map((value) => {
      const key = confidenceKey(value);
      return { value: Number(value), key, label: Math.round(value * 100) + "%" };
    });
    const statusClass = { Pass: "Pass", Watch: "Watch", Fail: "Fail", Missing: "Missing" };
    const statusFill = {
      Pass: "var(--pass)",
      Watch: "var(--watch)",
      Fail: "var(--fail)",
      Missing: "var(--missing)"
    };
    const modelPalette = ["#78c6c8", "#ef87ad", "#d4b95f", "#9aa8ff", "#72b07d", "#d08adf", "#f09b64", "#8fc7e8"];

    function confidenceKey(value) { return Number(value).toFixed(2); }
    function confidenceIndex(key) {
      const index = confidenceGrid.findIndex((item) => item.key === key);
      return index >= 0 ? index : 0;
    }
    function pct(value) {
      return value === null || value === undefined ? "n/a" : (Number(value) * 100).toFixed(2) + "%";
    }
    function num(value) {
      return value === null || value === undefined ? "n/a" : Number(value).toFixed(4);
    }
    function pval(value) {
      return value === null || value === undefined ? "n/a" : Number(value).toFixed(3);
    }
    function esc(value) {
      return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[char]));
    }
    function metric(model) { return model.metrics_by_confidence[state.confidence]; }
    function leaderboard() { return manifest.leaderboard_by_confidence[state.confidence] || []; }
    function pp(value) {
      return value === null || value === undefined ? "n/a" : (Number(value) * 100).toFixed(2) + "pp";
    }
    function compactLabel(value, maxLength) {
      const raw = String(value ?? "");
      return raw.length > maxLength ? raw.slice(0, Math.max(0, maxLength - 3)) + "..." : raw;
    }
    function rankLabel(row) {
      return row.rank === null || row.rank === undefined ? "Unranked" : "Rank " + row.rank;
    }
    function positiveTailResidual(row) {
      const value = row.mean_tail_residual;
      return value === null || value === undefined ? null : Math.max(0, Number(value));
    }
    function statusColor(status) {
      return statusFill[status] || statusFill.Missing;
    }
    function rankingTooltip(row, metricLabel, metricValue) {
      return [
        row.method || row.model_id,
        rankLabel(row) + " | " + row.status,
        metricLabel + ": " + metricValue
      ].join("\n");
    }
    function rankingMarkAttrs(row, metricLabel, metricValue) {
      const selected = state.selectedRankingModelId === row.model_id ? "true" : "false";
      return [
        'class="rank-mark"',
        `data-ranking-model-id="${esc(row.model_id)}"`,
        `data-ranking-tooltip="${esc(rankingTooltip(row, metricLabel, metricValue))}"`,
        `data-selected="${selected}"`,
        'role="button"',
        'tabindex="0"'
      ].join(" ");
    }
    function setDiagnosticsExpanded(expanded) {
      state.diagnosticsExpanded = expanded;
      document.querySelectorAll("details.diagnostics-details").forEach((details) => {
        details.open = expanded;
      });
    }
    function syncDecisionMatrixMode() {
      const section = document.getElementById("decision-matrix-section");
      const toggle = document.getElementById("decision-matrix-toggle");
      if (!section || !toggle) {
        return;
      }
      section.classList.toggle("is-compact", state.decisionMatrixCompact);
      toggle.textContent = state.decisionMatrixCompact ? "Expanded view" : "Compact view";
      toggle.setAttribute("aria-pressed", state.decisionMatrixCompact ? "true" : "false");
    }
    function toggleDecisionMatrixMode() {
      state.decisionMatrixCompact = !state.decisionMatrixCompact;
      syncDecisionMatrixMode();
    }
    function figureMarkup(figure) {
      return `
        <figure>
          <button type="button" class="figure-preview-trigger" data-preview-trigger aria-label="Expand ${esc(figure.label)}">
            <img src="${esc(figure.data_uri)}" alt="${esc(figure.label)}">
          </button>
          <figcaption>${esc(figure.label)}</figcaption>
        </figure>
      `;
    }
    function openImagePreview(src, alt) {
      const imagePreview = document.getElementById("image-preview");
      const previewImage = document.getElementById("image-preview-img");
      const previewCaption = document.getElementById("image-preview-caption");
      previewImage.src = src;
      previewImage.alt = alt || "";
      previewCaption.textContent = alt || "";
      imagePreview.hidden = false;
      document.body.classList.add("preview-open");
      document.querySelector(".image-preview-close").focus();
    }
    function closeImagePreview() {
      const imagePreview = document.getElementById("image-preview");
      const previewImage = document.getElementById("image-preview-img");
      const previewCaption = document.getElementById("image-preview-caption");
      imagePreview.hidden = true;
      previewImage.removeAttribute("src");
      previewImage.alt = "";
      previewCaption.textContent = "";
      document.body.classList.remove("preview-open");
    }
    function setupImagePreview() {
      const imagePreview = document.getElementById("image-preview");
      imagePreview.addEventListener("click", (event) => {
        if (event.target.id === "image-preview-img") {
          return;
        }
        closeImagePreview();
      });
      document.addEventListener("click", (event) => {
        const trigger = event.target.closest("[data-preview-trigger]");
        if (!trigger) {
          return;
        }
        const image = trigger.querySelector("img");
        if (!image) {
          return;
        }
        openImagePreview(image.getAttribute("src"), image.getAttribute("alt"));
      });
      document.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && !imagePreview.hidden) {
          closeImagePreview();
        }
      });
    }
    function hideRankingTooltip() {
      const tooltip = document.getElementById("rank-tooltip");
      if (!tooltip) {
        return;
      }
      tooltip.hidden = true;
      tooltip.textContent = "";
    }
    function showRankingTooltip(event, text) {
      const tooltip = document.getElementById("rank-tooltip");
      if (!tooltip || !text) {
        return;
      }
      tooltip.textContent = text;
      tooltip.hidden = false;
      const margin = 14;
      const rect = tooltip.getBoundingClientRect();
      let left = event.clientX + margin;
      let top = event.clientY + margin;
      if (left + rect.width + 8 > window.innerWidth) {
        left = event.clientX - rect.width - margin;
      }
      if (top + rect.height + 8 > window.innerHeight) {
        top = event.clientY - rect.height - margin;
      }
      tooltip.style.left = Math.max(8, left) + "px";
      tooltip.style.top = Math.max(8, top) + "px";
    }
    function setSelectedRankingModel(modelId) {
      state.selectedRankingModelId = state.selectedRankingModelId === modelId ? null : modelId;
      render();
    }
    function setupRankingExplorer() {
      document.addEventListener("click", (event) => {
        const target = event.target.closest("[data-ranking-model-id]");
        if (!target || (!target.closest(".ranking-explorer") && !target.closest("#decision-matrix"))) {
          return;
        }
        setSelectedRankingModel(target.getAttribute("data-ranking-model-id"));
      });
      document.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") {
          return;
        }
        const target = event.target.closest("[data-ranking-model-id]");
        if (!target || (!target.closest(".ranking-explorer") && !target.closest("#decision-matrix"))) {
          return;
        }
        event.preventDefault();
        setSelectedRankingModel(target.getAttribute("data-ranking-model-id"));
      });
      document.addEventListener("pointermove", (event) => {
        const target = event.target.closest("[data-ranking-tooltip]");
        if (!target) {
          hideRankingTooltip();
          return;
        }
        showRankingTooltip(event, target.getAttribute("data-ranking-tooltip"));
      });
      document.addEventListener("pointerleave", hideRankingTooltip);
    }

    function renderHeader() {
      const p = manifest.provenance;
      document.getElementById("header-meta").innerHTML = [
        "Data " + esc(p.data_window.start) + " to " + esc(p.data_window.end),
        esc(p.data_window.observations) + " observations",
        esc(manifest.portfolio.horizon_quarters) + "-quarter horizon",
        "Private asset variant: " + esc(manifest.portfolio.private_asset_variant),
        "Git: " + esc(p.git_commit || "not recorded"),
        esc(p.timestamp)
      ].map((item) => "<span>" + item + "</span>").join("");
    }

    function setupControls() {
      const confidenceSlider = document.getElementById("confidence-slider");
      const confidenceValue = document.getElementById("confidence-value");
      function syncConfidenceControl() {
        const index = confidenceIndex(state.confidence);
        const item = confidenceGrid[index];
        confidenceSlider.value = String(index);
        confidenceValue.textContent = item.label;
        confidenceSlider.setAttribute("aria-valuetext", item.label);
      }
      confidenceSlider.max = Math.max(confidenceGrid.length - 1, 0);
      syncConfidenceControl();
      confidenceSlider.addEventListener("input", (event) => {
        const item = confidenceGrid[Number(event.target.value)];
        if (!item) {
          return;
        }
        state.confidence = item.key;
        syncConfidenceControl();
        render();
      });
      document.getElementById("expand-all-details").addEventListener("click", () => {
        setDiagnosticsExpanded(true);
      });
      document.getElementById("collapse-all-details").addEventListener("click", () => {
        setDiagnosticsExpanded(false);
      });
      document.getElementById("decision-matrix-toggle").addEventListener("click", () => {
        toggleDecisionMatrixMode();
      });
      syncDecisionMatrixMode();

      if ((manifest.series || []).length > 1) {
        const seriesControl = document.getElementById("series-control");
        const seriesSelect = document.getElementById("series-select");
        seriesControl.hidden = false;
        seriesSelect.innerHTML = manifest.series.map((series) => {
          return `<option value="${esc(series.id)}">${esc(series.label)}</option>`;
        }).join("");
      }
    }

    function renderWarnings() {
      const section = document.getElementById("warning-section");
      const warnings = manifest.warnings || [];
      section.hidden = warnings.length === 0;
      section.innerHTML = warnings.length === 0 ? "" : `
        <h2>Report Warnings</h2>
        <ul>${warnings.map((warning) => `<li>${esc(warning.message)}</li>`).join("")}</ul>
      `;
    }

    function renderStatusTierChart(rows) {
      const target = document.getElementById("ranking-status-chart");
      if (!rows.length) {
        target.textContent = "No model ranking data.";
        return;
      }
      const tiers = ["Pass", "Watch", "Fail", "Missing"];
      const byTier = new Map(tiers.map((tier) => [tier, []]));
      rows.forEach((row) => {
        const bucket = byTier.get(row.status) || byTier.get("Missing");
        bucket.push(row);
      });
      const columnWidth = 156;
      const rowHeight = 30;
      const maxCount = Math.max(...tiers.map((tier) => byTier.get(tier).length), 1);
      const width = Math.max(620, columnWidth * tiers.length + 16);
      const height = Math.max(226, 62 + maxCount * rowHeight);
      const blocks = tiers.map((tier, tierIndex) => {
        const x = 10 + tierIndex * columnWidth;
        const models = byTier.get(tier);
        const chips = models.map((row, rowIndex) => {
          const y = 42 + rowIndex * rowHeight;
          const label = (row.rank == null ? "" : "#" + row.rank + " ") + compactLabel(row.method || row.model_id, 18);
          return `
            <g ${rankingMarkAttrs(row, "Status tier", row.status)}>
              <rect x="${x}" y="${y}" width="${columnWidth - 18}" height="22" fill="${statusColor(row.status)}" rx="5"></rect>
              <text x="${x + 7}" y="${y + 15}" font-size="11" fill="#ffffff">${esc(label)}</text>
            </g>
          `;
        }).join("");
        return `
          <text x="${x}" y="16" font-size="12" font-weight="700" fill="var(--ink)">${esc(tier)}</text>
          <text x="${x + columnWidth - 18}" y="16" text-anchor="end" font-size="11" fill="var(--muted)">${models.length}</text>
          <rect x="${x}" y="24" width="${columnWidth - 18}" height="5" fill="${statusColor(tier)}" rx="2"></rect>
          ${chips || `<text x="${x}" y="56" font-size="11" fill="var(--muted)">None</text>`}
        `;
      }).join("");
      target.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="Status tier ranking chart">
          ${blocks}
        </svg>
      `;
    }

    function renderHorizontalRankingChart(targetId, metricLabel, valueFn, formatFn) {
      const target = document.getElementById(targetId);
      const rows = leaderboard();
      if (!rows.length) {
        target.textContent = "No model ranking data.";
        return;
      }
      const values = rows
        .map((row) => valueFn(row))
        .filter((value) => value !== null && value !== undefined && Number.isFinite(Number(value)))
        .map(Number);
      const maxValue = Math.max(...values, 0.001);
      const width = 660;
      const rowHeight = 26;
      const height = Math.max(226, 42 + rows.length * rowHeight);
      const left = 188;
      const right = 86;
      const top = 28;
      const barMax = width - left - right;
      const bars = rows.map((row, index) => {
        const rawValue = valueFn(row);
        const hasValue = rawValue !== null && rawValue !== undefined && Number.isFinite(Number(rawValue));
        const value = hasValue ? Number(rawValue) : null;
        const barWidth = value === null ? 0 : Math.max(value === 0 ? 2 : 3, (value / maxValue) * barMax);
        const y = top + index * rowHeight;
        const valueText = value === null ? "n/a" : formatFn(value);
        const label = compactLabel(rankLabel(row) + " " + (row.method || row.model_id), 27);
        return `
          <g ${rankingMarkAttrs(row, metricLabel, valueText)}>
            <text x="${left - 8}" y="${y + 11}" text-anchor="end" font-size="11" fill="var(--muted)">${esc(label)}</text>
            <rect x="${left}" y="${y}" width="${barWidth}" height="14" fill="${statusColor(row.status)}" rx="3"></rect>
            <text x="${left + barWidth + 6}" y="${y + 11}" font-size="11" fill="var(--muted)">${esc(valueText)}</text>
          </g>
        `;
      }).join("");
      target.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${esc(metricLabel)} ranking chart">
          <line x1="${left}" y1="18" x2="${width - right}" y2="18" stroke="var(--line)"></line>
          <text x="${left}" y="13" font-size="11" fill="var(--muted)">0</text>
          <text x="${width - right}" y="13" text-anchor="end" font-size="11" fill="var(--muted)">${esc(formatFn(maxValue))}</text>
          ${bars}
        </svg>
      `;
    }

    function renderRankingExplorer() {
      const rows = leaderboard();
      renderStatusTierChart(rows);
      renderHorizontalRankingChart(
        "ranking-calibration-chart",
        "Calibration gap",
        (row) => row.calibration_gap,
        pp
      );
      renderHorizontalRankingChart(
        "ranking-pinball-chart",
        "Mean pinball loss",
        (row) => row.mean_quantile_loss,
        num
      );
      renderHorizontalRankingChart(
        "ranking-tail-residual-chart",
        "Positive tail residual",
        positiveTailResidual,
        num
      );
    }

    function renderDecisionMatrix() {
      const rows = leaderboard();
      document.getElementById("recommendation").textContent =
        manifest.recommendations_by_confidence[state.confidence]?.text || "No recommendation.";
      const nw = 'style="white-space:nowrap;"';
      document.getElementById("decision-matrix").innerHTML = `
        <table style="table-layout:auto;min-width:1100px;">
          <thead>
            <tr>
              <th style="width:44px;">Rank</th>
              <th style="min-width:160px;">Model</th>
              <th style="min-width:130px;">Family</th>
              <th style="width:88px;">Status</th>
              <th style="width:76px;">VaR</th>
              <th style="width:76px;">CVaR</th>
              <th style="width:148px;">Violations / Expected</th>
              <th style="width:92px;">Calib. Gap</th>
              <th style="width:82px;">Kupiec p</th>
              <th style="width:108px;">Indep. p</th>
              <th style="width:108px;">Tail-Loss p</th>
              <th style="width:82px;">Pinball</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map((row) => {
              const vr = row.violation_rate;
              const evr = row.expected_violation_rate;
              const cg = row.calibration_gap;
              const mql = row.mean_quantile_loss;
              const exc = row.n_exceedances;
              const naWithCount = exc != null ? `n/a (${exc} exc.)` : "n/a";
              const selectedClass = state.selectedRankingModelId === row.model_id ? ' class="ranking-row-selected"' : "";
              return `
              <tr data-ranking-model-id="${esc(row.model_id)}"${selectedClass}>
                <td ${nw}>${row.rank ?? ""}</td>
                <td>${esc(row.model_id)}</td>
                <td ${nw}>${esc(row.family)}</td>
                <td><span class="pill ${statusClass[row.status]}">${esc(row.status)}</span></td>
                <td ${nw}>${pct(row.var)}</td>
                <td ${nw}>${pct(row.cvar)}</td>
                <td ${nw}>${vr != null && evr != null ? pct(vr) + " / " + pct(evr) : "n/a"}</td>
                <td ${nw}>${cg != null ? (Number(cg) * 100).toFixed(2) + "pp" : "n/a"}</td>
                <td ${nw}>${pval(row.coverage_p_value)}</td>
                <td ${nw}>${row.independence_p_value != null ? pval(row.independence_p_value) : naWithCount}</td>
                <td ${nw}>${row.tail_loss_p_value != null ? pval(row.tail_loss_p_value) : naWithCount}</td>
                <td ${nw}>${mql != null ? Number(mql).toFixed(4) : "n/a"}</td>
              </tr>
            `}).join("")}
          </tbody>
        </table>
      `;
    }

    function renderRiskChart() {
      const rows = leaderboard().filter((row) => row.status !== "Missing");
      if (!rows.length) {
        document.getElementById("risk-chart").textContent = "No complete risk metrics.";
        return;
      }
      const width = Math.max(820, rows.length * 142);
      const height = 250;
      const base = 178;
      const maxValue = Math.max(...rows.map((row) => row.cvar), 0.001);
      const group = width / rows.length;
      const bars = rows.map((row, index) => {
        const x = index * group + group * 0.22;
        const barWidth = Math.max(18, group * 0.18);
        const center = x + barWidth + 2;
        const rankLabel = row.rank === null || row.rank === undefined ? "Unranked" : "Rank " + row.rank;
        const varHeight = Math.max(2, row.var / maxValue * 135);
        const cvarHeight = Math.max(2, row.cvar / maxValue * 135);
        return `
          <text x="${center}" y="18" text-anchor="middle" font-size="11" font-weight="700">${esc(rankLabel + " | " + row.status)}</text>
          <rect x="${x}" y="${base - varHeight}" width="${barWidth}" height="${varHeight}" fill="var(--var)" rx="2"></rect>
          <rect x="${x + barWidth + 4}" y="${base - cvarHeight}" width="${barWidth}" height="${cvarHeight}" fill="var(--cvar)" rx="2"></rect>
          <text x="${center}" y="${base - cvarHeight - 6}" text-anchor="middle" font-size="11">${pct(row.cvar)}</text>
          <text x="${center}" y="${base + 18}" transform="rotate(24 ${center} ${base + 18})" font-size="11">${esc(row.method)}</text>
        `;
      }).join("");
      document.getElementById("risk-chart").innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="Risk leaderboard ordered by status tier, calibration gap, pinball loss, and positive tail residual">
          <line x1="20" y1="${base}" x2="${width - 20}" y2="${base}" stroke="var(--line)"></line>
          ${bars}
        </svg>
      `;
    }

    function activeModels() {
      const byId = new Map(manifest.models.map((model) => [model.model_id, model]));
      return leaderboard()
        .filter((row) => row.status !== "Missing")
        .map((row) => byId.get(row.model_id))
        .filter(Boolean);
    }

    function contributionValue(rows, assetId) {
      const row = (rows || []).find((item) => item.asset === assetId);
      return row ? Number(row.contribution) : 0;
    }

    function renderContributionComparisonChart(targetId, contributionKey) {
      const target = document.getElementById(targetId);
      const models = activeModels();
      const assets = manifest.portfolio.assets || [];
      if (!models.length || !assets.length) {
        target.textContent = "No complete contribution metrics.";
        return;
      }

      const values = [];
      models.forEach((model) => {
        const rows = metric(model)?.[contributionKey] || [];
        assets.forEach((asset) => values.push(contributionValue(rows, asset.asset)));
      });
      const minValue = Math.min(0, ...values);
      const maxValue = Math.max(0.001, ...values);
      const domain = Math.max(maxValue - minValue, 0.001);
      const width = Math.max(760, assets.length * Math.max(150, models.length * 28 + 96));
      const height = 330;
      const plotLeft = 58;
      const plotRight = 24;
      const plotTop = 24;
      const plotBottom = 82;
      const plotWidth = width - plotLeft - plotRight;
      const plotHeight = height - plotTop - plotBottom;
      const zeroY = plotTop + ((maxValue - 0) / domain) * plotHeight;
      const group = plotWidth / Math.max(assets.length, 1);
      const barWidth = Math.max(7, Math.min(22, (group * 0.72) / Math.max(models.length, 1) - 2));
      const legend = models.map((model, index) => `
        <span><i class="swatch" style="background:${modelPalette[index % modelPalette.length]}"></i>${esc(model.method)}</span>
      `).join("");
      const bars = assets.map((asset, assetIndex) => {
        const center = plotLeft + assetIndex * group + group / 2;
        const groupLeft = plotLeft + assetIndex * group + group * 0.14;
        const assetRows = models.map((model, modelIndex) => {
          const value = contributionValue(metric(model)?.[contributionKey], asset.asset);
          const y = plotTop + ((maxValue - value) / domain) * plotHeight;
          const barHeight = value === 0 ? 0 : Math.max(2, Math.abs(zeroY - y));
          const x = groupLeft + modelIndex * (barWidth + 3);
          const rectY = Math.min(y, zeroY);
          return `
            <rect x="${x}" y="${rectY}" width="${barWidth}" height="${barHeight}" fill="${modelPalette[modelIndex % modelPalette.length]}" rx="2"></rect>
          `;
        }).join("");
        return `
          ${assetRows}
          <text x="${center}" y="${height - 54}" text-anchor="middle" transform="rotate(20 ${center} ${height - 54})" font-size="11">${esc(asset.display_name || asset.asset)}</text>
        `;
      }).join("");

      target.innerHTML = `
        <div class="legend">${legend}</div>
        <svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img">
          <line x1="${plotLeft}" y1="${zeroY}" x2="${width - plotRight}" y2="${zeroY}" stroke="var(--line)"></line>
          <line x1="${plotLeft}" y1="${plotTop}" x2="${plotLeft}" y2="${height - plotBottom}" stroke="var(--line)"></line>
          <text x="${plotLeft - 8}" y="${plotTop + 5}" text-anchor="end" font-size="11">${pct(maxValue)}</text>
          <text x="${plotLeft - 8}" y="${zeroY + 4}" text-anchor="end" font-size="11">0%</text>
          <text x="${plotLeft - 8}" y="${height - plotBottom}" text-anchor="end" font-size="11">${pct(minValue)}</text>
          ${bars}
        </svg>
      `;
    }

    function renderTailExcessChart() {
      const target = document.getElementById("tail-excess-chart");
      const rows = leaderboard().filter((row) => row.status !== "Missing");
      if (!rows.length) {
        target.textContent = "No complete tail metrics.";
        return;
      }
      const width = Math.max(760, rows.length * 126);
      const height = 240;
      const base = 166;
      const maxValue = Math.max(...rows.map((row) => row.tail_excess_loss), 0.001);
      const group = width / rows.length;
      const bars = rows.map((row, index) => {
        const x = index * group + group * 0.30;
        const barWidth = Math.max(22, group * 0.24);
        const barHeight = Math.max(2, row.tail_excess_loss / maxValue * 126);
        return `
          <rect x="${x}" y="${base - barHeight}" width="${barWidth}" height="${barHeight}" fill="${modelPalette[index % modelPalette.length]}" rx="2"></rect>
          <text x="${x + barWidth / 2}" y="${base - barHeight - 6}" text-anchor="middle" font-size="11">${pct(row.tail_excess_loss)}</text>
          <text x="${x}" y="${base + 18}" transform="rotate(24 ${x} ${base + 18})" font-size="11">${esc(row.method)}</text>
        `;
      }).join("");
      target.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img">
          <line x1="20" y1="${base}" x2="${width - 20}" y2="${base}" stroke="var(--line)"></line>
          ${bars}
        </svg>
      `;
    }

    function renderComparisonCharts() {
      renderContributionComparisonChart("cvar-contribution-chart", "cvar_contributions");
      renderContributionComparisonChart("var-contribution-chart", "var_contributions");
      renderTailExcessChart();
    }

    function renderComparisonArtifacts() {
      const target = document.getElementById("comparison-artifacts");
      const figures = manifest.comparison_figures || [];
      target.innerHTML = figures.length ? `
        <div class="figure-grid">
          ${figures.map((figure) => figureMarkup(figure)).join("")}
        </div>
      ` : '<p class="assumption">No generated comparison figures.</p>';
    }

    function contributionBars(rows) {
      const maxAbs = Math.max(...rows.map((row) => Math.abs(row.contribution)), 0.001);
      return rows.map((row) => {
        const width = Math.min(100, Math.abs(row.contribution) / maxAbs * 100);
        const color = row.contribution >= 0 ? "var(--accent)" : "var(--watch)";
        return `
          <div class="bar-row">
            <div>${esc(row.display_name)}</div>
            <div class="track"><div class="fill" style="width:${width}%; background:${color};"></div></div>
            <div>${pct(row.contribution)}</div>
          </div>
        `;
      }).join("");
    }

    function diagnosticTable(diagnostics) {
      const vr = diagnostics.violation_rate;
      const evr = diagnostics.expected_violation_rate;
      const cg = diagnostics.calibration_gap;
      const mtr = diagnostics.mean_tail_residual;
      const mql = diagnostics.mean_quantile_loss;
      return `
        <div class="table-scroll">
          <table>
            <thead><tr><th>Diagnostic</th><th>Value</th><th style="color:var(--muted);font-size:12px;">Interpretation</th></tr></thead>
            <tbody>
              <tr><td>Backtest windows</td><td>${esc(diagnostics.n_backtest ?? 0)}</td><td></td></tr>
              <tr><td>VaR exceedances</td><td>${esc(diagnostics.n_exceedances ?? 0)}</td><td></td></tr>
              <tr><td>Violation rate</td><td>${vr != null ? pct(vr) : "n/a"}</td><td>Target: ${evr != null ? pct(evr) : "n/a"}</td></tr>
              <tr><td>Calibration gap</td><td>${cg != null ? (Number(cg) * 100).toFixed(2) + "pp" : "n/a"}</td><td>|actual - expected|; lower = more accurate</td></tr>
              <tr><td>Kupiec p-value</td><td>${pval(diagnostics.coverage_p_value)}</td><td>H₀: correct coverage; p ≥ 0.10 = pass</td></tr>
              <tr><td>Christoffersen p-value</td><td>${pval(diagnostics.independence_p_value)}</td><td>H₀: violations independent; p ≥ 0.10 = pass</td></tr>
              <tr><td>McNeil-Frey p-value</td><td>${pval(diagnostics.tail_loss_p_value)}</td><td>H₀: CVaR unbiased; p ≥ 0.10 = pass</td></tr>
              <tr><td>Mean tail residual</td><td>${mtr != null ? Number(mtr).toFixed(4) : "n/a"}</td><td>Avg CVaR shortfall on exceedances; lower = less ES bias</td></tr>
              <tr><td>Pinball (quantile) loss</td><td>${mql != null ? Number(mql).toFixed(4) : "n/a"}</td><td>Proper scoring rule; lower = better probabilistic forecast</td></tr>
            </tbody>
          </table>
        </div>
      `;
    }

    function renderFamilyPanels() {
      const families = [...new Set(manifest.models.map((model) => model.family))].sort();
      document.getElementById("family-panels").innerHTML = families.map((family) => {
        const cards = manifest.models
          .filter((model) => model.family === family)
          .sort((a, b) => (metric(a).rank ?? 999) - (metric(b).rank ?? 999))
          .map((model) => {
            const m = metric(model);
            const figures = (model.figures || []).map((figure) => figureMarkup(figure)).join("");
            return `
              <div class="model-card">
                <div class="model-head">
                  <div>
                    <h3>${esc(model.method)}</h3>
                    <div class="assumption">${esc(model.key_assumption)}</div>
                  </div>
                  <span class="pill ${statusClass[m.status]}">${esc(m.status)}</span>
                </div>
                <div class="metric-row">
                  <div class="metric"><span>VaR</span><strong>${pct(m.var)}</strong></div>
                  <div class="metric"><span>CVaR</span><strong>${pct(m.cvar)}</strong></div>
                  <div class="metric"><span>Tail Count</span><strong>${esc(m.tail_count)}</strong></div>
                </div>
                <div><strong>CVaR Contributions</strong></div>
                ${contributionBars(m.cvar_contributions)}
                <details class="diagnostics-details"${state.diagnosticsExpanded ? " open" : ""}>
                  <summary>Diagnostics and artifacts</summary>
                  <p class="assumption">${esc((m.status_reasons || []).join("; "))}</p>
                  ${diagnosticTable(m.diagnostics || {})}
                  ${figures ? `<div class="figure-grid">${figures}</div>` : ""}
                </details>
              </div>
            `;
          }).join("");
        return `<section class="family-panel"><h2>${esc(family)}</h2>${cards}</section>`;
      }).join("");
    }

    function render() {
      renderWarnings();
      renderRankingExplorer();
      renderDecisionMatrix();
      renderRiskChart();
      renderComparisonCharts();
      renderFamilyPanels();
    }

    renderHeader();
    setupControls();
    setupImagePreview();
    setupRankingExplorer();
    renderComparisonArtifacts();
    render();
  </script>
</body>
</html>
"""
