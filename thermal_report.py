"""
HTML report generation for ThermalSim.

This module generates a modern, print-friendly, self-contained HTML report
summarizing thermal and electro-thermal simulation results, including static
visualizations, an interactive heatmap/ROI viewer, an inline transient SVG
chart, a stackup cross-section diagram, and editable self-saving engineering
documentation notes.
"""

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
import mimetypes
import os
import re
import secrets
import tempfile
import threading


REPORT_STYLE = """
<style>
  :root {
    color-scheme: light;
    --bg: #f5f7fa;
    --panel: #ffffff;
    --alt: #f8fafc;
    --ink: #0f172a;
    --muted: #526071;
    --line: #dde3ea;
    --strong: #b8c4d0;
    --accent: #0f5ea8;
    --accent-soft: #edf5fc;
    --accent-border: #bdd6ef;
    --thermal: #c2410c;
    --thermal-soft: #fff7ed;
    --thermal-border: #fed7aa;
    --ok: #15803d;
    --ok-soft: #ecfdf3;
    --ok-border: #bbf7d0;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --warn-border: #fde68a;
    --danger: #b91c1c;
    --danger-soft: #fef2f2;
    --danger-border: #fecaca;
    --shadow: 0 1px 2px rgba(15, 23, 42, .04), 0 6px 20px rgba(15, 23, 42, .04);
    --radius: 14px;
    --mono: 'Cascadia Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace;
    --sans: 'Inter', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: linear-gradient(180deg, #e9eff6 0%, var(--bg) 240px);
    color: var(--ink);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  .report-shell {
    max-width: 1400px;
    margin: 0 auto;
    padding: 20px 24px 48px;
  }

  /* Header & Actions */
  .report-header {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 20px 24px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 20px;
  }
  .header-main { min-width: 0; flex: 1; }
  .eyebrow-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    margin-bottom: 8px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: .75rem;
    font-weight: 600;
    letter-spacing: .02em;
    border: 1px solid var(--line);
    background: var(--alt);
    color: var(--muted);
  }
  .pill--accent { background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); }
  .pill--thermal { background: var(--thermal-soft); border-color: var(--thermal-border); color: var(--thermal); }
  .pill--ok { background: var(--ok-soft); border-color: var(--ok-border); color: var(--ok); }
  .pill--warn { background: var(--warn-soft); border-color: var(--warn-border); color: var(--warn); }
  .pill--danger { background: var(--danger-soft); border-color: var(--danger-border); color: var(--danger); }

  .report-title {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 750;
    letter-spacing: -.02em;
    line-height: 1.15;
    color: var(--ink);
  }
  .report-subtitle {
    margin: 6px 0 0;
    color: var(--muted);
    font-size: .94rem;
    max-width: 780px;
  }
  .header-side {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 10px;
    flex-shrink: 0;
  }
  .report-meta {
    color: var(--muted);
    font-size: .84rem;
    text-align: right;
    line-height: 1.45;
  }
  .report-meta strong { color: var(--ink); font-weight: 600; }

  .report-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: flex-end;
  }
  .btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font: inherit;
    font-size: .84rem;
    font-weight: 600;
    padding: 7px 12px;
    border-radius: 9px;
    border: 1px solid var(--strong);
    background: #fff;
    color: var(--ink);
    cursor: pointer;
    transition: background .15s, border-color .15s, color .15s;
  }
  .btn:hover { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  .btn--primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn--primary:hover { background: #0c4d8a; border-color: #0c4d8a; color: #fff; }
  .btn--sm { padding: 4px 9px; font-size: .78rem; border-radius: 7px; }
  .btn--ghost { border-color: var(--line); color: var(--muted); background: var(--alt); }
  .btn--ghost:hover { color: var(--accent); border-color: var(--accent-border); background: var(--accent-soft); }

  .dirty-badge {
    display: none;
    align-items: center;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: .72rem;
    font-weight: 700;
    background: var(--warn-soft);
    border: 1px solid var(--warn-border);
    color: var(--warn);
  }
  .dirty-badge.is-visible { display: inline-flex; }

  /* Sticky Navigation */
  .report-nav {
    position: sticky;
    top: 8px;
    z-index: 30;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    padding: 8px 12px;
    margin-bottom: 18px;
    background: rgba(255, 255, 255, .92);
    backdrop-filter: blur(8px);
    border: 1px solid var(--line);
    border-radius: 12px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, .06);
  }
  .report-nav a {
    text-decoration: none;
    color: var(--muted);
    font-size: .84rem;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 8px;
    transition: background .15s, color .15s;
  }
  .report-nav a[aria-current], .report-nav a:hover { background: var(--accent-soft); color: var(--accent); }
  .nav-status { margin-left: auto; font-size: .78rem; color: var(--muted); }

  /* Section Cards */
  .section-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 20px 22px;
    margin-bottom: 18px;
    scroll-margin-top: 66px;
  }
  .section-card.compact { padding: 16px 20px; }
  .section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--line);
  }
  .section-title {
    margin: 0;
    font-size: 1.15rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 9px;
    color: var(--ink);
  }
  .section-title--sub {
    font-size: 1rem;
    margin: 0 0 10px;
    padding-bottom: 0;
    border-bottom: none;
  }
  .section-accent-bar {
    width: 4px;
    height: 18px;
    border-radius: 4px;
    background: var(--accent);
    flex-shrink: 0;
  }
  .section-accent-bar--thermal { background: var(--thermal); }
  .section-note, .small { color: var(--muted); font-size: .9rem; }
  .section-note { margin: 0 0 14px; }
  .print-only { display: none !important; }

  /* Two-Tier Summary */
  .hero-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(245px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .summary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
  }
  .metric-card {
    border: 1px solid var(--line);
    border-radius: 12px;
    background: linear-gradient(180deg, #fff 0%, var(--alt) 100%);
    padding: 13px 15px;
    min-height: 86px;
  }
  .metric-card--featured {
    border-color: var(--accent-border);
    background: linear-gradient(180deg, #f8fbff 0%, var(--accent-soft) 100%);
  }
  .metric-card--thermal {
    border-color: var(--thermal-border);
    background: linear-gradient(180deg, #fffaf5 0%, var(--thermal-soft) 100%);
  }
  .metric-card--warn {
    border-color: var(--warn-border);
    background: linear-gradient(180deg, #fffdf5 0%, var(--warn-soft) 100%);
  }
  .metric-label {
    margin: 0 0 5px;
    font-size: .76rem;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .05em;
  }
  .metric-value {
    margin: 0;
    font-size: 1.32rem;
    font-weight: 750;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    overflow-wrap: anywhere;
  }
  .metric-card--featured .metric-value,
  .metric-card--thermal .metric-value { font-size: 1.48rem; }
  .metric-detail {
    margin: 6px 0 0;
    font-size: .83rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
  }

  .meta-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px 18px;
    padding: 12px 15px;
    border: 1px solid var(--line);
    border-radius: 12px;
    background: var(--alt);
  }
  .meta-item { min-width: 0; }
  .meta-item__k {
    font-size: .74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .04em;
    color: var(--muted);
  }
  .meta-item__v {
    font-size: .9rem;
    font-weight: 600;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
  }
  .meta-item__sub {
    font-size: .79rem;
    color: var(--muted);
    overflow-wrap: anywhere;
  }

  /* Engineering Notes */
  .notes-meta-line {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 10px;
    font-size: .85rem;
    color: var(--muted);
  }
  .notes-meta-line strong { color: var(--ink); }
  .notes-rendered {
    font-size: .95rem;
    color: var(--ink);
  }
  .notes-rendered h1, .notes-rendered h2, .notes-rendered h3 {
    margin: 14px 0 6px;
    line-height: 1.25;
  }
  .notes-rendered h1:first-child,
  .notes-rendered h2:first-child,
  .notes-rendered h3:first-child { margin-top: 0; }
  .notes-rendered h1 { font-size: 1.25rem; }
  .notes-rendered h2 { font-size: 1.1rem; }
  .notes-rendered h3 { font-size: 1rem; color: var(--accent); }
  .notes-rendered p { margin: 0 0 10px; }
  .notes-rendered ul, .notes-rendered ol { margin: 0 0 10px; padding-left: 22px; }
  .notes-rendered li { margin: 3px 0; }
  .notes-rendered code {
    font-family: var(--mono);
    font-size: .85em;
    background: var(--alt);
    border: 1px solid var(--line);
    border-radius: 5px;
    padding: 1px 5px;
  }
  .notes-rendered hr { border: 0; border-top: 1px solid var(--line); margin: 12px 0; }
  .notes-empty {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 15px;
    border: 1px dashed var(--strong);
    border-radius: 10px;
    background: var(--alt);
    color: var(--muted);
    font-size: .9rem;
  }

  .notes-editor {
    display: none;
    margin-top: 12px;
    border: 1px solid var(--accent-border);
    border-radius: 12px;
    background: #fafcff;
    padding: 14px;
  }
  body.is-editing-notes .notes-editor { display: block; }
  .notes-fields-row {
    display: grid;
    grid-template-columns: 2fr 1fr 1fr;
    gap: 10px;
    margin-bottom: 10px;
  }
  .field-group label {
    display: block;
    font-size: .76rem;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .04em;
    margin-bottom: 4px;
  }
  .field-group input, .notes-textarea {
    width: 100%;
    font: inherit;
    font-size: .9rem;
    padding: 7px 10px;
    border: 1px solid var(--strong);
    border-radius: 8px;
    background: #fff;
    color: var(--ink);
  }
  .md-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
  }
  .notes-split {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  .notes-textarea {
    min-height: 210px;
    resize: vertical;
    font-family: var(--mono);
    font-size: .85rem;
    line-height: 1.5;
  }
  .notes-preview-box {
    border: 1px solid var(--line);
    border-radius: 8px;
    background: #fff;
    padding: 10px 12px;
    min-height: 210px;
    max-height: 360px;
    overflow-y: auto;
  }
  .notes-editor-footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 10px;
  }

  /* Per-section quick notes */
  .section-note-box { margin-top: 14px; }
  .section-note-callout {
    display: none;
    padding: 10px 14px;
    border-left: 3px solid var(--accent);
    background: var(--accent-soft);
    border-radius: 0 9px 9px 0;
    font-size: .9rem;
  }
  .section-note-callout.has-content { display: block; }
  .section-note-editor { display: none; margin-top: 8px; }
  .section-note-box.is-open .section-note-editor,
  body.is-editing-notes .section-note-editor { display: block; }
  .section-note-editor textarea {
    width: 100%;
    min-height: 68px;
    font: inherit;
    font-size: .86rem;
    padding: 8px 10px;
    border: 1px solid var(--strong);
    border-radius: 8px;
    resize: vertical;
    background: #fff;
  }

  /* Grids & Images */
  .details-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 20px;
    align-items: start;
  }
  .image-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  .image-card {
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 13px;
    background: #fff;
  }
  .image-card__head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 4px;
  }
  .image-card h3 { margin: 0; font-size: 1rem; }
  .image-caption { margin: 0 0 10px; color: var(--muted); font-size: .88rem; }
  .image-link { display: block; cursor: zoom-in; }
  .image-link img {
    width: 100%;
    height: auto;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: #fff;
    display: block;
  }
  .image-actions {
    margin-top: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .image-actions a, .snapshot-link, .inline-link {
    color: var(--accent);
    font-size: .86rem;
    font-weight: 600;
    text-decoration: none;
  }
  .image-actions a:hover, .snapshot-link:hover, .inline-link:hover { text-decoration: underline; }

  /* Tables */
  .table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 0;
    font-size: .89rem;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    border-bottom: 1px solid var(--line);
    border-right: 1px solid #edf1f5;
    padding: 8px 10px;
    text-align: left;
    vertical-align: top;
  }
  th:last-child, td:last-child { border-right: none; }
  tr:last-child td { border-bottom: none; }
  th {
    background: #f1f5f9;
    font-weight: 700;
    font-size: .82rem;
    color: #334155;
    white-space: nowrap;
  }
  tbody tr:nth-child(even) td { background: #fafbfd; }
  tbody tr:hover td { background: #f3f8fd; }
  .mono { font-family: var(--mono); font-size: .86rem; }

  /* Warnings & Collapsibles */
  .warning-list {
    border: 1px solid var(--danger-border);
    background: var(--danger-soft);
    color: var(--danger);
    border-radius: 12px;
    padding: 12px 15px;
    margin: 0 0 14px;
  }
  .warning-list ul { margin: 6px 0 0 18px; padding: 0; }
  .warning-list li { margin: 3px 0; }

  details {
    border: 1px solid var(--line);
    border-radius: 12px;
    background: #fff;
    margin-top: 12px;
    overflow: hidden;
  }
  details summary {
    cursor: pointer;
    list-style: none;
    padding: 11px 14px;
    font-weight: 700;
    font-size: .92rem;
    background: #f6f8fb;
    border-bottom: 1px solid transparent;
  }
  details[open] summary { border-bottom-color: var(--line); }
  details summary::-webkit-details-marker { display: none; }
  .details-body { padding: 14px; }
  pre {
    margin: 0;
    padding: 12px;
    background: #0f1720;
    color: #dde7ef;
    border-radius: 10px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: .82rem;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .spacer { height: 16px; }
  .spacer-sm { height: 12px; }

  /* Interactive Heatmap Viewer */
  .viewer-shell { display: grid; grid-template-columns: 1fr; gap: 16px; }
  .viewer-panel {
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
    background: linear-gradient(180deg, #fff 0%, #f9fbfd 100%);
  }
  .viewer-controls {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-bottom: 10px;
  }
  .viewer-controls label { font-size: .88rem; font-weight: 600; color: var(--muted); }
  .viewer-controls select, .viewer-controls button {
    font: inherit;
    font-size: .88rem;
    border: 1px solid var(--strong);
    border-radius: 9px;
    background: #fff;
    color: var(--ink);
    padding: 6px 10px;
  }
  .viewer-controls button { cursor: pointer; font-weight: 600; }
  .viewer-controls button:hover { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  .viewer-toggle {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 10px;
    border: 1px solid var(--line);
    border-radius: 9px;
    background: #fff;
    color: var(--ink);
    font-weight: 500;
  }
  .viewer-toggle input { margin: 0; }
  .viewer-help { margin: 0 0 10px; color: var(--muted); font-size: .88rem; }
  .legend-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 12px; }
  .legend-bar {
    flex: 1;
    height: 11px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: linear-gradient(90deg, #0b0c32 0%, #420a68 18%, #781c6d 36%, #bb3754 56%, #ec6824 76%, #f6d645 100%);
  }
  .legend-labels {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    color: var(--muted);
    font-size: .83rem;
    font-variant-numeric: tabular-nums;
    min-width: 150px;
  }
  .viewer-canvas-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 12px;
    border-radius: 12px;
    border: 1px solid var(--line);
    background:
      linear-gradient(45deg, #eef2f6 25%, transparent 25%),
      linear-gradient(-45deg, #eef2f6 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #eef2f6 75%),
      linear-gradient(-45deg, transparent 75%, #eef2f6 75%);
    background-size: 20px 20px;
    background-position: 0 0, 0 10px, 10px -10px, -10px 0;
    min-height: 240px;
  }
  .viewer-canvas-stage {
    position: relative;
    display: inline-block;
    line-height: 0;
    max-width: 100%;
    border-radius: 6px;
    overflow: hidden;
    box-shadow: 0 4px 16px rgba(15, 23, 42, .12);
  }
  #heatmap-canvas {
    display: block;
    width: 100%;
    height: auto;
    image-rendering: pixelated;
    cursor: crosshair;
  }
  #roi-overlay {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .viewer-tooltip {
    position: fixed;
    z-index: 60;
    pointer-events: none;
    min-width: 175px;
    padding: 8px 11px;
    border-radius: 10px;
    background: rgba(15, 23, 42, .94);
    color: #f8fafc;
    box-shadow: 0 8px 26px rgba(0, 0, 0, .25);
    font-size: .82rem;
    line-height: 1.4;
    display: none;
    white-space: nowrap;
  }
  .roi-table-caption { margin: 0 0 10px; color: var(--muted); font-size: .88rem; }
  .roi-table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; }
  .roi-table tr.roi-table__group-start td { border-top: 2px solid #cbd9e6; }
  .roi-label-input {
    font: inherit;
    font-size: .82rem;
    font-weight: 600;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 2px 6px;
    width: 130px;
    background: transparent;
    color: var(--ink);
  }
  .roi-label-input:hover, .roi-label-input:focus {
    border-color: var(--strong);
    background: #fff;
    outline: none;
  }
  .delete-btn {
    border: 1px solid var(--danger-border);
    color: var(--danger);
    background: var(--danger-soft);
    border-radius: 7px;
    padding: 3px 8px;
    cursor: pointer;
    font-size: .8rem;
    font-weight: 600;
  }
  .delete-btn:hover { background: #fee2e2; }
  .roi-action-col, .print-hide-col { white-space: nowrap; }
  .roi-print-img { max-width: 100%; max-height: 360px; border: 1px solid var(--line); border-radius: 8px; margin-bottom: 10px; }

  /* Transient SVG Chart */
  .chart-card {
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
    background: #fff;
    margin-bottom: 14px;
  }
  .chart-card svg { width: 100%; height: auto; display: block; }

  /* Stackup Cross-Section Diagram */
  .stackup-diagram {
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 12px 14px;
    background: var(--alt);
    margin-bottom: 14px;
  }
  .stackup-diagram__title {
    font-size: .8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .04em;
    color: var(--muted);
    margin: 0 0 10px;
  }
  .stackup-layer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 10px;
    border-radius: 5px;
    font-size: .8rem;
    font-weight: 600;
    margin-bottom: 3px;
  }
  .stackup-layer:last-child { margin-bottom: 0; }
  .stackup-layer--cu {
    background: linear-gradient(90deg, #f59e0b 0%, #d97706 100%);
    color: #fff;
    min-height: 22px;
  }
  .stackup-layer--fr4 {
    background: linear-gradient(90deg, #d9e6dc 0%, #c8dacb 100%);
    color: #26402d;
    border: 1px solid #b3cbb8;
    min-height: 24px;
  }

  /* Snapshots & Empty states */
  .snapshot-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }
  .snapshot-card { border: 1px solid var(--line); border-radius: 12px; padding: 10px; background: #fff; margin: 0; }
  .snapshot-card img { width: 100%; height: auto; display: block; border-radius: 8px; border: 1px solid var(--line); }
  .snapshot-card figcaption { color: var(--ink); font-weight: 600; font-size: .86rem; margin-top: 8px; }
  .empty-state { border: 1px dashed var(--strong); border-radius: 12px; padding: 14px 16px; color: var(--muted); background: var(--alt); font-size: .9rem; }
  .diagnostics-section { margin-bottom: 10px; }

  /* Lightbox Modal */
  .lightbox-backdrop {
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(15, 23, 42, .82);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .lightbox-backdrop.is-open { display: flex; }
  .lightbox-dialog {
    background: #fff;
    border-radius: 14px;
    max-width: 94vw;
    max-height: 92vh;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    box-shadow: 0 20px 60px rgba(0, 0, 0, .4);
  }
  .lightbox-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  .lightbox-head strong { font-size: 1rem; }
  .lightbox-dialog img { max-width: 90vw; max-height: 80vh; object-fit: contain; border-radius: 8px; border: 1px solid var(--line); }

  /* Toast notification & Live-save status */
  .nav-status--live { color: var(--ok); font-weight: 600; }
  .report-toast {
    position: fixed;
    right: 20px;
    bottom: 20px;
    z-index: 120;
    max-width: 420px;
    padding: 10px 15px;
    border-radius: 10px;
    font-size: .86rem;
    font-weight: 600;
    box-shadow: 0 10px 28px rgba(15, 23, 42, .18);
    border: 1px solid var(--line);
    background: #fff;
    color: var(--ink);
    opacity: 0;
    transform: translateY(10px);
    pointer-events: none;
    transition: opacity .2s ease, transform .2s ease;
  }
  .report-toast.is-visible { opacity: 1; transform: translateY(0); }
  .report-toast--ok { background: var(--ok-soft); border-color: var(--ok-border); color: var(--ok); }
  .report-toast--warn { background: var(--warn-soft); border-color: var(--warn-border); color: var(--warn); }
  .report-toast--error { background: var(--danger-soft); border-color: var(--danger-border); color: var(--danger); }

  /* Interactive Per-Pad Transient Chart */
  .pad-chart-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }
  .pad-chart-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .segmented-toggle {
    display: inline-flex;
    padding: 2px;
    border-radius: 9px;
    border: 1px solid var(--strong);
    background: var(--alt);
    gap: 2px;
  }
  .seg-btn {
    font: inherit;
    font-size: .8rem;
    font-weight: 600;
    padding: 4px 10px;
    border: none;
    border-radius: 7px;
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    transition: background .15s, color .15s;
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn.is-active { background: var(--accent); color: #fff; }
  .pad-chart-stage { position: relative; }
  .pad-chart-tooltip {
    position: fixed;
    z-index: 65;
    pointer-events: none;
    min-width: 170px;
    padding: 8px 11px;
    border-radius: 10px;
    background: rgba(15, 23, 42, .94);
    color: #f8fafc;
    box-shadow: 0 8px 26px rgba(0, 0, 0, .25);
    font-size: .82rem;
    line-height: 1.45;
    display: none;
    white-space: nowrap;
  }
  .pad-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 10px;
  }
  .pad-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font: inherit;
    font-size: .82rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: var(--alt);
    color: var(--ink);
    cursor: pointer;
    transition: opacity .15s, border-color .15s, background .15s;
  }
  .pad-legend-item:hover { border-color: var(--accent); background: var(--accent-soft); }
  .pad-legend-item.is-hidden {
    opacity: .42;
    text-decoration: line-through;
    background: #f8fafc;
  }
  .pad-legend-dot {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    flex-shrink: 0;
  }
  .pad-legend-val {
    color: var(--muted);
    font-weight: 500;
    font-variant-numeric: tabular-nums;
  }

  @media (max-width: 1080px) {
    .details-grid, .image-grid, .notes-split, .notes-fields-row { grid-template-columns: 1fr; }
    .report-header { flex-direction: column; }
    .header-side { align-items: flex-start; width: 100%; }
    .report-meta { text-align: left; }
    .report-actions { justify-content: flex-start; }
  }

  @media (max-width: 720px) {
    .report-shell { padding: 12px; }
    .report-nav { position: static; }
  }

  @media print {
    @page { size: auto; margin: 11mm; }
    :root {
      --bg: #fff; --panel: #fff; --alt: #fff;
      --ink: #000; --muted: #444; --line: #bdbdbd; --strong: #969696;
      --shadow: none;
    }
    body { background: #fff; font-size: 9.5pt; }
    .report-shell { max-width: none; padding: 0; }
    .report-header, .section-card, .image-card, .viewer-panel, .snapshot-card, .chart-card, details {
      box-shadow: none;
      break-inside: avoid;
    }
    .report-nav, .report-actions, .notes-editor, .notes-empty, .section-note-editor,
    .section-note-trigger, .viewer-controls, .viewer-help, .viewer-tooltip,
    .delete-btn, .interactive-heatmap-panel, .diagnostics-section, .print-hide-col,
    .lightbox-backdrop, .report-toast, .pad-chart-controls, .pad-chart-tooltip {
      display: none !important;
    }
    .print-only { display: block !important; }
    .roi-print-img:not([src]), .roi-print-img[src=''] { display: none !important; }
    .hero-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .image-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .details-grid { grid-template-columns: 1fr; }
    .interactive-report { break-before: page; }
    .table-wrap, .roi-table-wrap { overflow: visible; border: none; }
    table { font-size: 8pt; }
    .roi-label-input { border: none; padding: 0; width: auto; }
    a { color: inherit; text-decoration: none; }
    .image-actions a, .snapshot-link { color: inherit; text-decoration: underline; }
  }
</style>
"""


REPORT_SCRIPT = """
<script>
(() => {
  function c(v, min, max) { return Math.max(min, Math.min(max, v)); }
  function l(a, b, t) { return a + (b - a) * t; }
  function h(hex) {
    hex = hex.replace('#', '');
    return {
      r: parseInt(hex.slice(0, 2), 16),
      g: parseInt(hex.slice(2, 4), 16),
      b: parseInt(hex.slice(4, 6), 16)
    };
  }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>\"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&#34;', \"'\": '&#39;'
    })[ch]);
  }

  const INFERNO_STOPS = [
    { t: 0, c: h('#0b0c32') }, { t: .18, c: h('#420a68') }, { t: .36, c: h('#781c6d') },
    { t: .56, c: h('#bb3754') }, { t: .76, c: h('#ec6824') }, { t: 1, c: h('#f6d645') }
  ];
  const PLASMA_STOPS = [
    { t: 0, c: h('#0d0887') }, { t: .2, c: h('#6a00a8') }, { t: .4, c: h('#b12a90') },
    { t: .6, c: h('#e16462') }, { t: .8, c: h('#fca636') }, { t: 1, c: h('#f0f921') }
  ];

  function colorWith(val, vmin, vmax, stops, maskZero) {
    if (val === null || val === undefined || !isFinite(val)) {
      return maskZero ? { r: 243, g: 244, b: 246, a: 255 } : { r: 220, g: 226, b: 232, a: 255 };
    }
    if (maskZero && val <= 0) return { r: 243, g: 244, b: 246, a: 255 };
    const norm = vmax <= vmin ? 0 : c((val - vmin) / (vmax - vmin), 0, 1);
    for (let i = 1; i < stops.length; i++) {
      if (norm <= stops[i].t) {
        const p = stops[i - 1], n = stops[i], t = (norm - p.t) / Math.max(n.t - p.t, 1e-9);
        return {
          r: Math.round(l(p.c.r, n.c.r, t)),
          g: Math.round(l(p.c.g, n.c.g, t)),
          b: Math.round(l(p.c.b, n.c.b, t)),
          a: 255
        };
      }
    }
    const end = stops[stops.length - 1].c;
    return { r: end.r, g: end.g, b: end.b, a: 255 };
  }

  function fmt(v, d) {
    if (v === null || v === undefined || !isFinite(v)) return 'n/a';
    return Number(v).toFixed(d);
  }

  function rect(a, b, layer) {
    if (!a || !b || !layer) return null;
    return {
      col0: c(Math.min(a.col, b.col), 0, layer.cols - 1),
      col1: c(Math.max(a.col, b.col), 0, layer.cols - 1),
      row0: c(Math.min(a.row, b.row), 0, layer.rows - 1),
      row1: c(Math.max(a.row, b.row), 0, layer.rows - 1)
    };
  }

  function inlineMd(escaped) {
    return escaped
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>')
      .replace(/\\*([^*]+)\\*/g, '<em>$1</em>');
  }

  function renderMarkdownSafe(raw) {
    const text = String(raw || '').replace(/\\r\\n?/g, '\\n').trim();
    if (!text) return '';
    const lines = text.split('\\n');
    const out = [];
    let listTag = null;
    let para = [];
    function flushPara() {
      if (para.length) {
        out.push('<p>' + inlineMd(esc(para.join(' '))) + '</p>');
        para = [];
      }
    }
    function closeList() {
      if (listTag) {
        out.push('</' + listTag + '>');
        listTag = null;
      }
    }
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) { flushPara(); closeList(); continue; }
      if (/^---+$/.test(line)) { flushPara(); closeList(); out.push('<hr>'); continue; }
      const hm = line.match(/^(#{1,3})\\s+(.*)$/);
      if (hm) {
        flushPara(); closeList();
        const lvl = hm[1].length;
        out.push('<h' + lvl + '>' + inlineMd(esc(hm[2])) + '</h' + lvl + '>');
        continue;
      }
      const cm = line.match(/^[-*]\\s+\\[([ xX])\\]\\s+(.*)$/);
      if (cm) {
        flushPara();
        if (listTag !== 'ul') { closeList(); out.push('<ul>'); listTag = 'ul'; }
        const checked = cm[1].toLowerCase() === 'x' ? '&#9745; ' : '&#9744; ';
        out.push('<li>' + checked + inlineMd(esc(cm[2])) + '</li>');
        continue;
      }
      const ulm = line.match(/^[-*]\\s+(.*)$/);
      if (ulm) {
        flushPara();
        if (listTag !== 'ul') { closeList(); out.push('<ul>'); listTag = 'ul'; }
        out.push('<li>' + inlineMd(esc(ulm[1])) + '</li>');
        continue;
      }
      const olm = line.match(/^\\d+\\.\\s+(.*)$/);
      if (olm) {
        flushPara();
        if (listTag !== 'ol') { closeList(); out.push('<ol>'); listTag = 'ol'; }
        out.push('<li>' + inlineMd(esc(olm[1])) + '</li>');
        continue;
      }
      closeList();
      para.push(line);
    }
    flushPara();
    closeList();
    return out.join('');
  }

  document.addEventListener('DOMContentLoaded', () => {
    const notesNode = document.getElementById('report-notes-data');
    let notesState = { title: '', author: '', revision: '', main_notes: '', section_notes: {}, rois: [] };
    if (notesNode) {
      try {
        const parsed = JSON.parse(notesNode.textContent);
        if (parsed && typeof parsed === 'object') {
          notesState = Object.assign(notesState, parsed);
          if (!notesState.section_notes || typeof notesState.section_notes !== 'object') {
            notesState.section_notes = {};
          }
          if (!Array.isArray(notesState.rois)) notesState.rois = [];
        }
      } catch (err) {
        console.error('Failed to parse report notes payload', err);
      }
    }

    const storageKey = 'thermalsim_report_draft_' + (window.location.pathname || 'default');
    const titleEl = document.getElementById('report-title-heading');
    const titleInput = document.getElementById('notes-title-input');
    const authorInput = document.getElementById('notes-author-input');
    const revInput = document.getElementById('notes-rev-input');
    const mainInput = document.getElementById('notes-main-input');
    const previewBox = document.getElementById('notes-live-preview');
    const renderedBox = document.getElementById('notes-rendered-view');
    const emptyBox = document.getElementById('notes-empty-state');
    const metaLine = document.getElementById('notes-meta-line');
    const dirtyBadge = document.getElementById('notes-dirty-badge');
    const editBtn = document.getElementById('toggle-notes-edit');
    const addNotesBtn = document.getElementById('notes-add-btn');
    const doneEditBtn = document.getElementById('notes-done-btn');
    const discardBtn = document.getElementById('notes-discard-btn');
    const saveHtmlBtn = document.getElementById('save-report-html');
    const editorSaveBtn = document.getElementById('notes-editor-save-btn');
    const exportMdBtn = document.getElementById('export-notes-md');
    const printBtn = document.getElementById('print-report-btn');
    const draftStatus = document.getElementById('notes-draft-status');
    const toastEl = document.getElementById('report-toast');

    const liveMeta = document.querySelector('meta[name=\\'thermalsim-live-save\\']');
    const liveSaveUrl = liveMeta ? (liveMeta.getAttribute('content') || '') : '';
    const liveSaveToken = liveMeta ? (liveMeta.getAttribute('data-token') || '') : '';

    let toastTimer = null;
    function showToast(msg, kind) {
      if (!toastEl) return;
      toastEl.textContent = String(msg || '');
      toastEl.className = 'report-toast is-visible' + (kind ? ' report-toast--' + kind : '');
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => { toastEl.classList.remove('is-visible'); }, 2800);
    }

    let isDirty = false;
    let cachedFileHandle = null;
    let isSaving = false;
    let autoSaveTimer = null;
    function setDirty(flag) {
      isDirty = !!flag;
      if (dirtyBadge) dirtyBadge.classList.toggle('is-visible', isDirty);
    }
    function markDirty() {
      setDirty(true);
      persistDraftLocally();
      if (liveSaveUrl || cachedFileHandle) {
        if (autoSaveTimer) clearTimeout(autoSaveTimer);
        if (draftStatus) draftStatus.textContent = 'Pending auto-save...';
        autoSaveTimer = setTimeout(() => {
          if (isDirty && (liveSaveUrl || cachedFileHandle)) saveReportHtml({ silent: true });
        }, 1200);
      }
    }

    function syncNotesView() {
      if (titleEl && notesState.title) {
        titleEl.textContent = notesState.title;
        document.title = notesState.title;
      }
      if (metaLine) {
        const parts = [];
        if (notesState.author) parts.push('<span><strong>Author:</strong> ' + esc(notesState.author) + '</span>');
        if (notesState.revision) parts.push('<span><strong>Revision:</strong> ' + esc(notesState.revision) + '</span>');
        if (notesState.saved_at) parts.push('<span><strong>Saved:</strong> ' + esc(notesState.saved_at) + '</span>');
        metaLine.innerHTML = parts.join('');
        metaLine.style.display = parts.length ? 'flex' : 'none';
      }
      const htmlOut = renderMarkdownSafe(notesState.main_notes || '');
      if (renderedBox) {
        renderedBox.innerHTML = htmlOut;
        renderedBox.style.display = htmlOut ? 'block' : 'none';
      }
      if (previewBox) {
        previewBox.innerHTML = htmlOut || '<p class=\\'small\\'>Nothing to preview yet.</p>';
      }
      if (emptyBox) {
        emptyBox.style.display = htmlOut ? 'none' : 'flex';
      }
      document.querySelectorAll('.section-note-box').forEach(box => {
        const key = box.getAttribute('data-section-note');
        const txt = (notesState.section_notes && notesState.section_notes[key]) || '';
        const callout = box.querySelector('.section-note-callout');
        const ta = box.querySelector('textarea');
        if (ta && ta.value !== txt) ta.value = txt;
        if (callout) {
          const rendered = renderMarkdownSafe(txt);
          callout.innerHTML = rendered;
          callout.classList.toggle('has-content', !!rendered);
        }
      });
    }

    function persistDraftLocally() {
      try {
        localStorage.setItem(storageKey, JSON.stringify(notesState));
        if (draftStatus) draftStatus.textContent = 'Draft autosaved in browser';
      } catch (e) { /* ignore file:// storage quota errors */ }
    }

    try {
      const savedDraft = localStorage.getItem(storageKey);
      if (savedDraft) {
        const draftObj = JSON.parse(savedDraft);
        if (draftObj && typeof draftObj === 'object' && JSON.stringify(draftObj) !== JSON.stringify(notesState)) {
          notesState = Object.assign(notesState, draftObj);
          setDirty(true);
          if (draftStatus) draftStatus.textContent = 'Restored unsaved browser draft';
        }
      }
    } catch (e) { /* ignore */ }

    if (titleInput) titleInput.value = notesState.title || (titleEl ? titleEl.textContent : '');
    if (authorInput) authorInput.value = notesState.author || '';
    if (revInput) revInput.value = notesState.revision || '';
    if (mainInput) mainInput.value = notesState.main_notes || '';
    syncNotesView();
    if (liveSaveUrl && draftStatus) {
      draftStatus.textContent = 'Live Save active (edits save directly to disk)';
      draftStatus.classList.add('nav-status--live');
    }

    function setEditMode(on) {
      document.body.classList.toggle('is-editing-notes', !!on);
      if (editBtn) editBtn.textContent = on ? 'Done Editing' : 'Edit Notes';
    }
    if (editBtn) editBtn.addEventListener('click', () => setEditMode(!document.body.classList.contains('is-editing-notes')));
    if (addNotesBtn) addNotesBtn.addEventListener('click', () => { setEditMode(true); if (mainInput) mainInput.focus(); });
    if (doneEditBtn) doneEditBtn.addEventListener('click', () => setEditMode(false));

    if (titleInput) titleInput.addEventListener('input', () => {
      notesState.title = titleInput.value.trim();
      syncNotesView(); markDirty();
    });
    if (authorInput) authorInput.addEventListener('input', () => {
      notesState.author = authorInput.value.trim();
      syncNotesView(); markDirty();
    });
    if (revInput) revInput.addEventListener('input', () => {
      notesState.revision = revInput.value.trim();
      syncNotesView(); markDirty();
    });
    if (mainInput) mainInput.addEventListener('input', () => {
      notesState.main_notes = mainInput.value;
      syncNotesView(); markDirty();
    });

    document.querySelectorAll('.md-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        if (!mainInput) return;
        const prefix = btn.getAttribute('data-prefix') || '';
        const suffix = btn.getAttribute('data-suffix') || '';
        const start = mainInput.selectionStart || 0;
        const end = mainInput.selectionEnd || 0;
        const val = mainInput.value;
        const selected = val.slice(start, end) || 'text';
        mainInput.value = val.slice(0, start) + prefix + selected + suffix + val.slice(end);
        mainInput.focus();
        mainInput.selectionStart = start + prefix.length;
        mainInput.selectionEnd = start + prefix.length + selected.length;
        notesState.main_notes = mainInput.value;
        syncNotesView(); markDirty();
      });
    });

    document.querySelectorAll('.section-note-trigger').forEach(btn => {
      btn.addEventListener('click', () => {
        const key = btn.getAttribute('data-target-note');
        const box = document.querySelector('.section-note-box[data-section-note=\"' + key + '\"]');
        if (!box) return;
        box.classList.toggle('is-open');
        const ta = box.querySelector('textarea');
        if (ta && box.classList.contains('is-open')) ta.focus();
      });
    });

    document.querySelectorAll('.section-note-box textarea').forEach(ta => {
      ta.addEventListener('input', () => {
        const box = ta.closest('.section-note-box');
        if (!box) return;
        const key = box.getAttribute('data-section-note');
        notesState.section_notes[key] = ta.value;
        syncNotesView(); markDirty();
      });
    });

    if (discardBtn) {
      discardBtn.addEventListener('click', () => {
        try { localStorage.removeItem(storageKey); } catch (e) {}
        if (notesNode) {
          try { notesState = Object.assign({ title: '', author: '', revision: '', main_notes: '', section_notes: {}, rois: [] }, JSON.parse(notesNode.textContent)); } catch (e) {}
        }
        if (titleInput) titleInput.value = notesState.title || '';
        if (authorInput) authorInput.value = notesState.author || '';
        if (revInput) revInput.value = notesState.revision || '';
        if (mainInput) mainInput.value = notesState.main_notes || '';
        setDirty(false);
        syncNotesView();
        if (draftStatus) draftStatus.textContent = 'Reverted to embedded report notes';
      });
    }

    if (exportMdBtn) {
      exportMdBtn.addEventListener('click', () => {
        const lines = [];
        if (notesState.title) lines.push('# ' + notesState.title, '');
        if (notesState.author || notesState.revision) {
          lines.push('Author: ' + (notesState.author || 'n/a') + ' | Revision: ' + (notesState.revision || 'n/a'), '');
        }
        if (notesState.main_notes) lines.push(notesState.main_notes.trim(), '');
        Object.keys(notesState.section_notes || {}).forEach(k => {
          const val = (notesState.section_notes[k] || '').trim();
          if (val) lines.push('## Section Note: ' + k, '', val, '');
        });
        const blob = new Blob([lines.join('\\n')], { type: 'text/markdown;charset=utf-8' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'report_notes.md';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1500);
      });
    }

    /* Lightbox */
    const lb = document.getElementById('image-lightbox');
    const lbImg = document.getElementById('lightbox-img');
    const lbCap = document.getElementById('lightbox-caption');
    const lbClose = document.getElementById('lightbox-close');
    function closeLightbox() { if (lb) lb.classList.remove('is-open'); }
    if (lbClose) lbClose.addEventListener('click', closeLightbox);
    if (lb) lb.addEventListener('click', evt => { if (evt.target === lb) closeLightbox(); });
    window.addEventListener('keydown', evt => { if (evt.key === 'Escape') closeLightbox(); });
    document.querySelectorAll('.image-card .image-link').forEach(link => {
      link.addEventListener('click', evt => {
        if (!lb || !lbImg) return;
        evt.preventDefault();
        const img = link.querySelector('img');
        if (!img) return;
        lbImg.src = img.src;
        if (lbCap) lbCap.textContent = img.alt || '';
        lb.classList.add('is-open');
      });
    });

    /* Interactive Heatmap Viewer */
    const node = document.getElementById('interactive-heatmap-data');
    let viewerState = null;
    let capturePrintSnapshot = () => {};

    if (node) {
      let payload = null;
      try { payload = JSON.parse(node.textContent); } catch (err) { console.error('Failed to parse interactive heatmap payload', err); }
      if (payload && payload.layers && payload.layers.length) {
        const sel = document.getElementById('heatmap-layer-select');
        const modeSel = document.getElementById('heatmap-mode-select');
        const legendBar = document.getElementById('heatmap-legend-bar');
        const canvas = document.getElementById('heatmap-canvas');
        const overlay = document.getElementById('roi-overlay');
        const tip = document.getElementById('heatmap-tooltip');
        const tbody = document.getElementById('roi-table-body');
        const empty = document.getElementById('roi-empty-state');
        const clearCurrent = document.getElementById('clear-current-rois');
        const clearAll = document.getElementById('clear-all-rois');
        const active = document.getElementById('active-layer-name');
        const legendMin = document.getElementById('legend-min');
        const legendMax = document.getElementById('legend-max');
        const roiToggle = document.getElementById('roi-apply-all-layers');
        const printImg = document.getElementById('roi-print-snapshot');

        const state = {
          rois: Array.isArray(notesState.rois) ? notesState.rois.map(r => Object.assign({}, r)) : [],
          dragStart: null,
          dragCurrent: null,
          dragLayerIndex: null,
          nextRoiId: 1,
          currentLayerIndex: payload.layers[0].index,
          currentMode: modeSel ? modeSel.value : 'temperature',
          applyToAllLayers:roiToggle?roiToggle.checked:true
        };
        state.rois.forEach(r => { if (r.id >= state.nextRoiId) state.nextRoiId = r.id + 1; });
        viewerState = state;

        const ctx = canvas.getContext('2d');
        const octx = overlay.getContext('2d');

        function getLayer(idx) { return payload.layers.find(layer => layer.index === idx) || payload.layers[0]; }
        function currentLayer() { return getLayer(state.currentLayerIndex); }
        function layerPosition(layer) { const pos = payload.layers.indexOf(layer); return pos >= 0 ? pos : 0; }
        function setSizes(layer) {
          canvas.width = layer.cols;
          canvas.height = layer.rows;
          overlay.width = layer.cols;
          overlay.height = layer.rows;
          const stage = canvas.parentElement;
          if (stage) {
            const maxH = Math.max(260, Math.round((window.innerHeight || 900) * 0.62));
            const targetW = Math.min(920, Math.round(maxH * (layer.cols / Math.max(layer.rows, 1))));
            stage.style.width = targetW + 'px';
            stage.style.maxWidth = '100%';
          }
        }
        function normalizeGrid(raw, rows, cols) {
          if (!raw) return null;
          if (Array.isArray(raw[0])) {
            const flat = new Array(rows * cols);
            let k = 0;
            for (let r = 0; r < raw.length; r++) {
              const rowArr = raw[r];
              for (let c0 = 0; c0 < rowArr.length; c0++) flat[k++] = rowArr[c0];
            }
            return flat;
          }
          return raw;
        }
        function modeMeta() {
          if (state.currentMode === 'current_density' && payload.current_density_layers && payload.current_density_layers.length) {
            const p99 = Number(payload.current_density_p99 || 0), mx = Number(payload.current_density_max || 0);
            return {
              key: 'current_density_layers', label: 'Current Density', unit: 'A/mm\\u00b2',
              vmin: 0, vmax: p99 > 0 ? p99 : (mx > 0 ? mx : 1), maxVal: mx,
              stops: PLASMA_STOPS,
              grad: 'linear-gradient(90deg,#0d0887 0%,#6a00a8 20%,#b12a90 40%,#e16462 60%,#fca636 80%,#f0f921 100%)',
              maskZero: true, decimals: 2
            };
          }
          if (state.currentMode === 'joule_loss' && payload.joule_loss_layers && payload.joule_loss_layers.length) {
            const p99 = Number(payload.joule_loss_p99 || 0), mx = Number(payload.joule_loss_max || 0);
            return {
              key: 'joule_loss_layers', label: 'Joule Loss', unit: 'mW/mm\\u00b2',
              vmin: 0, vmax: p99 > 0 ? p99 : (mx > 0 ? mx : 1), maxVal: mx,
              stops: INFERNO_STOPS,
              grad: 'linear-gradient(90deg,#0b0c32 0%,#420a68 18%,#781c6d 36%,#bb3754 56%,#ec6824 76%,#f6d645 100%)',
              maskZero: true, decimals: 3
            };
          }
          return {
            key: null, label: 'Temp', unit: 'C',
            vmin: payload.vmin_c, vmax: payload.vmax_c, maxVal: payload.vmax_c,
            stops: INFERNO_STOPS,
            grad: 'linear-gradient(90deg,#0b0c32 0%,#420a68 18%,#781c6d 36%,#bb3754 56%,#ec6824 76%,#f6d645 100%)',
            maskZero: false, decimals: 2
          };
        }
        function activeLayerData(layer) {
          const meta = modeMeta();
          if (!meta.key) return layer.data;
          const list = payload[meta.key], pos = layerPosition(layer);
          if (!list || pos >= list.length) return layer.data;
          return normalizeGrid(list[pos], layer.rows, layer.cols) || layer.data;
        }
        function cellValue(layer, row, col) { return activeLayerData(layer)[row * layer.cols + col]; }
        function tempValue(layer, row, col) { return layer.data[row * layer.cols + col]; }
        function buildOptions() {
          sel.innerHTML = '';
          payload.layers.forEach(layer => {
            const opt = document.createElement('option');
            opt.value = String(layer.index);
            opt.textContent = layer.name;
            if (layer.index === state.currentLayerIndex) opt.selected = true;
            sel.appendChild(opt);
          });
        }
        function drawHeatmap() {
          const layer = currentLayer(), meta = modeMeta(), arr = activeLayerData(layer);
          setSizes(layer);
          const img = ctx.createImageData(layer.cols, layer.rows);
          for (let i = 0; i < arr.length; i++) {
            const rgba = colorWith(arr[i], meta.vmin, meta.vmax, meta.stops, meta.maskZero), off = i * 4;
            img.data[off] = rgba.r; img.data[off + 1] = rgba.g; img.data[off + 2] = rgba.b; img.data[off + 3] = rgba.a;
          }
          ctx.putImageData(img, 0, 0);
          active.textContent = layer.name;
          if (legendBar) legendBar.style.background = meta.grad;
          const ld = meta.key ? meta.decimals : 1;
          legendMin.textContent = fmt(meta.vmin, ld) + ' ' + meta.unit;
          legendMax.textContent = meta.maskZero && meta.maxVal > meta.vmax * 1.05
            ? fmt(meta.vmax, ld) + ' ' + meta.unit + ' (P99; peak ' + fmt(meta.maxVal, ld) + ')'
            : fmt(meta.vmax, ld) + ' ' + meta.unit;
          drawOverlay();
        }
        function canvasCell(evt) {
          const layer = currentLayer(), r = canvas.getBoundingClientRect();
          if (!r.width || !r.height) return null;
          const x = c(evt.clientX - r.left, 0, r.width - .0001), y = c(evt.clientY - r.top, 0, r.height - .0001);
          return {
            col: c(Math.floor(x / r.width * layer.cols), 0, layer.cols - 1),
            row: c(Math.floor(y / r.height * layer.rows), 0, layer.rows - 1)
          };
        }
        function showTip(evt, cell) {
          const layer = currentLayer();
          if (!cell) { tip.style.display = 'none'; return; }
          const meta = modeMeta(), value = cellValue(layer, cell.row, cell.col), tVal = tempValue(layer, cell.row, cell.col);
          const xMm = payload.x_min_mm+(cell.col+0.5)*payload.res_mm, yMm = payload.y_min_mm+(cell.row+0.5)*payload.res_mm;
          const metricLine = meta.key
            ? esc(meta.label) + ': ' + fmt(value, meta.decimals) + ' ' + esc(meta.unit) + '<br>Temp: ' + fmt(tVal, 2) + ' C'
            : 'Temp: ' + fmt(value, 2) + ' C';
          tip.innerHTML = '<strong>'+esc(layer.name)+'</strong><br>' + metricLine + '<br>Row/Col: ' + cell.row + ' / ' + cell.col + '<br>X/Y: ' + fmt(xMm, 3) + ' / ' + fmt(yMm, 3) + ' mm';
          tip.style.left = (evt.clientX + 16) + 'px';
          tip.style.top = (evt.clientY + 16) + 'px';
          tip.style.display = 'block';
        }
        function drawRect(r, stroke, fill, dashed, labelText) {
          const w = r.col1 - r.col0 + 1, h = r.row1 - r.row0 + 1;
          octx.save();
          octx.strokeStyle = stroke;
          octx.fillStyle = fill;
          octx.lineWidth = 1.25;
          octx.setLineDash(dashed ? [3, 2] : []);
          octx.fillRect(r.col0, r.row0, w, h);
          octx.strokeRect(r.col0 + .5, r.row0 + .5, Math.max(w - 1, 1), Math.max(h - 1, 1));
          if (labelText && overlay.width >= 40) {
            octx.font = 'bold 8px sans-serif';
            const tw = octx.measureText(labelText).width;
            octx.fillStyle = 'rgba(15, 23, 42, .82)';
            octx.fillRect(r.col0, Math.max(0, r.row0 - 11), tw + 6, 11);
            octx.fillStyle = '#fff';
            octx.fillText(labelText, r.col0 + 3, Math.max(8, r.row0 - 2));
          }
          octx.restore();
        }
        function roiMatchesLayer(roi, layerIndex) { return roi.mode==='all_layers' || roi.layerIndex === layerIndex; }
        function drawOverlay() {
          const layer = currentLayer();
          octx.clearRect(0, 0, overlay.width, overlay.height);
          state.rois.forEach((roi, idx) => {
            if (!roiMatchesLayer(roi, layer.index)) return;
            const lbl = roi.label || ('ROI ' + (idx + 1));
            drawRect(roi, 'rgba(15,94,168,.95)', 'rgba(15,94,168,.18)', false, lbl);
          });
          if (state.dragStart && state.dragCurrent && state.dragLayerIndex === layer.index) {
            const draft = rect(state.dragStart, state.dragCurrent, layer);
            if (draft) drawRect(draft, 'rgba(185,28,28,.95)', 'rgba(185,28,28,.16)', true, '');
          }
        }
        function stats(layer, roi) {
          let min = Infinity, max = -Infinity, sum = 0, count = 0;
          for (let row = roi.row0; row <= roi.row1; row++) {
            for (let col = roi.col0; col <= roi.col1; col++) {
              const value = cellValue(layer, row, col);
              if (value === null || value === undefined || !isFinite(value)) continue;
              min = Math.min(min, value); max = Math.max(max, value); sum += value; count++;
            }
          }
          return { min: count ? min : null, max: count ? max : null, avg: count ? sum / count : null, cells: count };
        }
        function renderTable() {
          const meta = modeMeta();
          tbody.innerHTML = '';
          if (!state.rois.length) { empty.style.display = 'block'; return; }
          empty.style.display = 'none';
          state.rois.forEach((roi, index) => {
            const layers = roi.mode==='all_layers' ? payload.layers : [getLayer(roi.layerIndex)];
            const defaultLbl = 'ROI ' + (index + 1);
            const lblVal = roi.label || defaultLbl;
            layers.forEach((layer, layerPos) => {
              const s = stats(layer, roi), row = document.createElement('tr');
              if (layerPos === 0) row.classList.add('roi-table__group-start');
              const labelCell = layerPos === 0
                ? '<input class=\\'roi-label-input\\' data-roi-id=\\'' + roi.id + '\\' value=\\'' + esc(lblVal) + '\\' aria-label=\\'ROI label\\'>' + (roi.mode==='all_layers' ? ' <span class=\\'small\\'>(all layers)</span>' : '')
                : '<span class=\\'small\\'>' + esc(lblVal) + '</span>';
              row.innerHTML =
                '<td>' + labelCell + '</td>' +
                '<td>'+esc(layer.name)+'</td>' +
                '<td>' + roi.col0 + ', ' + roi.row0 + '</td>' +
                '<td>' + roi.col1 + ', ' + roi.row1 + '</td>' +
                '<td>' + (roi.col1 - roi.col0 + 1) + ' x ' + (roi.row1 - roi.row0 + 1) + '</td>' +
                '<td>' + s.cells + '</td>' +
                '<td>' + fmt(s.min, meta.decimals) + ' ' + esc(meta.unit) + '</td>' +
                '<td>' + fmt(s.max, meta.decimals) + ' ' + esc(meta.unit) + '</td>' +
                '<td>' + fmt(s.avg, meta.decimals) + ' ' + esc(meta.unit) + '</td>' +
                '<td class=\\'roi-action-col print-hide-col\\'><button class=\\'delete-btn\\' data-roi-id=\\'' + roi.id + '\\'>Delete</button></td>';
              tbody.appendChild(row);
            });
          });
        }
        function syncRoisToNotes() {
          notesState.rois = state.rois.map(r => Object.assign({}, r));
          markDirty();
        }
        function finishDrag() {
          if (!state.dragStart || !state.dragCurrent) {
            state.dragStart = null; state.dragCurrent = null; state.dragLayerIndex = null; drawOverlay(); return;
          }
          const layer = getLayer(state.dragLayerIndex), r = rect(state.dragStart, state.dragCurrent, layer);
          if (r) {
            r.id = state.nextRoiId++;
            r.label = 'ROI ' + (state.rois.length + 1);
            r.mode = state.applyToAllLayers ? 'all_layers' : 'single_layer';
            r.layerIndex = state.applyToAllLayers ? null : layer.index;
            state.rois.push(r);
            renderTable();
            syncRoisToNotes();
          }
          state.dragStart = null; state.dragCurrent = null; state.dragLayerIndex = null;
          drawOverlay();
        }

        capturePrintSnapshot = () => {
          if (!printImg) return;
          if (!state.rois.length) { printImg.style.display = 'none'; printImg.removeAttribute('src'); return; }
          try {
            const tmp = document.createElement('canvas');
            tmp.width = canvas.width; tmp.height = canvas.height;
            const tctx = tmp.getContext('2d');
            tctx.drawImage(canvas, 0, 0);
            tctx.drawImage(overlay, 0, 0);
            printImg.src = tmp.toDataURL('image/png');
            printImg.style.display = 'block';
          } catch (e) { /* ignore */ }
        };

        sel.addEventListener('change', () => { state.currentLayerIndex = parseInt(sel.value, 10); drawHeatmap(); });
        if (modeSel) { modeSel.addEventListener('change', () => { state.currentMode = modeSel.value; drawHeatmap(); renderTable(); }); }
        if (roiToggle) { roiToggle.addEventListener('change', () => { state.applyToAllLayers = roiToggle.checked; }); }
        canvas.addEventListener('mousedown', evt => {
          const cell = canvasCell(evt);
          state.dragStart = cell; state.dragCurrent = cell; state.dragLayerIndex = state.currentLayerIndex; drawOverlay();
        });
        canvas.addEventListener('mousemove', evt => {
          const cell = canvasCell(evt);
          showTip(evt, cell);
          if (!state.dragStart) return;
          state.dragCurrent = cell; drawOverlay();
        });
        canvas.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
        window.addEventListener('mouseup', () => { if (state.dragStart) finishDrag(); });
        tbody.addEventListener('click', evt => {
          if (!evt.target.classList.contains('delete-btn')) return;
          const roiId = parseInt(evt.target.getAttribute('data-roi-id'), 10);
          state.rois = state.rois.filter(roi => roi.id !== roiId);
          renderTable(); drawOverlay(); syncRoisToNotes();
        });
        tbody.addEventListener('input', evt => {
          if (!evt.target.classList.contains('roi-label-input')) return;
          const roiId = parseInt(evt.target.getAttribute('data-roi-id'), 10);
          const target = state.rois.find(roi => roi.id === roiId);
          if (target) {
            target.label = evt.target.value;
            drawOverlay();
            syncRoisToNotes();
          }
        });
        clearCurrent.addEventListener('click', () => {
          state.rois = state.rois.filter(roi => roi.mode==='all_layers' || roi.layerIndex !== state.currentLayerIndex);
          renderTable(); drawOverlay(); syncRoisToNotes();
        });
        clearAll.addEventListener('click', () => {
          state.rois = [];
          renderTable(); drawOverlay(); syncRoisToNotes();
        });

        buildOptions();
        drawHeatmap();
        renderTable();
      }
    }

    window.addEventListener('beforeprint', () => capturePrintSnapshot());
    if (printBtn) {
      printBtn.addEventListener('click', () => {
        capturePrintSnapshot();
        window.print();
      });
    }

    function buildSerializedHtml(nowStr) {
      const stateToSave = Object.assign({}, notesState, {
        saved_at: nowStr,
        rois: viewerState ? viewerState.rois.map(r => Object.assign({}, r)) : (notesState.rois || [])
      });

      const clone = document.documentElement.cloneNode(true);
      const cloneBody = clone.querySelector('body');
      if (cloneBody) cloneBody.classList.remove('is-editing-notes');
      const cloneLb = clone.querySelector('#image-lightbox');
      if (cloneLb) cloneLb.classList.remove('is-open');
      const cloneTip = clone.querySelector('#heatmap-tooltip');
      if (cloneTip) cloneTip.style.display = 'none';
      const cloneDirty = clone.querySelector('#notes-dirty-badge');
      if (cloneDirty) cloneDirty.classList.remove('is-visible');
      const cloneStatus = clone.querySelector('#notes-draft-status');
      if (cloneStatus) {
        cloneStatus.textContent = '';
        cloneStatus.classList.remove('nav-status--live');
      }
      const cloneToast = clone.querySelector('#report-toast');
      if (cloneToast) { cloneToast.className = 'report-toast'; cloneToast.textContent = ''; }
      const cloneLiveMeta = clone.querySelector('meta[name=\\'thermalsim-live-save\\']');
      if (cloneLiveMeta) cloneLiveMeta.remove();
      const cloneMetaLine = clone.querySelector('#notes-meta-line');
      if (cloneMetaLine) {
        const metaParts = [];
        if (stateToSave.author) metaParts.push('<span><strong>Author:</strong> ' + esc(stateToSave.author) + '</span>');
        if (stateToSave.revision) metaParts.push('<span><strong>Revision:</strong> ' + esc(stateToSave.revision) + '</span>');
        if (stateToSave.saved_at) metaParts.push('<span><strong>Saved:</strong> ' + esc(stateToSave.saved_at) + '</span>');
        cloneMetaLine.innerHTML = metaParts.join('');
        cloneMetaLine.style.display = metaParts.length ? 'flex' : 'none';
      }
      const cloneNotesNode = clone.querySelector('#report-notes-data');
      if (cloneNotesNode) {
        cloneNotesNode.textContent = JSON.stringify(stateToSave).replace(/</g, '\\\\u003c').replace(/>/g, '\\\\u003e').replace(/&/g, '\\\\u0026');
      }
      return { html: '<!DOCTYPE html>\\n' + clone.outerHTML, state: stateToSave };
    }

    async function writeToHandle(handle, outHtml) {
      if (handle.queryPermission && handle.requestPermission) {
        const perm = await handle.queryPermission({ mode: 'readwrite' });
        if (perm !== 'granted') {
          const req = await handle.requestPermission({ mode: 'readwrite' });
          if (req !== 'granted') throw new Error('Write permission denied');
        }
      }
      const writable = await handle.createWritable();
      await writable.write(outHtml);
      await writable.close();
    }

    async function saveReportHtml(opts) {
      const options = opts || {};
      if (isSaving) return;
      isSaving = true;
      if (autoSaveTimer) { clearTimeout(autoSaveTimer); autoSaveTimer = null; }
      try {
        const nowStr = new Date().toISOString().slice(0, 16).replace('T', ' ');
        const built = buildSerializedHtml(nowStr);
        const filename = (window.location.pathname.split('/').pop() || 'thermal_report.html');

        if (liveSaveUrl && !options.forcePicker) {
          try {
            if (draftStatus) draftStatus.textContent = 'Saving to disk...';
            const resp = await fetch(liveSaveUrl, {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'X-ThermalSim-Token': liveSaveToken
              },
              body: JSON.stringify({ html: built.html, notes: built.state })
            });
            if (!resp.ok) throw new Error('HTTP ' + resp.status);
            notesState.saved_at = nowStr;
            if (viewerState) notesState.rois = built.state.rois;
            syncNotesView();
            setDirty(false);
            try { localStorage.removeItem(storageKey); } catch (e) {}
            if (draftStatus) {
              draftStatus.textContent = (options.silent ? 'Auto-saved to disk (' : 'Saved to disk (') + nowStr + ')';
              draftStatus.classList.add('nav-status--live');
            }
            if (!options.silent) showToast('Saved directly to ' + filename, 'ok');
            return;
          } catch (err) {
            if (options.silent) {
              if (draftStatus) draftStatus.textContent = 'Live save unavailable; draft kept in browser';
              return;
            }
            showToast('Live save failed; falling back to file picker', 'warn');
          }
        }

        if (cachedFileHandle && !options.forcePicker) {
          try {
            if (draftStatus) draftStatus.textContent = 'Saving changes...';
            await writeToHandle(cachedFileHandle, built.html);
            notesState.saved_at = nowStr;
            if (viewerState) notesState.rois = built.state.rois;
            syncNotesView();
            setDirty(false);
            try { localStorage.removeItem(storageKey); } catch (e) {}
            if (draftStatus) {
              draftStatus.textContent = (options.silent ? 'Auto-saved to ' : 'Saved to ') + cachedFileHandle.name + ' (' + nowStr + ')';
            }
            if (!options.silent) showToast('Saved to ' + cachedFileHandle.name, 'ok');
            return;
          } catch (err) {
            cachedFileHandle = null;
            if (options.silent) return;
          }
        }

        if (options.silent) return;

        if (window.showSaveFilePicker) {
          try {
            const handle = await window.showSaveFilePicker({
              suggestedName: filename,
              types: [{ description: 'HTML Report', accept: { 'text/html': ['.html'] } }]
            });
            cachedFileHandle = handle;
            await writeToHandle(handle, built.html);
            notesState.saved_at = nowStr;
            if (viewerState) notesState.rois = built.state.rois;
            syncNotesView();
            setDirty(false);
            try { localStorage.removeItem(storageKey); } catch (e) {}
            if (draftStatus) draftStatus.textContent = 'Linked & saved: ' + handle.name + ' (Auto-save active)';
            showToast('Linked & saved: ' + handle.name + ' (auto-save active)', 'ok');
            return;
          } catch (err) {
            if (err && err.name === 'AbortError') return;
          }
        }

        const blob = new Blob([built.html], { type: 'text/html;charset=utf-8' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = filename;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1500);
        if (draftStatus) draftStatus.textContent = 'Downloaded copy (' + nowStr + ') — replace original file or open via ThermalSim';
        showToast('Downloaded copy (replace original file; browser blocks silent file:// write)', 'warn');
      } finally {
        isSaving = false;
      }
    }

    if (saveHtmlBtn) {
      saveHtmlBtn.addEventListener('click', evt => saveReportHtml({ forcePicker: !!evt.shiftKey, silent: false }));
    }
    if (editorSaveBtn) {
      editorSaveBtn.addEventListener('click', evt => saveReportHtml({ forcePicker: !!evt.shiftKey, silent: false }));
    }

    window.addEventListener('keydown', evt => {
      if ((evt.ctrlKey || evt.metaKey) && String(evt.key || '').toLowerCase() === 's') {
        evt.preventDefault();
        saveReportHtml({ forcePicker: !!evt.shiftKey, silent: false });
      }
    });

    window.addEventListener('beforeunload', evt => {
      if (isDirty) {
        evt.preventDefault();
        evt.returnValue = '';
      }
    });

    /* Interactive Per-Pad Transient Chart */
    const padChartNode = document.getElementById('pad-transient-data');
    if (padChartNode) {
      let padPayload = null;
      try { padPayload = JSON.parse(padChartNode.textContent); } catch (err) { console.error('Failed to parse pad transient payload', err); }
      const padSvg = document.getElementById('pad-transient-svg');
      const padLegend = document.getElementById('pad-transient-legend');
      const padTip = document.getElementById('pad-chart-tooltip');
      const padAllBtn = document.getElementById('pad-legend-all');
      const padNoneBtn = document.getElementById('pad-legend-none');
      const padCsvBtn = document.getElementById('pad-export-csv');
      const metricBtns = document.querySelectorAll('.seg-btn[data-pad-metric]');

      if (padPayload && Array.isArray(padPayload.times_s) && padPayload.times_s.length >= 2 && Array.isArray(padPayload.pads) && padPayload.pads.length && padSvg && padLegend) {
        const times = padPayload.times_s;
        const pads = padPayload.pads;
        const padState = {
          metric: 'max',
          visible: pads.map(() => true)
        };
        const W = 820, H = 290, PL = 56, PR = 24, PT = 22, PB = 38;
        const PW = W - PL - PR, PH = H - PT - PB;
        const tMin = Number(times[0]), tMax = Number(times[times.length - 1]) > Number(times[0]) ? Number(times[times.length - 1]) : Number(times[0]) + 1.0;

        function padSeries(pad) {
          if (padState.metric === 'tj') return pad.tj_c || [];
          return padState.metric === 'avg' ? (pad.avg_c || pad.max_c || []) : (pad.max_c || pad.avg_c || []);
        }
        function sx(t) { return PL + ((Number(t) - tMin) / (tMax - tMin)) * PW; }
        function renderPadChart() {
          const yVals = [];
          pads.forEach((p, idx) => {
            if (!padState.visible[idx]) return;
            const arr = padSeries(p);
            for (let i = 0; i < arr.length; i++) {
              if (arr[i] !== null && arr[i] !== undefined && isFinite(arr[i])) yVals.push(Number(arr[i]));
            }
          });
          let yLo = 20.0, yHi = 80.0;
          if (yVals.length) {
            const yMin = Math.min.apply(null, yVals);
            const yMax = Math.max.apply(null, yVals);
            const span = Math.max(yMax - yMin, 1.0);
            yLo = yMin - span * 0.08;
            yHi = yMax + span * 0.12;
          }
          function sy(v) { return PT + PH - ((Number(v) - yLo) / Math.max(yHi - yLo, 1e-9)) * PH; }

          const parts = [];
          for (let i = 0; i < 5; i++) {
            const frac = i / 4.0;
            const yy = PT + PH - frac * PH;
            const val = yLo + frac * (yHi - yLo);
            parts.push('<line x1=\\'' + PL + '\\' y1=\\'' + yy.toFixed(1) + '\\' x2=\\'' + (PL + PW) + '\\' y2=\\'' + yy.toFixed(1) + '\\' stroke=\\'#e2e8f0\\' stroke-width=\\'1\\'/>');
            parts.push('<text x=\\'' + (PL - 8) + '\\' y=\\'' + (yy + 4).toFixed(1) + '\\' text-anchor=\\'end\\' font-size=\\'10.5\\' fill=\\'#64748b\\'>' + val.toFixed(1) + ' C</text>');
          }
          for (let i = 0; i < 5; i++) {
            const frac = i / 4.0;
            const xx = PL + frac * PW;
            const tTick = tMin + frac * (tMax - tMin);
            parts.push('<line x1=\\'' + xx.toFixed(1) + '\\' y1=\\'' + PT + '\\' x2=\\'' + xx.toFixed(1) + '\\' y2=\\'' + (PT + PH) + '\\' stroke=\\'#f1f5f9\\' stroke-width=\\'1\\'/>');
            parts.push('<text x=\\'' + xx.toFixed(1) + '\\' y=\\'' + (PT + PH + 16) + '\\' text-anchor=\\'middle\\' font-size=\\'10.5\\' fill=\\'#64748b\\'>' + Number(tTick.toPrecision(3)) + ' s</text>');
          }
          parts.push('<rect x=\\'' + PL + '\\' y=\\'' + PT + '\\' width=\\'' + PW + '\\' height=\\'' + PH + '\\' fill=\\'none\\' stroke=\\'#cbd5e1\\' stroke-width=\\'1\\'/>');

          let anyVisible = false;
          pads.forEach((p, idx) => {
            if (!padState.visible[idx]) return;
            const arr = padSeries(p);
            const color = p.color || '#0f5ea8';
            const pts = [];
            for (let k = 0; k < Math.min(times.length, arr.length); k++) {
              if (arr[k] === null || arr[k] === undefined || !isFinite(arr[k])) continue;
              pts.push(sx(times[k]).toFixed(1) + ',' + sy(arr[k]).toFixed(1));
            }
            if (pts.length >= 2) {
              anyVisible = true;
              parts.push('<polyline points=\\'' + pts.join(' ') + '\\' fill=\\'none\\' stroke=\\'' + esc(color) + '\\' stroke-width=\\'2.2\\' stroke-linecap=\\'round\\' stroke-linejoin=\\'round\\'/>');
              const lastV = Number(arr[arr.length - 1]);
              const lastX = sx(times[times.length - 1]);
              const lastY = sy(lastV);
              parts.push('<circle cx=\\'' + lastX.toFixed(1) + '\\' cy=\\'' + lastY.toFixed(1) + '\\' r=\\'3\\' fill=\\'#fff\\' stroke=\\'' + esc(color) + '\\' stroke-width=\\'2\\'/>');
            }
          });
          if (!anyVisible) {
            parts.push('<text x=\\'' + (PL + PW / 2).toFixed(1) + '\\' y=\\'' + (PT + PH / 2).toFixed(1) + '\\' text-anchor=\\'middle\\' font-size=\\'12\\' fill=\\'#64748b\\'>All pads hidden — click a pad in the legend below to show its curve.</text>');
          }
          parts.push('<text x=\\'' + (PL + PW / 2).toFixed(1) + '\\' y=\\'' + (H - 4) + '\\' text-anchor=\\'middle\\' font-size=\\'10.5\\' fill=\\'#64748b\\'>Simulation Time (s) — ' + (padState.metric === 'tj' ? 'Junction (T_j)' : (padState.metric === 'avg' ? 'Pad Average' : 'Pad Hotspot (Max)')) + '</text>');
          parts.push('<line id=\\'pad-hover-line\\' x1=\\'0\\' y1=\\'' + PT + '\\' x2=\\'0\\' y2=\\'' + (PT + PH) + '\\' stroke=\\'#64748b\\' stroke-width=\\'1\\' stroke-dasharray=\\'3,3\\' style=\\'display:none\\'/>');
          parts.push('<g id=\\'pad-hover-dots\\'></g>');
          padSvg.innerHTML = parts.join('');

          padLegend.innerHTML = '';
          pads.forEach((p, idx) => {
            const arr = padSeries(p);
            const fin = arr.length ? Number(arr[arr.length - 1]) : null;
            const pk = arr.length ? Math.max.apply(null, arr.map(Number)) : null;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'pad-legend-item' + (padState.visible[idx] ? '' : ' is-hidden');
            btn.setAttribute('aria-pressed', padState.visible[idx] ? 'true' : 'false');
            btn.setAttribute('data-pad-idx', String(idx));
            const valTxt = fin !== null && isFinite(fin) ? (fin.toFixed(1) + ' C (peak ' + pk.toFixed(1) + ')') : 'n/a';
            btn.innerHTML = '<span class=\\'pad-legend-dot\\' style=\\'background:' + esc(p.color || '#0f5ea8') + '\\'></span>' +
              '<span>' + esc(p.name) + '</span>' +
              '<span class=\\'pad-legend-val\\'>' + esc(valTxt) + '</span>';
            padLegend.appendChild(btn);
          });
        }

        metricBtns.forEach(btn => {
          btn.addEventListener('click', () => {
            const m = btn.getAttribute('data-pad-metric');
            if (!m || m === padState.metric) return;
            padState.metric = m;
            metricBtns.forEach(b => b.classList.toggle('is-active', b.getAttribute('data-pad-metric') === m));
            renderPadChart();
          });
        });
        padLegend.addEventListener('click', evt => {
          const item = evt.target.closest('.pad-legend-item');
          if (!item) return;
          const idx = parseInt(item.getAttribute('data-pad-idx'), 10);
          if (!isNaN(idx) && idx >= 0 && idx < padState.visible.length) {
            padState.visible[idx] = !padState.visible[idx];
            renderPadChart();
          }
        });
        if (padAllBtn) {
          padAllBtn.addEventListener('click', () => {
            padState.visible = pads.map(() => true);
            renderPadChart();
          });
        }
        if (padNoneBtn) {
          padNoneBtn.addEventListener('click', () => {
            padState.visible = pads.map(() => false);
            renderPadChart();
          });
        }
        if (padCsvBtn) {
          padCsvBtn.addEventListener('click', () => {
            const visiblePads = pads.filter((_, idx) => padState.visible[idx]);
            const exportPads = visiblePads.length ? visiblePads : pads;
            function csvCell(v) {
              const s = String(v == null ? '' : v);
              return /[",\\n\\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
            }
            const hasTj = exportPads.some(p => Array.isArray(p.tj_c) && p.tj_c.length);
            const headers = ['time_s'];
            exportPads.forEach(p => {
              headers.push(p.name + '_hotspot_C', p.name + '_avg_C');
              if (hasTj) headers.push(p.name + '_tj_C');
            });
            const lines = [headers.map(csvCell).join(',')];
            for (let i = 0; i < times.length; i++) {
              const row = [times[i]];
              exportPads.forEach(p => {
                const mx = p.max_c && i < p.max_c.length ? p.max_c[i] : '';
                const av = p.avg_c && i < p.avg_c.length ? p.avg_c[i] : '';
                row.push(mx, av);
                if (hasTj) {
                  const tj = p.tj_c && i < p.tj_c.length ? p.tj_c[i] : '';
                  row.push(tj);
                }
              });
              lines.push(row.map(csvCell).join(','));
            }
            const blob = new Blob([lines.join('\\n')], { type: 'text/csv;charset=utf-8' });
            const a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = 'pad_transient_temperatures.csv';
            a.click();
            setTimeout(() => URL.revokeObjectURL(a.href), 1500);
            showToast('Exported CSV (' + exportPads.length + ' pad(s))', 'ok');
          });
        }

        padSvg.addEventListener('mousemove', evt => {
          const r = padSvg.getBoundingClientRect();
          if (!r.width || !r.height) return;
          const xSvg = ((evt.clientX - r.left) / r.width) * W;
          if (xSvg < PL || xSvg > PL + PW) {
            const hl = document.getElementById('pad-hover-line');
            const hd = document.getElementById('pad-hover-dots');
            if (hl) hl.style.display = 'none';
            if (hd) hd.innerHTML = '';
            if (padTip) padTip.style.display = 'none';
            return;
          }
          const tTarget = tMin + ((xSvg - PL) / PW) * (tMax - tMin);
          let bestIdx = 0, bestDist = Infinity;
          for (let i = 0; i < times.length; i++) {
            const d = Math.abs(Number(times[i]) - tTarget);
            if (d < bestDist) { bestDist = d; bestIdx = i; }
          }
          const tSnap = Number(times[bestIdx]);
          const xSnap = sx(tSnap);
          const hl = document.getElementById('pad-hover-line');
          const hd = document.getElementById('pad-hover-dots');
          if (hl) {
            hl.setAttribute('x1', xSnap.toFixed(1));
            hl.setAttribute('x2', xSnap.toFixed(1));
            hl.style.display = 'block';
          }
          const yVals = [];
          pads.forEach((p, idx) => {
            if (!padState.visible[idx]) return;
            const arr = padSeries(p);
            for (let i = 0; i < arr.length; i++) if (isFinite(arr[i])) yVals.push(Number(arr[i]));
          });
          let yLo = 20.0, yHi = 80.0;
          if (yVals.length) {
            const yMin = Math.min.apply(null, yVals), yMax = Math.max.apply(null, yVals), span = Math.max(yMax - yMin, 1.0);
            yLo = yMin - span * 0.08; yHi = yMax + span * 0.12;
          }
          const rows = [];
          const dots = [];
          pads.forEach((p, idx) => {
            if (!padState.visible[idx]) return;
            const arr = padSeries(p);
            if (bestIdx >= arr.length) return;
            const val = Number(arr[bestIdx]);
            if (!isFinite(val)) return;
            const cy = PT + PH - ((val - yLo) / Math.max(yHi - yLo, 1e-9)) * PH;
            const color = p.color || '#0f5ea8';
            dots.push('<circle cx=\\'' + xSnap.toFixed(1) + '\\' cy=\\'' + cy.toFixed(1) + '\\' r=\\'3.5\\' fill=\\'' + esc(color) + '\\' stroke=\\'#fff\\' stroke-width=\\'1.5\\'/>');
            rows.push({ name: p.name, color: color, val: val });
          });
          if (hd) hd.innerHTML = dots.join('');
          rows.sort((a, b) => b.val - a.val);
          if (padTip) {
            if (!rows.length) { padTip.style.display = 'none'; return; }
            const lines = ['<strong>t = ' + tSnap.toFixed(2) + ' s</strong> (' + (padState.metric === 'avg' ? 'Avg' : 'Hotspot') + ')'];
            rows.forEach(item => {
              lines.push('<span style=\\'color:' + esc(item.color) + '\\'>&#9679;</span> ' + esc(item.name) + ': <strong>' + item.val.toFixed(2) + ' C</strong>');
            });
            padTip.innerHTML = lines.join('<br>');
            padTip.style.left = (evt.clientX + 16) + 'px';
            padTip.style.top = (evt.clientY + 16) + 'px';
            padTip.style.display = 'block';
          }
        });
        padSvg.addEventListener('mouseleave', () => {
          const hl = document.getElementById('pad-hover-line');
          const hd = document.getElementById('pad-hover-dots');
          if (hl) hl.style.display = 'none';
          if (hd) hd.innerHTML = '';
          if (padTip) padTip.style.display = 'none';
        });

        renderPadChart();
      }
    }
  });
})();
</script>
"""


def _fmt(val, suffix=""):
    """Format a value for display in the report."""
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.4f}{suffix}"
    return f"{val}{suffix}"


def _esc(text):
    """HTML-escape a text value."""
    return html.escape(text if text is not None else "")


def _json_for_script(data):
    """Serialize JSON for safe embedding in a script tag."""
    return (
        json.dumps(data, separators=(",", ":"), ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _fmt_num(value, digits=4, suffix=""):
    """Format a numeric value with explicit precision."""
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except Exception:
        return _fmt(value, suffix)


def _fmt_compact(value, suffix=""):
    """Format very small and very large numbers compactly."""
    if value is None:
        return "n/a"
    try:
        val = float(value)
    except Exception:
        return _fmt(value, suffix)
    if val == 0.0:
        return f"0{suffix}"
    if abs(val) < 1e-3 or abs(val) >= 1e4:
        return f"{val:.4e}{suffix}"
    return f"{val:.4f}{suffix}"


def _inline_markdown_safe(escaped_text):
    """Convert inline markdown (**bold**, *italic*, `code`) on already-escaped text."""
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped_text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def _render_markdown_safe(text):
    """Safely render a subset of Markdown to HTML (HTML-escapes input first)."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return ""
    out = []
    list_tag = None
    para = []

    def flush_para():
        if para:
            out.append(f"<p>{_inline_markdown_safe(_esc(' '.join(para)))}</p>")
            para.clear()

    def close_list():
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    for raw_line in raw.split("\n"):
        line = raw_line.strip()
        if not line:
            flush_para()
            close_list()
            continue
        if re.match(r"^---+$", line):
            flush_para()
            close_list()
            out.append("<hr>")
            continue
        hm = re.match(r"^(#{1,3})\s+(.*)$", line)
        if hm:
            flush_para()
            close_list()
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{_inline_markdown_safe(_esc(hm.group(2)))}</h{lvl}>")
            continue
        cm = re.match(r"^[-*]\s+\[([ xX])\]\s+(.*)$", line)
        if cm:
            flush_para()
            if list_tag != "ul":
                close_list()
                out.append("<ul>")
                list_tag = "ul"
            mark = "&#9745; " if cm.group(1).lower() == "x" else "&#9744; "
            out.append(f"<li>{mark}{_inline_markdown_safe(_esc(cm.group(2)))}</li>")
            continue
        ulm = re.match(r"^[-*]\s+(.*)$", line)
        if ulm:
            flush_para()
            if list_tag != "ul":
                close_list()
                out.append("<ul>")
                list_tag = "ul"
            out.append(f"<li>{_inline_markdown_safe(_esc(ulm.group(1)))}</li>")
            continue
        olm = re.match(r"^\d+\.\s+(.*)$", line)
        if olm:
            flush_para()
            if list_tag != "ol":
                close_list()
                out.append("<ol>")
                list_tag = "ol"
            out.append(f"<li>{_inline_markdown_safe(_esc(olm.group(1)))}</li>")
            continue
        close_list()
        para.append(line)

    flush_para()
    close_list()
    return "".join(out)


def _table_html(headers, rows, empty_text="n/a", table_class=""):
    """Render a simple HTML table."""
    class_attr = f" class='{_esc(table_class)}'" if table_class else ""
    thead = "".join(f"<th>{_esc(str(header))}</th>" for header in headers)
    if rows:
        body = "\n".join(
            "<tr>" + "".join(f"<td>{_esc(str(cell))}</td>" for cell in row) + "</tr>"
            for row in rows
        )
    else:
        body = f"<tr><td colspan='{len(headers)}'>{_esc(empty_text)}</td></tr>"
    return (
        f"<div class='table-wrap'><table{class_attr}>"
        f"<thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _mapping_table_html(mapping, empty_text="n/a", key_label="Key", value_label="Value"):
    """Render a mapping as a two-column HTML table."""
    rows = [(str(key), _fmt(value)) for key, value in mapping.items()]
    return _table_html([key_label, value_label], rows, empty_text=empty_text)


def _details_block(title, body_html, open_by_default=False):
    """Render a collapsible details block."""
    open_attr = " open" if open_by_default else ""
    return (
        f"<details{open_attr}>"
        f"<summary>{_esc(title)}</summary>"
        f"<div class='details-body'>{body_html}</div>"
        f"</details>"
    )


def _section_note_box(section_key):
    """Render an optional per-section note container (hidden in view/print when empty)."""
    return (
        f"<div class='section-note-box' data-section-note='{_esc(section_key)}'>"
        "<div class='section-note-callout'></div>"
        "<div class='section-note-editor'>"
        f"<textarea placeholder='Add optional note for {_esc(section_key)} (Markdown supported)...'></textarea>"
        "</div></div>"
    )


def _section_header(title, section_key=None, accent_thermal=False):
    """Render a consistent section header with optional + Note trigger."""
    bar_cls = "section-accent-bar section-accent-bar--thermal" if accent_thermal else "section-accent-bar"
    note_btn = (
        f"<button type='button' class='btn btn--sm btn--ghost section-note-trigger print-hide-col' "
        f"data-target-note='{_esc(section_key)}'>+ Note</button>"
        if section_key
        else ""
    )
    return (
        "<div class='section-head'>"
        f"<h2 class='section-title'><span class='{bar_cls}'></span>{_esc(title)}</h2>"
        f"{note_btn}"
        "</div>"
    )


def _build_cards(rows):
    """Render compact metric cards."""
    cards = []
    for label, value, detail in rows:
        detail_html = f"<p class='metric-detail'>{_esc(detail)}</p>" if detail else ""
        cards.append(
            "<article class='metric-card metric-card--featured'>"
            f"<p class='metric-label'>{_esc(label)}</p>"
            f"<p class='metric-value'>{_esc(value)}</p>"
            f"{detail_html}</article>"
        )
    return "<div class='summary-grid'>" + "".join(cards) + "</div>"


def _build_snapshot_items(out_dir, snapshot_files):
    """Normalize snapshot metadata."""
    snapshot_items = []
    if snapshot_files is not None:
        for item in snapshot_files:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                t_val, fname = item
            else:
                fname = os.path.basename(str(item))
                match = re.search(r"_t([0-9.]+)", fname)
                t_val = float(match.group(1)) if match else None
            snapshot_items.append((t_val, os.path.basename(fname)))
    else:
        try:
            import glob
            for path in glob.glob(os.path.join(out_dir, "snap_*.png")):
                fname = os.path.basename(path)
                match = re.search(r"_t([0-9.]+)", fname)
                t_val = float(match.group(1)) if match else None
                snapshot_items.append((t_val, fname))
        except Exception:
            snapshot_items = []
    snapshot_items.sort(key=lambda item: (item[0] if item[0] is not None else 1e9, item[1]))
    return snapshot_items


def _resolve_grid_summary(settings, interactive_heatmap, k_norm_info):
    """Resolve grid dimensions, requested/actual resolution, and compute budget details."""
    layers = (interactive_heatmap or {}).get("layers", [])
    grid_label = "n/a"
    if layers:
        grid_rows = (interactive_heatmap or {}).get("original_rows", layers[0].get("rows", 0))
        grid_cols = (interactive_heatmap or {}).get("original_cols", layers[0].get("cols", 0))
        grid_label = f"{grid_rows} x {grid_cols}"
    actual_res = (k_norm_info or {}).get("grid_res_mm")
    if actual_res is None:
        actual_res = (interactive_heatmap or {}).get("original_res_mm")
    if actual_res is None:
        actual_res = (interactive_heatmap or {}).get("res_mm")
    requested_res = (k_norm_info or {}).get("grid_requested_res_mm", settings.get("res"))
    res_detail = grid_label
    detail_level = str((k_norm_info or {}).get("grid_detail_level", "") or "")
    node_budget = (k_norm_info or {}).get("grid_node_budget")
    if detail_level and detail_level != "legacy":
        detail_label = detail_level.replace("_", " ").title()
        limit_mode = f"{detail_label} compute budget"
        if node_budget is not None:
            limit_mode += f" ({int(node_budget):,} nodes)"
    else:
        limit_mode = (
            "expert grid limits enabled"
            if (k_norm_info or {}).get("grid_expert_limits")
            else "default grid limits"
        )
    max_cells = (k_norm_info or {}).get("grid_max_cells")
    target_cells = (k_norm_info or {}).get("grid_target_cells")
    if actual_res is not None and requested_res is not None:
        try:
            if abs(float(actual_res) - float(requested_res)) > 1e-9:
                limit_detail = ""
                if not detail_level and max_cells is not None and target_cells is not None:
                    limit_detail = f"; limit: {int(max_cells)} -> {int(target_cells)} cells"
                res_detail = (
                    f"requested: {float(requested_res):.3f} mm; "
                    f"auto-coarsened to {float(actual_res):.3f} mm; "
                    f"grid: {grid_label}{limit_detail}; {limit_mode}"
                )
            else:
                res_detail = f"{grid_label}; {limit_mode}"
        except Exception:
            pass
    area_fraction = (k_norm_info or {}).get("area_fraction")
    if area_fraction is not None:
        try:
            res_detail += f"; simulation area: {float(area_fraction) * 100.0:.0f}% of board"
        except Exception:
            pass
    return actual_res, res_detail, grid_label, limit_mode


def _build_summary_metrics(
    settings,
    interactive_heatmap,
    k_norm_info,
    snapshot_debug,
    electrical_summary=None,
    pad_rth_metrics=None,
):
    """Build two-tier executive summary: Hero KPI cards + compact metadata strip."""
    settings = settings or {}
    k_norm_info = k_norm_info or {}
    snapshot_debug = snapshot_debug or {}
    electrical_summary = electrical_summary or {}
    layers = (interactive_heatmap or {}).get("layers", [])
    top_layer = layers[0] if layers else None
    bottom_layer = layers[-1] if layers else None
    layer_max_values = [layer.get("max_c") for layer in layers if layer.get("max_c") is not None]
    final_max = max(layer_max_values) if layer_max_values else None
    overall_peak = k_norm_info.get("peak_board_c", final_max)

    actual_res, res_detail, _grid_label, _limit_mode = _resolve_grid_summary(
        settings, interactive_heatmap, k_norm_info
    )
    uniform_nodes = k_norm_info.get("equivalent_uniform_nodes") or k_norm_info.get("N")
    mesh_detail = f"{int(uniform_nodes):,} nodes" if uniform_nodes is not None else "Uniform"

    # Tier 1: Hero KPI cards
    peak_parts = []
    if "peak_board_time_s" in k_norm_info:
        peak_parts.append(f"at {k_norm_info['peak_board_time_s']:.6g} s")
        if final_max is not None:
            peak_parts.append(f"Final maximum {final_max:.2f} C")
        peak_parts.append("Final layers")
    if top_layer and top_layer.get("max_c") is not None:
        peak_parts.append(f"Top ({top_layer.get('name', 'Top')}): {float(top_layer.get('max_c')):.2f} C")
    if bottom_layer and bottom_layer.get("max_c") is not None and bottom_layer is not top_layer:
        peak_parts.append(f"Bot ({bottom_layer.get('name', 'Bot')}): {float(bottom_layer.get('max_c')):.2f} C")
    if overall_peak is not None and "amb" in settings:
        try:
            delta_t = float(overall_peak) - float(settings.get("amb"))
            peak_parts.append(f"ΔT +{delta_t:.1f} K")
        except Exception:
            pass
    hero_cards = [
        (
            "Overall Peak",
            f"{float(overall_peak):.2f} C" if overall_peak is not None else "n/a",
            " · ".join(peak_parts) if peak_parts else None,
            "metric-card metric-card--thermal",
        ),
        (
            "Input Power",
            f"{float(k_norm_info.get('pin_w')):.3f} W" if k_norm_info.get("pin_w") is not None else "n/a",
            f"Final Cooling: {float(k_norm_info.get('pout_final_w')):.3f} W"
            if k_norm_info.get("pout_final_w") is not None
            else None,
            "metric-card metric-card--featured",
        ),
    ]

    tj_candidates = [
        item for item in (pad_rth_metrics or [])
        if isinstance(item, dict) and item.get("t_j_c") is not None
    ]
    if tj_candidates:
        max_tj_item = max(tj_candidates, key=lambda item: float(item.get("peak_t_j_c", item["t_j_c"])))
        tj_detail_parts = [str(max_tj_item.get("name", ""))]
        if "peak_t_j_time_s" in max_tj_item:
            tj_detail_parts.append(f"Peak at {max_tj_item['peak_t_j_time_s']:.6g} s, final {max_tj_item['t_j_c']:.2f} C")
        if max_tj_item.get("rth_jc_k_w") is not None:
            tj_detail_parts.append(f"R_th,jc {float(max_tj_item['rth_jc_k_w']):.2f} K/W")
        hero_cards.append((
            "Max Junction (T_j)",
            _fmt_num(max_tj_item.get("peak_t_j_c", max_tj_item["t_j_c"]), 2, " C"),
            " · ".join(part for part in tj_detail_parts if part) or None,
            "metric-card metric-card--thermal",
        ))

    if k_norm_info.get("heatsink_enabled") and k_norm_info.get("heatsink_temp_c") is not None:
        t_hs = k_norm_info.get("heatsink_temp_c")
        rise = k_norm_info.get("heatsink_temp_rise_c")
        if rise is None and "amb" in settings:
            try:
                rise = float(t_hs) - float(settings.get("amb"))
            except Exception:
                rise = None
        tau = k_norm_info.get("heatsink_tau_s")
        detail_parts = []
        if rise is not None:
            detail_parts.append(f"+{_fmt_num(rise, 1, ' K')}")
        if tau is not None:
            try:
                tau_val = float(tau)
                detail_parts.append("instantaneous" if tau_val <= 0.0 else f"tau {_fmt_num(tau_val, 1, ' s')}")
            except Exception:
                pass
        env_mode_hero = str(
            k_norm_info.get("environment_mode")
            or settings.get("environment_mode")
            or "open_air"
        ).strip().lower()
        is_closed_enc = env_mode_hero == "closed_enclosure"
        hero_cards.append((
            "Enclosure Temp" if is_closed_enc else "Heatsink Temp",
            _fmt_num(t_hs, 2, " C"),
            " · ".join(detail_parts) if detail_parts else None,
            "metric-card metric-card--featured",
        ))

        p_hs = k_norm_info.get("heatsink_power_w")
        p_air = k_norm_info.get("pcb_convection_power_w")
        frac = k_norm_info.get("heatsink_power_fraction")
        if frac is None and p_hs is not None and p_air is not None:
            try:
                total_p = float(p_hs) + float(p_air)
                frac = float(p_hs) / total_p if total_p > 1e-12 else 0.0
            except Exception:
                frac = None
        if is_closed_enc:
            p_pad = k_norm_info.get("heatsink_pad_flux_w")
            p_int = k_norm_info.get("enclosure_convection_total_w")
            split_value = f"{_fmt_num(p_hs, 2, ' W')} (100.0%)"
            split_detail = (
                f"TIM pad: {_fmt_num(p_pad, 2, ' W')} · Internal top/bot: {_fmt_num(p_int, 2, ' W')}"
                if (p_pad is not None or p_int is not None)
                else "100% via enclosure"
            )
        elif frac is not None:
            hs_pct = float(frac) * 100.0
            air_pct = max(0.0, 100.0 - hs_pct)
            split_value = f"{_fmt_num(p_hs, 2, ' W')} ({hs_pct:.1f}%)"
            split_detail = f"PCB air: {_fmt_num(p_air, 2, ' W')} ({air_pct:.1f}%)" if p_air is not None else None
        else:
            split_value = _fmt_num(p_hs, 2, " W")
            split_detail = f"PCB air: {_fmt_num(p_air, 2, ' W')}" if p_air is not None else None
        hero_cards.append((
            "Heat Removal Split",
            split_value,
            split_detail,
            "metric-card metric-card--featured",
        ))

    nets = electrical_summary.get("nets", []) or []
    if nets:
        total_loss = electrical_summary.get("total_loss_w")
        max_j = max((float(n.get("max_current_density_a_mm2", 0.0) or 0.0) for n in nets), default=0.0)
        hero_cards.append((
            "Copper Loss",
            _fmt_compact(total_loss, " W"),
            f"Peak J: {max_j:.2f} A/mm² · {len(nets)} net(s)" if max_j > 0.0 else f"{len(nets)} active net(s)",
            "metric-card metric-card--featured",
        ))

    warnings_list = _current_path_warnings(electrical_summary, k_norm_info)
    if warnings_list:
        hero_cards.append((
            "Diagnostics Warnings",
            f"{len(warnings_list)} warning(s)",
            "Review electrical / grid notices below",
            "metric-card metric-card--warn",
        ))

    hero_html = "<div class='hero-kpi-grid'>" + "".join(
        f"<article class='{cls}'>"
        f"<p class='metric-label'>{_esc(label)}</p>"
        f"<p class='metric-value'>{_esc(value)}</p>"
        + (f"<p class='metric-detail'>{_esc(detail)}</p>" if detail else "")
        + "</article>"
        for label, value, detail, cls in hero_cards
    ) + "</div>"

    # Tier 2: Compact Run Metadata Strip
    dur_val = "Steady-State" if settings.get("steady_state") else (
        f"{float(settings.get('time', 0.0)):.2f} s" if "time" in settings else "n/a"
    )
    meta_items = [
        ("Duration / Mode", dur_val, None),
        ("Ambient", f"{float(settings.get('amb', 0.0)):.2f} C" if "amb" in settings else "n/a", None),
        ("Resolution", f"{float(actual_res):.3f} mm" if actual_res is not None else "n/a", res_detail),
        ("Visible Layers", str(len(layers)), ", ".join(layer.get("name", "") for layer in layers) if layers else None),
        ("Solver", str(k_norm_info.get("backend", "n/a")), f"steps: {k_norm_info.get('steps_total', 'n/a')}"),
        ("Mesh", "Uniform", mesh_detail),
        ("Snapshots", "enabled" if settings.get("snapshots") else "disabled", f"target: {settings.get('snap_count', 0)}"),
        ("Output Folder", os.path.basename(str(snapshot_debug.get("run_dir", ""))) or "n/a", None),
    ]
    strip_html = "<div class='meta-strip'>" + "".join(
        "<div class='meta-item'>"
        f"<div class='meta-item__k'>{_esc(k)}</div>"
        f"<div class='meta-item__v'>{_esc(v)}</div>"
        + (f"<div class='meta-item__sub'>{_esc(sub)}</div>" if sub else "")
        + "</div>"
        for k, v, sub in meta_items
    ) + "</div>"

    return hero_html + strip_html


def _build_image_card(title, path, empty_message, badge_text=None):
    """Render an image card for a static result image."""
    if path:
        src = _esc(os.path.basename(path))
        content = (
            f"<a class='image-link' href='{src}' target='_blank' rel='noopener'>"
            f"<img src='{src}' alt='{_esc(title)}'>"
            "</a>"
            "<div class='image-actions'>"
            f"<a href='{src}' target='_blank' rel='noopener'>Open full-size image</a>"
            "</div>"
        )
    else:
        content = f"<div class='empty-state'>{_esc(empty_message)}</div>"
    if title == "Geometry Preview":
        caption = "Inspect the mapped board geometry used for the simulation."
    elif title == "Joule Loss Map":
        caption = "Static per-layer map of current-induced copper losses."
    elif title == "Current Density Map":
        caption = "Static per-layer map of DC current density (A/mm^2) with peak-preserving pooling."
    else:
        caption = "Static export of the final multilayer temperature field."
    badge_html = f"<span class='pill pill--accent'>{_esc(badge_text)}</span>" if badge_text else ""
    return (
        "<article class='image-card'>"
        f"<div class='image-card__head'><h3>{_esc(title)}</h3>{badge_html}</div>"
        f"<p class='image-caption'>{_esc(caption)}</p>"
        f"{content}"
        "</article>"
    )


def _build_interactive_viewer(interactive_heatmap):
    """Render the interactive heatmap viewer block."""
    if not interactive_heatmap or not interactive_heatmap.get("layers"):
        return "<div class='empty-state'>Interactive heatmap data is not available for this run.</div>"
    payload_json = _json_for_script(interactive_heatmap)
    has_j = bool(interactive_heatmap.get("current_density_layers"))
    has_q = bool(interactive_heatmap.get("joule_loss_layers"))
    mode_select_html = ""
    if has_j or has_q:
        mode_options = ["<option value='temperature' selected>Temperature (°C)</option>"]
        if has_j:
            mode_options.append("<option value='current_density'>Current Density (A/mm²)</option>")
        if has_q:
            mode_options.append("<option value='joule_loss'>Joule Loss (mW/mm²)</option>")
        mode_select_html = (
            "<label for='heatmap-mode-select'>Display</label>"
            f"<select id='heatmap-mode-select' aria-label='Active display mode'>{''.join(mode_options)}</select>"
        )
    downsample_note_html = ""
    if interactive_heatmap.get("downsampled"):
        first_layer = interactive_heatmap["layers"][0]
        stride = int(interactive_heatmap.get("downsample_stride", 1) or 1)
        disp_rows = int(first_layer.get("rows", 0))
        disp_cols = int(first_layer.get("cols", 0))
        orig_rows = int(interactive_heatmap.get("original_rows", disp_rows))
        orig_cols = int(interactive_heatmap.get("original_cols", disp_cols))
        note_text = (
            f"Interactive preview downsampled {stride}x "
            f"({disp_rows}x{disp_cols} from {orig_rows}x{orig_cols}, "
            "hotspot-preserving peak pooling) for browser responsiveness."
        )
        downsample_note_html = f"<p class='viewer-help viewer-downsample-note'>{_esc(note_text)}</p>"
    return (
        "<div class='viewer-shell'>"
        "<div class='viewer-panel interactive-heatmap-panel'>"
        "<div class='viewer-controls'>"
        "<label for='heatmap-layer-select'>Layer</label>"
        "<select id='heatmap-layer-select' aria-label='Active heatmap layer'></select>"
        f"{mode_select_html}"
        "<label class='viewer-toggle' for='roi-apply-all-layers'>"
        "<input id='roi-apply-all-layers' type='checkbox' checked>"
        "<span>Apply ROI to all layers</span>"
        "</label>"
        "<button id='clear-current-rois' type='button'>Clear current layer</button>"
        "<button id='clear-all-rois' type='button'>Clear all</button>"
        "</div>"
        "<p class='viewer-help'>Hover to inspect cell values. Drag to create ROI rectangles; rename ROIs directly in the table below. With the checkbox enabled, the same ROI is evaluated on every visible layer.</p>"
        f"{downsample_note_html}"
        "<div class='legend-row'><div id='heatmap-legend-bar' class='legend-bar' aria-hidden='true'></div>"
        "<div class='legend-labels'><span id='legend-min'>n/a</span><span id='legend-max'>n/a</span></div></div>"
        "<div class='viewer-canvas-wrap'><div class='viewer-canvas-stage'>"
        "<canvas id='heatmap-canvas'></canvas><canvas id='roi-overlay'></canvas>"
        "</div></div>"
        "<p class='small' style='margin:8px 0 0'>Active layer: <strong id='active-layer-name'>n/a</strong></p>"
        "</div>"
        "<div class='viewer-panel roi-summary-panel'>"
        "<h3 class='section-title section-title--sub'>ROI Statistics</h3>"
        "<p class='roi-table-caption'>Global ROIs render one statistics row per visible layer. Current-layer clear leaves synced ROIs untouched.</p>"
        "<img id='roi-print-snapshot' class='print-only roi-print-img' alt='ROI snapshot'>"
        "<p class='print-only small'>Interactive canvas omitted in PDF unless ROIs are active. The table below captures the ROI rows present at print time.</p>"
        "<div id='roi-empty-state' class='empty-state'>No ROI selected yet.</div>"
        "<div class='roi-table-wrap'><table id='roi-table'><thead><tr>"
        "<th>ROI</th><th>Layer</th><th>Start</th><th>End</th><th>Size</th><th>Cells</th>"
        "<th>Min</th><th>Max</th><th>Avg</th><th class='print-hide-col'>Action</th>"
        "</tr></thead><tbody id='roi-table-body'></tbody></table></div>"
        "</div></div>"
        "<div id='heatmap-tooltip' class='viewer-tooltip'></div>"
        f"<script id='interactive-heatmap-data' type='application/json'>{payload_json}</script>"
    )


try:
    from .thermal_solver import resolve_heatsink_cp as _resolve_heatsink_cp
except ImportError:
    _HEATSINK_MATERIAL_CP = {
        "aluminium": 897.0,
        "copper": 385.0,
        "steel": 490.0,
        "magnesium": 1020.0,
    }

    def _resolve_heatsink_cp(settings):
        """Resolve specific heat capacity (J/(kg*K)) for the heatsink material."""
        mat = str((settings or {}).get("heatsink_material", "aluminium") or "aluminium").strip().lower()
        if mat == "custom":
            val = (settings or {}).get("heatsink_cp_j_kgk", 897.0)
            return max(0.0, float(897.0 if val is None else val))
        return float(_HEATSINK_MATERIAL_CP.get(mat, _HEATSINK_MATERIAL_CP["aluminium"]))


def _build_solver_physics_rows(settings, k_norm_info):
    """Build resolved convection and via-barrel parameter rows for report tables."""
    settings = settings or {}
    k_norm_info = k_norm_info or {}

    raw_top = k_norm_info.get("h_top")
    if raw_top is None:
        raw_top = settings.get("h_conv", 10.0)
    h_top = max(0.0, float(10.0 if raw_top is None else raw_top))

    raw_bot = k_norm_info.get("h_air_bottom")
    if raw_bot is None:
        raw_bot = settings.get("h_conv_bottom")
    h_bottom = h_top if raw_bot is None else max(0.0, float(raw_bot))

    raw_fill = k_norm_info.get("via_fill", settings.get("via_fill", "plated"))
    fill_norm = str(raw_fill or "plated").strip().lower().replace("-", "_")
    is_copper = fill_norm in {"copper", "copper_filled"}
    fill_label = "Copper-filled" if is_copper else "Plated (standard)"

    raw_plating = k_norm_info.get("via_plating_um", settings.get("via_plating_um", 25.0))
    via_plating_um = 25.0 if raw_plating is None else float(raw_plating)
    plating_label = (
        f"{_fmt_num(via_plating_um, 1, ' um')} (unused; copper-filled)"
        if is_copper
        else _fmt_num(via_plating_um, 1, " um")
    )

    env_mode = str(
        k_norm_info.get("environment_mode")
        or settings.get("environment_mode")
        or "open_air"
    ).strip().lower()
    is_closed_enc = env_mode == "closed_enclosure"
    rows = []
    if is_closed_enc:
        rows.append(("Environment", "Closed enclosure (to sink/housing)"))
        rows.append(("Convection Top", f"{_fmt_num(h_top, 1, ' W/(m^2*K)')} (internal -> enclosure)"))
        rows.append(("Convection Bottom", f"{_fmt_num(h_bottom, 1, ' W/(m^2*K)')} (internal -> enclosure)"))
    else:
        rows.append(("Convection Top", _fmt_num(h_top, 1, " W/(m^2*K)")))
        rows.append(("Convection Bottom", _fmt_num(h_bottom, 1, " W/(m^2*K)")))
    rows.extend([
        ("Via Fill", fill_label),
        ("Via Plating", plating_label),
    ])
    return rows


def _build_thermal_pad_section(settings, k_norm_info):
    """Render Thermal Pad / Enclosure settings and dynamic heatsink details when relevant."""
    settings = settings or {}
    k_norm_info = k_norm_info or {}
    inactive_reason = k_norm_info.get("heatsink_inactive_reason")
    heatsink_enabled = bool(k_norm_info.get("heatsink_enabled"))
    env_mode = str(
        k_norm_info.get("environment_mode")
        or settings.get("environment_mode")
        or "open_air"
    ).strip().lower()
    is_closed_enc = env_mode == "closed_enclosure"
    if not settings.get("use_heatsink") and not heatsink_enabled and not inactive_reason and not is_closed_enc:
        return ""

    raw_mode = k_norm_info.get("heatsink_mode") or settings.get("pad_sink_mode") or "fixed"
    mode = str(raw_mode).strip().lower()
    contact_factor = settings.get("pad_contact_factor", k_norm_info.get("pad_contact_factor", 0.2))
    rows = []
    if is_closed_enc:
        rows.append(("Environment", "Closed enclosure"))

    if mode == "heatsink" or heatsink_enabled:
        rows.append(("Thermal Pad Mode", "Dynamic heatsink (0D)"))
        rth = k_norm_info.get("heatsink_rth_kw", settings.get("heatsink_rth_kw"))
        mat_raw = str(settings.get("heatsink_material", "aluminium") or "aluminium").strip().lower()
        cp_val = _resolve_heatsink_cp(settings)
        mass_g = settings.get("heatsink_mass_g")
        c_hs = k_norm_info.get("heatsink_capacity_j_k")
        if c_hs is None and mass_g is not None and cp_val is not None:
            try:
                c_hs = max(0.0, float(mass_g)) * 1e-3 * max(0.0, float(cp_val))
            except Exception:
                c_hs = None
        tau_s = k_norm_info.get("heatsink_tau_s")
        if tau_s is None and c_hs is not None and rth is not None:
            try:
                tau_s = max(0.0, float(c_hs)) * max(0.0, float(rth))
            except Exception:
                tau_s = None

        mat_label = mat_raw.title()
        if cp_val is not None:
            mat_label = f"{mat_label} (c_p = {_fmt_num(cp_val, 1, ' J/kg·K')})"
        rows.append(("Heatsink R_th", _fmt_num(rth, 2, " K/W")))
        rows.append(("Heatsink Material", mat_label))
        rows.append(("Heatsink Mass", _fmt_num(mass_g, 1, " g")))
        rows.append(("Heatsink Capacity (C_hs)", _fmt_num(c_hs, 2, " J/K")))
        if tau_s is not None:
            try:
                tau_num = float(tau_s)
                tau_label = f"{_fmt_num(tau_num, 1, ' s')} (instantaneous)" if tau_num <= 0.0 else _fmt_num(tau_num, 1, " s")
            except Exception:
                tau_label = _fmt(tau_s, " s")
        else:
            tau_label = "n/a"
        rows.append(("Heatsink Time Constant (tau)", tau_label))
        rows.append(("Contact Factor", _fmt_num(contact_factor, 2)))
    else:
        rows.append(("Thermal Pad Mode", "Fixed temperature"))
        use_amb = bool(settings.get("pad_sink_temp_use_ambient", True))
        if use_amb or settings.get("pad_sink_temp_c") is None:
            sink_label = f"{_fmt_num(settings.get('amb'), 2, ' C')} (ambient)" if "amb" in settings else "Ambient"
        else:
            sink_label = _fmt_num(settings.get("pad_sink_temp_c"), 2, " C")
        rows.append(("Sink Temperature", sink_label))
        rows.append(("Contact Factor", _fmt_num(contact_factor, 2)))

    if inactive_reason:
        rows.append(("Thermal Pad Status", str(inactive_reason)))

    section_heading = "Thermal Pad / Enclosure" if is_closed_enc else "Thermal Pad"
    return (
        "<div class='spacer-sm'></div>"
        f"<h3 class='section-title section-title--sub'>{section_heading}</h3>"
        f"{_table_html(['Parameter', 'Value'], rows)}"
    )


def _build_transient_chart_svg(snapshot_debug):
    """Render an inline vector SVG transient temperature chart when >=2 stats points exist."""
    stats = (snapshot_debug or {}).get("stats") or []
    if not isinstance(stats, list):
        return ""
    pts = []
    for entry in stats:
        if not isinstance(entry, dict):
            continue
        t_val = entry.get("t")
        top_val = entry.get("max_top")
        bot_val = entry.get("max_bottom")
        if t_val is None or (top_val is None and bot_val is None):
            continue
        try:
            pts.append({
                "t": float(t_val),
                "top": float(top_val) if top_val is not None else None,
                "bot": float(bot_val) if bot_val is not None else None,
                "hs": float(entry["heatsink_temp_c"]) if entry.get("heatsink_temp_c") is not None else None,
            })
        except Exception:
            continue
    if len(pts) < 2:
        return ""
    pts.sort(key=lambda p: p["t"])

    t_min = pts[0]["t"]
    t_max = pts[-1]["t"]
    if t_max <= t_min:
        t_max = t_min + 1.0

    y_vals = [
        v for p in pts for v in (p["top"], p["bot"], p["hs"])
        if v is not None
    ]
    if not y_vals:
        return ""
    y_min = min(y_vals)
    y_max = max(y_vals)
    pad = max((y_max - y_min) * 0.12, 1.0)
    y_lo = y_min - pad * 0.4
    y_hi = y_max + pad

    w, h = 760, 240
    pl, pr, pt, pb = 54, 24, 28, 36
    pw = w - pl - pr
    ph = h - pt - pb

    def sx(t):
        return pl + ((t - t_min) / (t_max - t_min)) * pw

    def sy(v):
        return pt + ph - ((v - y_lo) / max(y_hi - y_lo, 1e-9)) * ph

    grid_lines = []
    for i in range(5):
        frac = i / 4.0
        yy = pt + ph - frac * ph
        val = y_lo + frac * (y_hi - y_lo)
        grid_lines.append(
            f"<line x1='{pl}' y1='{yy:.1f}' x2='{pl + pw}' y2='{yy:.1f}' stroke='#e2e8f0' stroke-width='1'/>"
            f"<text x='{pl - 8}' y='{yy + 4:.1f}' text-anchor='end' font-size='10.5' fill='#64748b'>{val:.1f} C</text>"
        )

    for i in range(5):
        frac = i / 4.0
        xx = pl + frac * pw
        t_tick = t_min + frac * (t_max - t_min)
        grid_lines.append(
            f"<line x1='{xx:.1f}' y1='{pt}' x2='{xx:.1f}' y2='{pt + ph}' stroke='#f1f5f9' stroke-width='1'/>"
            f"<text x='{xx:.1f}' y='{pt + ph + 16}' text-anchor='middle' font-size='10.5' fill='#64748b'>{t_tick:.2g} s</text>"
        )

    series_defs = [
        ("top", "Top Max", "#d9480f"),
        ("bot", "Bottom Max", "#0f5ea8"),
        ("hs", "Heatsink Temp", "#0d9488"),
    ]
    paths = []
    legend_items = []
    lx = pl
    for key, label, color in series_defs:
        coords = [(sx(p["t"]), sy(p[key]), p[key]) for p in pts if p[key] is not None]
        if len(coords) < 2:
            continue
        d_str = " ".join(
            ("M" if idx == 0 else "L") + f"{x:.1f},{y:.1f}"
            for idx, (x, y, _) in enumerate(coords)
        )
        paths.append(f"<path d='{d_str}' fill='none' stroke='{color}' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/>")
        for x, y, _ in coords:
            paths.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='3' fill='#fff' stroke='{color}' stroke-width='2'/>")
        end_x, end_y, end_v = coords[-1]
        paths.append(
            f"<text x='{min(end_x - 4, w - pr):.1f}' y='{max(end_y - 7, pt + 10):.1f}' "
            f"text-anchor='end' font-size='10.5' font-weight='700' fill='{color}'>{end_v:.1f} C</text>"
        )
        legend_items.append(
            f"<rect x='{lx}' y='6' width='12' height='4' rx='2' fill='{color}'/>"
            f"<text x='{lx + 17}' y='12' font-size='11' font-weight='600' fill='#334155'>{_esc(label)}</text>"
        )
        lx += len(label) * 7 + 36

    svg = (
        f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='Transient Temperature Trajectory'>"
        + "".join(legend_items)
        + "".join(grid_lines)
        + f"<rect x='{pl}' y='{pt}' width='{pw}' height='{ph}' fill='none' stroke='#cbd5e1' stroke-width='1'/>"
        + "".join(paths)
        + f"<text x='{pl + pw / 2:.1f}' y='{h - 4}' text-anchor='middle' font-size='10.5' fill='#64748b'>Simulation Time (s)</text>"
        + "</svg>"
    )
    return (
        "<div class='chart-card'>"
        "<h3 class='section-title section-title--sub'>Transient Temperature Trajectory</h3>"
        f"{svg}"
        "</div>"
    )


_PAD_CHART_COLORS = [
    "#d9480f", "#0f5ea8", "#0d9488", "#7c3aed",
    "#dc2626", "#d97706", "#059669", "#4f46e5",
    "#db2777", "#0284c7", "#65a30d", "#475569",
]


def _build_pad_transient_chart(pad_transient_history):
    """Render an interactive per-pad transient temperature chart (Hotspot/Avg toggle + clickable legend)."""
    if not isinstance(pad_transient_history, dict):
        return ""
    times = pad_transient_history.get("times_s") or []
    raw_pads = pad_transient_history.get("pads") or []
    if len(times) < 2 or not raw_pads:
        return ""

    pads = []
    for idx, p in enumerate(raw_pads):
        if not isinstance(p, dict):
            continue
        max_c = p.get("max_c") or []
        avg_c = p.get("avg_c") or []
        if len(max_c) < 2 and len(avg_c) < 2:
            continue
        pad_item = {
            "name": str(p.get("name") or f"Pad {idx + 1}"),
            "max_c": [float(v) for v in max_c],
            "avg_c": [float(v) for v in avg_c],
            "color": _PAD_CHART_COLORS[len(pads) % len(_PAD_CHART_COLORS)],
        }
        tj_c = p.get("tj_c") or []
        if len(tj_c) >= 2:
            pad_item["tj_c"] = [float(v) for v in tj_c]
        pads.append(pad_item)
    if not pads:
        return ""
    has_tj = any("tj_c" in p for p in pads)

    w, h, pl, pr, pt, pb = 820, 290, 56, 24, 22, 38
    pw, ph = w - pl - pr, h - pt - pb
    t_min = float(times[0])
    t_max = float(times[-1]) if float(times[-1]) > t_min else t_min + 1.0
    all_vals = [float(v) for p in pads for v in p["max_c"]]
    y_min = min(all_vals)
    y_max = max(all_vals)
    span = max(y_max - y_min, 1.0)
    y_lo = y_min - span * 0.08
    y_hi = y_max + span * 0.12

    def sx(t):
        return pl + ((float(t) - t_min) / (t_max - t_min)) * pw

    def sy(v):
        return pt + ph - ((float(v) - y_lo) / max(y_hi - y_lo, 1e-9)) * ph

    svg_parts = []
    for i in range(5):
        frac = i / 4.0
        yy = pt + ph - frac * ph
        val = y_lo + frac * (y_hi - y_lo)
        svg_parts.append(
            f"<line x1='{pl}' y1='{yy:.1f}' x2='{pl + pw}' y2='{yy:.1f}' stroke='#e2e8f0' stroke-width='1'/>"
            f"<text x='{pl - 8}' y='{yy + 4:.1f}' text-anchor='end' font-size='10.5' fill='#64748b'>{val:.1f} C</text>"
        )
    for i in range(5):
        frac = i / 4.0
        xx = pl + frac * pw
        t_tick = t_min + frac * (t_max - t_min)
        svg_parts.append(
            f"<line x1='{xx:.1f}' y1='{pt}' x2='{xx:.1f}' y2='{pt + ph}' stroke='#f1f5f9' stroke-width='1'/>"
            f"<text x='{xx:.1f}' y='{pt + ph + 16}' text-anchor='middle' font-size='10.5' fill='#64748b'>{t_tick:.3g} s</text>"
        )
    svg_parts.append(f"<rect x='{pl}' y='{pt}' width='{pw}' height='{ph}' fill='none' stroke='#cbd5e1' stroke-width='1'/>")

    legend_chips = []
    for p in pads:
        series = p["max_c"]
        pts_str = " ".join(
            f"{sx(times[k]):.1f},{sy(series[k]):.1f}"
            for k in range(min(len(times), len(series)))
        )
        color = p["color"]
        svg_parts.append(
            f"<polyline points='{pts_str}' fill='none' stroke='{color}' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'/>"
        )
        fin = series[-1]
        pk = max(series)
        legend_chips.append(
            f"<button type='button' class='pad-legend-item' aria-pressed='true'>"
            f"<span class='pad-legend-dot' style='background:{color}'></span>"
            f"<span>{_esc(p['name'])}</span>"
            f"<span class='pad-legend-val'>{fin:.1f} C (peak {pk:.1f})</span>"
            "</button>"
        )
    svg_parts.append(
        f"<text x='{pl + pw / 2:.1f}' y='{h - 4}' text-anchor='middle' font-size='10.5' fill='#64748b'>Simulation Time (s) — Pad Hotspot (Max)</text>"
    )

    payload_json = _json_for_script({"times_s": [float(t) for t in times], "pads": pads})
    return (
        "<div class='chart-card'>"
        "<div class='pad-chart-head'>"
        "<h3 class='section-title section-title--sub' style='margin:0'>Per-Pad Transient Temperature</h3>"
        "<div class='pad-chart-controls'>"
        "<div class='segmented-toggle' role='group' aria-label='Pad temperature metric'>"
        "<button type='button' class='seg-btn is-active' data-pad-metric='max'>Hotspot (Max)</button>"
        "<button type='button' class='seg-btn' data-pad-metric='avg'>Average (Avg)</button>"
        + ("<button type='button' class='seg-btn' data-pad-metric='tj'>Junction (T_j)</button>" if has_tj else "")
        + "</div>"
        "<button id='pad-legend-all' type='button' class='btn btn--sm btn--ghost'>All</button>"
        "<button id='pad-legend-none' type='button' class='btn btn--sm btn--ghost'>None</button>"
        "<button id='pad-export-csv' type='button' class='btn btn--sm'>Export CSV</button>"
        "</div></div>"
        "<div class='pad-chart-stage'>"
        f"<svg id='pad-transient-svg' viewBox='0 0 {w} {h}' role='img' aria-label='Per-Pad Transient Temperature'>"
        + "".join(svg_parts)
        + "</svg>"
        "<div id='pad-chart-tooltip' class='pad-chart-tooltip'></div>"
        "</div>"
        f"<div id='pad-transient-legend' class='pad-legend'>{''.join(legend_chips)}</div>"
        f"<script id='pad-transient-data' type='application/json'>{payload_json}</script>"
        "</div>"
    )


def _build_snapshot_stats_table(snapshot_debug):
    """Render Snapshot Statistics table when snapshot stats are recorded."""
    stats = (snapshot_debug or {}).get("stats") or []
    if not isinstance(stats, list) or not stats:
        return ""
    has_heatsink = any(
        isinstance(entry, dict) and entry.get("heatsink_temp_c") is not None
        for entry in stats
    )
    headers = ["Time", "Top Max", "Bottom Max"]
    if has_heatsink:
        headers.append("Heatsink Temp")
    headers.extend(["P_in", "P_out", "Energy", "Rel Error"])

    rows = []
    for entry in stats:
        if not isinstance(entry, dict):
            continue
        row = [
            _fmt_num(entry.get("t"), 2, " s"),
            _fmt_num(entry.get("max_top"), 2, " C"),
            _fmt_num(entry.get("max_bottom"), 2, " C"),
        ]
        if has_heatsink:
            row.append(_fmt_num(entry.get("heatsink_temp_c"), 2, " C"))
        row.extend([
            _fmt_num(entry.get("pin"), 3, " W"),
            _fmt_num(entry.get("pout"), 3, " W"),
            _fmt_num(entry.get("energy"), 3, " J"),
            _fmt_compact(entry.get("eps_rel")),
        ])
        rows.append(row)
    if not rows:
        return ""
    return (
        "<div class='spacer-sm'></div>"
        "<h3 class='section-title section-title--sub'>Snapshot Statistics</h3>"
        f"{_table_html(headers, rows)}"
    )


def _format_snapshot_time(t_val):
    """Format snapshot timestamp cleanly without collapsing sub-second runs."""
    val = float(t_val)
    if abs(val) < 1.0 and val != 0.0:
        return f"t = {val:.3g} s"
    if abs(val - round(val, 1)) < 1e-6:
        return f"t = {val:.1f} s"
    return f"t = {val:.3g} s" if abs(val) < 10.0 else f"t = {val:.4g} s"


def _build_snapshot_gallery(snapshot_items):
    """Render snapshot gallery HTML."""
    if not snapshot_items:
        return "<div class='empty-state'>No snapshots captured.</div>"
    cards = []
    for t_val, fname in snapshot_items:
        label = _format_snapshot_time(t_val) if t_val is not None else fname
        cards.append(
            "<figure class='snapshot-card'>"
            f"<a class='image-link' href='{_esc(fname)}' target='_blank' rel='noopener'>"
            f"<img src='{_esc(fname)}' alt='{_esc(label)}'>"
            "</a>"
            f"<figcaption>{_esc(label)}</figcaption>"
            f"<div class='image-actions'><a class='snapshot-link' href='{_esc(fname)}' target='_blank' rel='noopener'>Open snapshot</a></div>"
            "</figure>"
        )
    return "<div class='snapshot-grid'>" + "".join(cards) + "</div>"


def _current_path_warnings(electrical_summary, k_norm_info):
    """Collect prominent current-path report warnings."""
    warnings = list((electrical_summary or {}).get("warnings", []) or [])
    if (k_norm_info or {}).get("grid_auto_coarsened"):
        warnings.append(
            "Grid resolution was auto-coarsened from "
            f"{_fmt_num((k_norm_info or {}).get('grid_requested_res_mm'), 3, ' mm')} to "
            f"{_fmt_num((k_norm_info or {}).get('grid_res_mm'), 3, ' mm')}."
        )
    for net in (electrical_summary or {}).get("nets", []) or []:
        net_name = net.get("net", net.get("net_name", "n/a"))
        try:
            if int(net.get("connected_component_count", 0)) > 1:
                warnings.append(f"Net {net_name} has {net.get('connected_component_count')} mapped copper islands.")
        except Exception:
            pass
        terminals = net.get("terminal_diagnostics", []) or []
        sources = [t for t in terminals if float(t.get("current_a", 0.0) or 0.0) > 0.0]
        sinks = [t for t in terminals if float(t.get("current_a", 0.0) or 0.0) < 0.0]
        if terminals and (len(sources) != 1 or len(sinks) != 1):
            warnings.append(f"Net {net_name}: multiple terminals configured; single pad-to-pad resistance is not shown.")
        for term in terminals:
            if int(term.get("cell_count", 0) or 0) <= 0:
                warnings.append(f"{term.get('name', 'Terminal')}: no mapped copper cells under terminal.")
    unique = []
    seen = set()
    for item in warnings:
        text = str(item)
        if text not in seen:
            unique.append(text)
            seen.add(text)
    return unique


def _build_warning_block(warnings):
    """Render a warning block."""
    if not warnings:
        return "<div class='empty-state'>No current path diagnostics warnings.</div>"
    items = "".join(f"<li>{_esc(str(item))}</li>" for item in warnings)
    return f"<div class='warning-list'><strong>Warnings</strong><ul>{items}</ul></div>"


def _build_pad_rth_section(pad_power, pad_rth_metrics=None):
    """Render Heat Source Pad Thermal Resistance table or fallback Power per Pad table."""
    if not pad_rth_metrics:
        pad_rows = [(str(name), _fmt(power, " W")) for name, power in pad_power]
        return (
            "<h3 class='section-title section-title--sub'>Power per Pad</h3>"
            f"{_table_html(['Pad', 'Power'], pad_rows, empty_text='No pad power recorded.')}"
        )

    is_transient = any(
        str(item.get("metric_kind", "")).startswith("Z_th")
        for item in pad_rth_metrics
    )
    has_groups = any(int(item.get("pad_count") or 1) > 1 for item in pad_rth_metrics)
    has_junction = any(
        item.get("rth_jc_k_w") is not None or item.get("t_j_c") is not None
        for item in pad_rth_metrics
    )
    has_to_sink = any(item.get("rth_to_sink_k_w") is not None for item in pad_rth_metrics)
    has_tim_split = any(
        item.get("rth_top_to_bottom_k_w") is not None or item.get("rth_tim_k_w") is not None
        for item in pad_rth_metrics
    )
    is_multi_source = len(pad_rth_metrics) > 1 or any(
        item.get("is_isolated") is False for item in pad_rth_metrics
    )
    has_self = is_multi_source and any(
        item.get("rth_self_k_w") is not None for item in pad_rth_metrics
    )

    rth_prefix = "Z_th" if is_transient else "R_th"
    eff_header = "Z_th(t)" if is_transient else "R_th,eff"
    peak_header = "Z_th,peak(t)" if is_transient else "R_th,peak"
    headers = ["Source", "Pads"] if has_groups else ["Pad"]
    headers.extend(["Power", "T_avg", "T_max", "ΔT_avg", eff_header, peak_header])
    if has_junction:
        headers.extend(["R_th,jc", "T_j final" if is_transient else "T_j", f"{rth_prefix},ja"])
        if is_transient:
            headers.extend(["T_j peak", "Peak time", "C junction"])
    if has_to_sink:
        headers.append("R_th,pad->sink")
    if has_tim_split:
        headers.extend([f"{rth_prefix},Top→Bot", f"{rth_prefix},TIM"])
    if has_self:
        headers.extend(["R_th,self", "Coupling ΔT"])

    rows = []
    for item in pad_rth_metrics:
        pwr_val = item.get("power_w")
        power_str = (
            _fmt_num(pwr_val, 3, " W")
            if pwr_val is not None
            else str(item.get("power_label") or "n/a")
        )
        row = [str(item.get("name", ""))]
        if has_groups:
            p_cnt = int(item.get("pad_count") or 1)
            dist = item.get("distribution") or "area"
            row.append(f"{p_cnt} ({dist})" if p_cnt > 1 else "1")
        row.extend([
            power_str,
            _fmt_num(item.get("t_avg_c"), 2, " C"),
            _fmt_num(item.get("t_max_c"), 2, " C"),
            _fmt_num(item.get("delta_t_avg_c"), 2, " K"),
            _fmt_num(item.get("rth_eff_k_w"), 2, " K/W"),
            _fmt_num(item.get("rth_peak_k_w"), 2, " K/W"),
        ])
        if has_junction:
            rth_jc_v = item.get("rth_jc_k_w")
            tj_v = item.get("t_j_c")
            rth_ja_v = item.get("rth_ja_k_w")
            row.append(_fmt_num(rth_jc_v, 2, " K/W") if rth_jc_v is not None else "—")
            row.append(_fmt_num(tj_v, 2, " C") if tj_v is not None else "—")
            row.append(_fmt_num(rth_ja_v, 2, " K/W") if rth_ja_v is not None else "—")
            if is_transient:
                row.extend([_fmt_num(item.get("peak_t_j_c"), 2, " C"),
                            _fmt_num(item.get("peak_t_j_time_s"), 6, " s"),
                            _fmt_num(item.get("junction_capacity_j_k"), 6, " J/K")])
        if has_to_sink:
            row.append(_fmt_num(item.get("rth_to_sink_k_w"), 2, " K/W"))
        if has_tim_split:
            top_bot_val = item.get("rth_top_to_bottom_k_w")
            tim_val = item.get("rth_tim_k_w")
            row.append(f"{float(top_bot_val):.3f} K/W" if top_bot_val is not None else "—")
            row.append(f"{float(tim_val):.3f} K/W" if tim_val is not None else "—")
        if has_self:
            row.append(_fmt_num(item.get("rth_self_k_w"), 2, " K/W"))
            row.append(_fmt_num(item.get("coupling_delta_t_c"), 2, " K"))
        rows.append(row)

    note_text = (
        "R_th,eff = (T_avg - T_amb) / P includes other sources and fixed sink offsets. "
    )
    if has_self:
        note_text += " R_th,self isolates the response to the source alone. Coupling ΔT includes any sink offset."
    if is_transient:
        note_text += " Pad temperatures and layer maps show the final step. Peaks use all solved time steps."
    if has_tim_split:
        note_text += (
            " R_th,Top→Bot = (T_pad − T_bot) / P is the through-PCB resistance under the pad "
            "(vias + FR4; 0.000 K/W for bottom pads), R_th,TIM = (T_bot − T_sink) / P is the "
            "effective bottom-to-housing TIM resistance including bottom copper spreading, and "
            "R_th,pad→sink = R_th,Top→Bot + R_th,TIM for housing-cooled pads (non-TIM pads show —)."
        )
    if has_junction:
        note_text += (
            " Sources with R_th,jc use a coupled 0D junction node distributing heat across the pad(s) "
            "according to local thermal resistance, yielding T_j = T_avg + P * R_th,jc and "
            "R_th,ja = R_th,eff + R_th,jc (quasi-static in transient mode)."
        )
    note = f"<p class='section-note' style='margin:10px 0 0'>{_esc(note_text)}</p>"
    return (
        "<h3 class='section-title section-title--sub'>Heat Source Pad Thermal Resistance</h3>"
        f"{_table_html(headers, rows, empty_text='No pad thermal resistance recorded.')}"
        f"{note}"
    )


def _build_current_path_diagnostics(electrical_summary, k_norm_info):
    """Render full-width current-path diagnostics for the report."""
    if not electrical_summary or not electrical_summary.get("nets"):
        warnings = list((electrical_summary or {}).get("warnings", []) or [])
        if warnings:
            return _build_warning_block(warnings)
        return "<div class='empty-state'>No current path diagnostics recorded.</div>"

    nets = electrical_summary.get("nets", []) or []
    total_loss = electrical_summary.get("total_loss_w")
    total_source = sum(float(net.get("source_current_a", 0.0) or 0.0) for net in nets)
    total_sink = sum(float(net.get("sink_current_a", 0.0) or 0.0) for net in nets)
    max_cell = max((float(net.get("max_node_power_w", 0.0) or 0.0) for net in nets), default=0.0)
    max_j = max((float(net.get("max_current_density_a_mm2", 0.0) or 0.0) for net in nets), default=0.0)
    p99_j = max((float(net.get("p99_current_density_a_mm2", 0.0) or 0.0) for net in nets), default=0.0)
    max_via_i = max((float(net.get("max_via_current_a", 0.0) or 0.0) for net in nets), default=0.0)
    first_net = nets[0] if len(nets) == 1 else {}
    actual_res = (k_norm_info or {}).get("grid_res_mm")

    card_items = [
        ("Copper Loss", _fmt_compact(total_loss, " W"), "all active nets"),
        ("R_eff", _fmt_compact(first_net.get("effective_resistance_ohm"), " ohm") if first_net else "see table", "P / I_source^2"),
        ("V_eq", _fmt_compact(first_net.get("equivalent_voltage_drop_v"), " V") if first_net else "see table", "P / I_source"),
        ("Source/Sink Current", f"{_fmt_num(total_source, 4, ' A')} / {_fmt_num(total_sink, 4, ' A')}", "sum over active nets"),
        ("Max Cell Loss", _fmt_compact(max_cell, " W"), None),
        ("Actual Resolution", _fmt_num(actual_res, 3, " mm"), "used by electrical grid"),
    ]
    et_passes = electrical_summary.get("electro_thermal_passes")
    if et_passes is not None:
        init_loss = electrical_summary.get("initial_loss_w")
        coup_loss = electrical_summary.get("coupled_loss_w")
        pass_label = f"{int(et_passes)} pass" if int(et_passes) == 1 else f"{int(et_passes)} passes"
        detail_label = (
            f"{_fmt_compact(init_loss, ' W')} -> {_fmt_compact(coup_loss, ' W')}"
            if init_loss is not None and coup_loss is not None
            else "rho_cu(T)"
        )
        card_items.append(("Electro-Thermal Coupling", pass_label, detail_label))
    if max_j > 0.0:
        j_detail = f"P99: {p99_j:.2f} A/mm^2 | peak across nets" if p99_j > 0.0 else "peak across nets"
        card_items.append(("Max Current Density", f"{max_j:.2f} A/mm^2", j_detail))
    if max_via_i > 0.0:
        card_items.append(("Peak Via Current", f"{max_via_i:.3f} A", "highest loaded via"))

    cards = _build_cards(card_items)

    net_rows = []
    for net in nets:
        source_current = net.get("source_current_a")
        sink_current = net.get("sink_current_a")
        try:
            src = float(source_current or 0.0)
            snk = float(sink_current or 0.0)
            path_current = min(src, snk) if src > 0.0 and snk > 0.0 else max(src, snk)
        except Exception:
            path_current = None
        net_p99_j = net.get("p99_current_density_a_mm2")
        net_peak_j = net.get("max_current_density_a_mm2")
        net_rows.append((
            net.get("net", net.get("net_name", "")),
            net.get("terminal_count", ""),
            _fmt_num(path_current, 4, " A"),
            f"{_fmt_num(source_current, 4, ' A')} / {_fmt_num(sink_current, 4, ' A')}",
            _fmt_compact(net.get("current_balance_a"), " A"),
            _fmt_compact(net.get("total_loss_w"), " W"),
            _fmt_compact(net.get("effective_resistance_ohm"), " ohm"),
            _fmt_compact(net.get("equivalent_voltage_drop_v"), " V"),
            _fmt_compact(net.get("pad_resistance_ohm"), " ohm"),
            f"{float(net_p99_j):.2f} A/mm²" if net_p99_j is not None else "n/a",
            f"{float(net_peak_j):.2f} A/mm²" if net_peak_j is not None else "n/a",
            net.get("copper_cell_count", ""),
            net.get("edge_count", ""),
            net.get("via_edge_count", ""),
            net.get("connected_component_count", ""),
        ))

    terminal_rows = []
    for net in nets:
        for term in net.get("terminal_diagnostics", []) or []:
            current_val = float(term.get("current_a", 0.0) or 0.0)
            bus_name = term.get("bus_name")
            if bus_name:
                role_label = str(bus_name)
            elif current_val > 0.0:
                role_label = "Source (Fixed)"
            elif current_val < 0.0:
                role_label = "Sink (Fixed)"
            else:
                role_label = "Terminal"
            share_pct = term.get("share_pct")
            share_label = f"{float(share_pct):.1f}%" if share_pct is not None else "n/a"
            mean_v = term.get("mean_potential_v")
            mv_label = f"{float(mean_v) * 1000.0:.3f} mV" if mean_v is not None else "n/a"
            comps = term.get("component_ids", [])
            terminal_rows.append((
                term.get("name", ""),
                net.get("net", net.get("net_name", "")),
                role_label,
                _fmt_num(term.get("current_a"), 4, " A"),
                share_label,
                mv_label,
                term.get("layer", ""),
                f"{_fmt_num(term.get('x_mm'), 3)}, {_fmt_num(term.get('y_mm'), 3)} mm",
                term.get("cell_count", ""),
                ", ".join(str(comp) for comp in comps) if comps else "n/a",
            ))

    top_via_rows = []
    all_vias = []
    for net in nets:
        net_label = net.get("net", net.get("net_name", ""))
        for via in net.get("top_vias", []) or []:
            all_vias.append((float(via.get("current_a", 0.0) or 0.0), net_label, via))
    all_vias.sort(key=lambda item: item[0], reverse=True)
    for _, net_label, via in all_vias[:15]:
        pwr_w = via.get("power_w")
        pwr_mw = f"{float(pwr_w) * 1000.0:.3f} mW" if pwr_w is not None else "n/a"
        barrel_j = via.get("current_density_a_mm2")
        if barrel_j is not None:
            barrel_j_val = float(barrel_j)
            barrel_j_label = f"{barrel_j_val:.2f} A/mm²"
            status_label = "High (>100 A/mm²)" if barrel_j_val > 100.0 else "OK"
        else:
            barrel_j_label = "n/a"
            status_label = "n/a"
        top_via_rows.append((
            via.get("net_name") or net_label,
            f"{_fmt_num(via.get('x_mm'), 3)}, {_fmt_num(via.get('y_mm'), 3)} mm",
            _fmt_num(via.get("drill_mm"), 3, " mm"),
            via.get("layers", ""),
            via.get("peak_gap") or "—",
            _fmt_num(via.get("current_a"), 4, " A"),
            barrel_j_label,
            pwr_mw,
            status_label,
        ))

    layer_diag_rows = []
    for net in nets:
        net_label = net.get("net", net.get("net_name", ""))
        for ld in net.get("layer_diagnostics", []) or []:
            loss_w = ld.get("loss_w")
            loss_mw_label = f"{float(loss_w) * 1000.0:.2f} mW" if loss_w is not None else "—"
            share_pct = ld.get("loss_share_pct")
            share_label = f"{float(share_pct):.1f}%" if share_pct is not None else "—"
            is_via_vertical = bool(ld.get("is_via_vertical", False))
            p99_val = ld.get("p99_current_density_a_mm2")
            p99_label = (
                "—"
                if is_via_vertical or p99_val is None
                else f"{float(p99_val):.2f} A/mm²"
            )
            max_j_val = ld.get("max_current_density_a_mm2")
            if is_via_vertical:
                peak_j_label = (
                    f"{float(max_j_val):.2f} A/mm² (barrel)"
                    if max_j_val is not None and float(max_j_val) > 0.0
                    else "—"
                )
            else:
                peak_j_label = (
                    f"{float(max_j_val):.2f} A/mm²" if max_j_val is not None else "—"
                )
            cell_count = ld.get("copper_cell_count")
            cells_label = int(cell_count) if cell_count is not None else "—"
            layer_diag_rows.append((
                net_label,
                str(ld.get("layer", "")),
                loss_mw_label,
                share_label,
                p99_label,
                peak_j_label,
                cells_label,
            ))

    primitive_rows = []
    for net in nets:
        for prim in net.get("primitive_diagnostics", []) or []:
            width_label = "n/a"
            if prim.get("track_width_avg_mm") is not None:
                width_label = (
                    f"{_fmt_num(prim.get('track_width_min_mm'), 3)} / "
                    f"{_fmt_num(prim.get('track_width_avg_mm'), 3)} / "
                    f"{_fmt_num(prim.get('track_width_max_mm'), 3)} mm"
                )
            primitive_rows.append((
                net.get("net", net.get("net_name", "")),
                prim.get("primitive_type", ""),
                prim.get("layer", ""),
                prim.get("count", ""),
                _fmt_num(prim.get("track_length_mm"), 3, " mm") if prim.get("track_length_mm") else "n/a",
                width_label,
                _fmt_num(prim.get("bbox_area_mm2"), 3, " mm^2"),
                prim.get("mapped_cell_count", ""),
            ))

    primitives_table = _table_html(
        ['Net', 'Type', 'Layer', 'Count', 'Track Length', 'Width min/avg/max', 'BBox Area', 'Mapped Cells'],
        primitive_rows,
        empty_text='No primitive diagnostics recorded.',
    )

    layer_diag_html = ""
    if layer_diag_rows:
        layer_diag_html = (
            "<div class='spacer-sm'></div><h3 class='section-title section-title--sub'>Current Path Loss &amp; Density by Copper Layer</h3>"
            f"{_table_html(['Net', 'Layer', 'Joule Loss', 'Loss Share', 'P99 J', 'Peak J', 'Cells'], layer_diag_rows)}"
        )

    return (
        f"{_build_warning_block(_current_path_warnings(electrical_summary, k_norm_info))}"
        f"{cards}<div class='spacer-sm'></div>"
        "<h3 class='section-title section-title--sub'>Net Path Metrics</h3>"
        f"{_table_html(['Net', 'Terminals', 'Path Current', 'Source/Sink', 'Balance', 'Loss', 'R_eff', 'V_eq', 'Pad R', 'P99 J', 'Peak J', 'Cells', 'Edges', 'Via Edges', 'Islands'], net_rows, empty_text='No net path metrics recorded.')}"
        f"{layer_diag_html}"
        "<div class='spacer-sm'></div><h3 class='section-title section-title--sub'>Terminal Current Sharing &amp; Voltage</h3>"
        f"{_table_html(['Pad', 'Net', 'Bus / Role', 'Solved Current', 'Share (%)', 'Potential', 'Layer', 'Position', 'Cells', 'Island'], terminal_rows, empty_text='No terminal diagnostics recorded.')}"
        "<div class='spacer-sm'></div><h3 class='section-title section-title--sub'>Top Vias by Current</h3>"
        f"{_table_html(['Net', 'Coordinates', 'Drill', 'Layers', 'Peak Gap', 'Current', 'Barrel J', 'Joule Power', 'Status'], top_via_rows, empty_text='No via current diagnostics recorded.')}"
        f"{_details_block(f'Mapped KiCad Primitives ({len(primitive_rows)})', primitives_table, open_by_default=False)}"
    )


def _build_stackup_diagram(layer_names, copper_thicknesses, gaps_used):
    """Render a proportional HTML/CSS stackup cross-section diagram."""
    if not copper_thicknesses and not gaps_used:
        return ""
    max_gap = max((float(g) for g in gaps_used if g is not None), default=1.0) or 1.0
    blocks = []
    for i, cu in enumerate(copper_thicknesses):
        lname = layer_names[i] if i < len(layer_names) else f"Layer {i}"
        try:
            cu_um = float(cu) * 1000.0
            cu_label = f"{cu_um:.0f} um ({float(cu):.3f} mm)"
        except Exception:
            cu_label = _fmt(cu, " mm")
        blocks.append(
            "<div class='stackup-layer stackup-layer--cu'>"
            f"<span>{_esc(lname)}</span><span>{_esc(cu_label)}</span>"
            "</div>"
        )
        if i < len(gaps_used):
            gap = gaps_used[i]
            try:
                g_f = float(gap)
                h_px = max(24, min(64, int(round(24 + (g_f / max_gap) * 34))))
                gap_label = f"{g_f:.3f} mm"
            except Exception:
                h_px = 28
                gap_label = _fmt(gap, " mm")
            blocks.append(
                f"<div class='stackup-layer stackup-layer--fr4' style='height:{h_px}px'>"
                f"<span>Dielectric Gap {i + 1}</span><span>{_esc(gap_label)}</span>"
                "</div>"
            )
    return (
        "<div class='stackup-diagram'>"
        "<div class='stackup-diagram__title'>Stackup Cross-Section</div>"
        + "".join(blocks)
        + "</div>"
    )


def _build_curated_setup_rows(settings, k_norm_info, interactive_heatmap):
    """Build a concise, human-readable simulation setup table."""
    settings = settings or {}
    k_norm_info = k_norm_info or {}
    actual_res, _res_detail, grid_label, limit_mode = _resolve_grid_summary(
        settings, interactive_heatmap, k_norm_info
    )
    requested_res = k_norm_info.get("grid_requested_res_mm", settings.get("res"))
    mode_str = "Steady-State" if settings.get("steady_state") and "peak_board_time_s" not in k_norm_info else (
        f"Transient ({_fmt_num(settings.get('time'), 2, ' s')})" if "time" in settings else "n/a"
    )
    uniform_nodes = k_norm_info.get("equivalent_uniform_nodes") or k_norm_info.get("N")
    rows = [
        ("Simulation Mode", mode_str),
        ("Ambient Temperature", _fmt_num(settings.get("amb"), 2, " C") if "amb" in settings else "n/a"),
        ("Requested Resolution", _fmt_num(requested_res, 3, " mm") if requested_res is not None else "n/a"),
        ("Actual Grid Resolution", _fmt_num(actual_res, 3, " mm") if actual_res is not None else "n/a"),
        ("Grid Dimensions", grid_label),
        ("Compute Budget / Limits", limit_mode),
        ("Mesh Nodes", f"{int(uniform_nodes):,} nodes" if uniform_nodes is not None else "n/a"),
        ("Solver Strategy", str(k_norm_info.get("strategy") or "n/a")),
        ("Solver Backend", str(k_norm_info.get("backend") or "n/a")),
        ("Snapshots", f"enabled (target {settings.get('snap_count', 0)})" if settings.get("snapshots") else "disabled"),
    ]
    for key, value in (settings.get("materials") or {}).items():
        units = {"k": "W/(m·K)", "rho": "kg/m³", "cp": "J/(kg·K)"}
        rows.append((key, f"{value} {units.get(key.split('_')[0], '')}"))
    return rows


def _load_sidecar_notes(out_dir):
    """Load optional report_notes.md from out_dir when available."""
    if not out_dir:
        return ""
    notes_file = os.path.join(out_dir, "report_notes.md")
    if not os.path.isfile(notes_file):
        return ""
    try:
        with open(notes_file, "r", encoding="utf-8") as fh:
            return fh.read()
    except Exception:
        return ""


def _atomic_write_text(path, content):
    """Write UTF-8 text atomically to path using a temp file and os.replace."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_report_", suffix=".html", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_path, abs_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except Exception:
            pass
        with open(abs_path, "w", encoding="utf-8") as fh:
            fh.write(content)


def _format_notes_meta_html(author, revision, saved_at):
    """Render inner HTML for #notes-meta-line."""
    parts = []
    if author:
        parts.append(f"<span><strong>Author:</strong> {_esc(author)}</span>")
    if revision:
        parts.append(f"<span><strong>Revision:</strong> {_esc(revision)}</span>")
    if saved_at:
        parts.append(f"<span><strong>Saved:</strong> {_esc(saved_at)}</span>")
    return "".join(parts)


def extract_report_notes(report_path):
    """Extract embedded #report-notes-data JSON from an existing HTML report."""
    default = {
        "title": "",
        "author": "",
        "revision": "",
        "main_notes": "",
        "section_notes": {},
        "rois": [],
        "saved_at": "",
    }
    if not report_path or not os.path.isfile(report_path):
        return default
    try:
        with open(report_path, "r", encoding="utf-8") as fh:
            content = fh.read()
    except Exception:
        return default
    match = re.search(
        r"<script\s+id=['\"]report-notes-data['\"]\s+type=['\"]application/json['\"]>(.*?)</script>",
        content,
        re.DOTALL,
    )
    if not match:
        return default
    try:
        parsed = json.loads(match.group(1))
    except Exception:
        return default
    if not isinstance(parsed, dict):
        return default
    out = dict(default)
    out.update({
        "title": str(parsed.get("title") or ""),
        "author": str(parsed.get("author") or ""),
        "revision": str(parsed.get("revision") or ""),
        "main_notes": str(parsed.get("main_notes") or ""),
        "section_notes": parsed.get("section_notes") if isinstance(parsed.get("section_notes"), dict) else {},
        "rois": parsed.get("rois") if isinstance(parsed.get("rois"), list) else [],
        "saved_at": str(parsed.get("saved_at") or ""),
    })
    return out


def patch_report_notes(
    report_path,
    *,
    title=None,
    author=None,
    revision=None,
    main_notes=None,
    section_notes=None,
    rois=None,
    write_sidecar_md=True,
):
    """Patch notes/metadata in-place inside an existing HTML report without re-simulating."""
    if not report_path or not os.path.isfile(report_path):
        raise FileNotFoundError(f"Report file not found: {report_path}")
    with open(report_path, "r", encoding="utf-8") as fh:
        content = fh.read()

    notes_data = extract_report_notes(report_path)
    if title is not None:
        notes_data["title"] = str(title).strip()
    if author is not None:
        notes_data["author"] = str(author).strip()
    if revision is not None:
        notes_data["revision"] = str(revision).strip()
    if main_notes is not None:
        notes_data["main_notes"] = str(main_notes)
    if section_notes is not None and isinstance(section_notes, dict):
        notes_data["section_notes"] = dict(section_notes)
    if rois is not None and isinstance(rois, list):
        notes_data["rois"] = list(rois)
    notes_data["saved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Update JSON payload
    json_tag = f"<script id='report-notes-data' type='application/json'>{_json_for_script(notes_data)}</script>"
    json_pattern = r"<script\s+id=['\"]report-notes-data['\"]\s+type=['\"]application/json['\"]>.*?</script>"
    if re.search(json_pattern, content, re.DOTALL):
        content = re.sub(json_pattern, lambda _m: json_tag, content, count=1, flags=re.DOTALL)

    # Update rendered notes view & empty state
    rendered_html = _render_markdown_safe(notes_data["main_notes"])
    rendered_tag = (
        f"<div id='notes-rendered-view' class='notes-rendered' "
        f"style='display:{'block' if rendered_html else 'none'}'>{rendered_html}</div>"
    )
    content = re.sub(
        r"<div\s+id=['\"]notes-rendered-view['\"][^>]*>.*?</div>",
        lambda _m: rendered_tag,
        content,
        count=1,
        flags=re.DOTALL,
    )
    empty_style = f"style='display:{'none' if rendered_html else 'flex'}'"
    content = re.sub(
        r"(<div\s+id=['\"]notes-empty-state['\"]\s+class=['\"]notes-empty['\"])\s+style=['\"][^'\"]*['\"]",
        lambda m: f"{m.group(1)} {empty_style}",
        content,
        count=1,
    )

    # Update meta line
    meta_inner = _format_notes_meta_html(
        notes_data["author"], notes_data["revision"], notes_data["saved_at"]
    )
    meta_tag = (
        f"<div id='notes-meta-line' class='notes-meta-line' "
        f"style='display:{'flex' if meta_inner else 'none'}'>{meta_inner}</div>"
    )
    content = re.sub(
        r"<div\s+id=['\"]notes-meta-line['\"][^>]*>.*?</div>",
        lambda _m: meta_tag,
        content,
        count=1,
        flags=re.DOTALL,
    )

    # Update title and heading if non-empty
    if notes_data["title"]:
        esc_title = _esc(notes_data["title"])
        content = re.sub(
            r"<title>.*?</title>",
            lambda _m: f"<title>{esc_title}</title>",
            content,
            count=1,
            flags=re.DOTALL,
        )
        content = re.sub(
            r"<h1\s+id=['\"]report-title-heading['\"][^>]*>.*?</h1>",
            lambda _m: f"<h1 id='report-title-heading' class='report-title'>{esc_title}</h1>",
            content,
            count=1,
            flags=re.DOTALL,
        )

    _atomic_write_text(report_path, content)

    if write_sidecar_md and notes_data["main_notes"].strip():
        try:
            sidecar_path = os.path.join(os.path.dirname(os.path.abspath(report_path)), "report_notes.md")
            with open(sidecar_path, "w", encoding="utf-8") as sfh:
                sfh.write(notes_data["main_notes"])
        except Exception:
            pass

    return notes_data


class ReportEditServer:
    """Lightweight localhost HTTP server enabling zero-dialog HTML report saving."""

    def __init__(self, on_saved=None):
        self.token = secrets.token_urlsafe(24)
        self.on_saved = on_saved
        self._lock = threading.Lock()
        self._reports = {}
        self._path_to_id = {}
        self._server = None
        self._thread = None
        self.port = None

    def start(self):
        """Start the daemon HTTP server on 127.0.0.1 with an ephemeral port."""
        with self._lock:
            if self._server is not None:
                return self.port
            owner = self

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def _send_json(self, code, payload):
                    data = json.dumps(payload).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def _resolve(self, req_path):
                    clean_path = req_path.split("?", 1)[0].split("#", 1)[0]
                    parts = [p for p in clean_path.split("/") if p]
                    if len(parts) < 3 or parts[0] != "r":
                        return None, None
                    rid = parts[1]
                    rel = "/".join(parts[2:])
                    with owner._lock:
                        report_path = owner._reports.get(rid)
                    if not report_path:
                        return None, None
                    return rid, (report_path, rel)

                def do_GET(self):
                    rid, resolved = self._resolve(self.path)
                    if not resolved:
                        self.send_error(404)
                        return
                    report_path, rel = resolved
                    base_dir = os.path.dirname(os.path.abspath(report_path))
                    target = os.path.abspath(os.path.join(base_dir, rel))
                    try:
                        if os.path.commonpath([base_dir, target]) != base_dir:
                            self.send_error(403)
                            return
                    except ValueError:
                        self.send_error(403)
                        return
                    if not os.path.isfile(target):
                        self.send_error(404)
                        return

                    if target == os.path.abspath(report_path):
                        try:
                            with open(target, "r", encoding="utf-8") as fh:
                                text = fh.read()
                        except Exception:
                            self.send_error(500)
                            return
                        text = re.sub(
                            r"<meta\s+name=['\"]thermalsim-live-save['\"][^>]*>\s*",
                            "",
                            text,
                            flags=re.IGNORECASE,
                        )
                        meta_tag = (
                            f"<meta name='thermalsim-live-save' "
                            f"content='/r/{_esc(rid)}/save' "
                            f"data-token='{_esc(owner.token)}'>"
                        )
                        if "</head>" in text:
                            text = text.replace("</head>", f"{meta_tag}</head>", 1)
                        else:
                            text = meta_tag + text
                        data = text.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return

                    ctype, _ = mimetypes.guess_type(target)
                    ctype = ctype or "application/octet-stream"
                    try:
                        with open(target, "rb") as fh:
                            data = fh.read()
                    except Exception:
                        self.send_error(500)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def do_POST(self):
                    rid, resolved = self._resolve(self.path)
                    if not resolved:
                        self._send_json(404, {"ok": False, "error": "Unknown report"})
                        return
                    report_path, rel = resolved
                    if rel != "save":
                        self._send_json(404, {"ok": False, "error": "Invalid endpoint"})
                        return
                    req_token = self.headers.get("X-ThermalSim-Token", "")
                    if not secrets.compare_digest(req_token, owner.token):
                        self._send_json(403, {"ok": False, "error": "Invalid token"})
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                        return
                    if length <= 0 or length > 64 * 1024 * 1024:
                        self._send_json(400, {"ok": False, "error": "Invalid payload size"})
                        return
                    try:
                        body = json.loads(self.rfile.read(length).decode("utf-8"))
                    except Exception:
                        self._send_json(400, {"ok": False, "error": "Malformed JSON"})
                        return
                    out_html = body.get("html")
                    notes = body.get("notes") if isinstance(body.get("notes"), dict) else {}
                    if not isinstance(out_html, str) or not out_html.lstrip().startswith("<!DOCTYPE html>"):
                        self._send_json(400, {"ok": False, "error": "Invalid HTML payload"})
                        return

                    out_html = re.sub(
                        r"<meta\s+name=['\"]thermalsim-live-save['\"][^>]*>\s*",
                        "",
                        out_html,
                        flags=re.IGNORECASE,
                    )
                    try:
                        _atomic_write_text(report_path, out_html)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                        return

                    main_notes = str(notes.get("main_notes") or "")
                    if main_notes.strip():
                        try:
                            sidecar = os.path.join(
                                os.path.dirname(os.path.abspath(report_path)),
                                "report_notes.md",
                            )
                            with open(sidecar, "w", encoding="utf-8") as sfh:
                                sfh.write(main_notes)
                        except Exception:
                            pass

                    if callable(owner.on_saved):
                        try:
                            owner.on_saved(report_path, notes)
                        except Exception:
                            pass

                    self._send_json(200, {
                        "ok": True,
                        "saved_at": str(notes.get("saved_at") or ""),
                        "path": report_path,
                    })

            self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            self._server.daemon_threads = True
            self.port = self._server.server_address[1]
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="ThermalSimReportEditServer",
                daemon=True,
            )
            self._thread.start()
            return self.port

    def register_report(self, report_path):
        """Register an HTML report and return its localhost edit URL."""
        abs_path = os.path.abspath(report_path)
        if self._server is None:
            self.start()
        with self._lock:
            rid = self._path_to_id.get(abs_path)
            if not rid:
                rid = secrets.token_urlsafe(8)
                self._path_to_id[abs_path] = rid
                self._reports[rid] = abs_path
        return f"http://127.0.0.1:{self.port}/r/{rid}/{os.path.basename(abs_path)}"

    def stop(self):
        """Stop the localhost server cleanly."""
        with self._lock:
            srv = self._server
            self._server = None
            self._thread = None
            self.port = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass


def write_html_report(
    settings,
    stack_info,
    stackup_derived,
    pad_power,
    layer_names,
    preview_path,
    heatmap_path,
    k_norm_info=None,
    out_dir=None,
    snapshot_debug=None,
    snapshot_files=None,
    interactive_heatmap=None,
    electrical_summary=None,
    joule_map_path=None,
    current_density_path=None,
    pad_rth_metrics=None,
    report_title=None,
    report_notes=None,
    board_name=None,
    software_version=None,
    report_author=None,
    report_revision=None,
    pad_transient_history=None,
):
    """Generate an HTML report for the thermal simulation."""
    out_dir = out_dir or os.path.dirname(__file__)
    report_path = os.path.join(out_dir, "thermal_report.html")
    settings = settings or {}
    stack_info = stack_info or {}
    stackup_derived = stackup_derived or {}
    k_norm_info = k_norm_info or {}
    snapshot_debug = snapshot_debug or {}
    interactive_heatmap = interactive_heatmap or {}
    electrical_summary = electrical_summary or {}

    title_text = str(report_title).strip() if report_title else "KiCad Thermal Sim Report"
    initial_notes = _load_sidecar_notes(out_dir) if report_notes is None else str(report_notes)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    total_thick_mm = stackup_derived.get("total_thick_mm_used")
    board_thick_mm = stackup_derived.get("stack_board_thick_mm")
    copper_thicknesses = stackup_derived.get("copper_thickness_mm_used", [])
    gaps_used = stackup_derived.get("gap_mm_used", [])
    gap_fallback_used = stackup_derived.get("gap_fallback_used", False)
    snapshot_items = _build_snapshot_items(out_dir, snapshot_files)
    preview_rel = os.path.basename(preview_path) if preview_path else ""
    heatmap_rel = os.path.basename(heatmap_path) if heatmap_path else ""

    copper_rows = [
        (layer_names[i] if i < len(layer_names) else f"Layer {i}", _fmt(thickness, " mm"))
        for i, thickness in enumerate(copper_thicknesses)
    ]
    gap_rows = [
        (
            f"{layer_names[i] if i < len(layer_names) else f'Layer {i}'} -> "
            f"{layer_names[i + 1] if (i + 1) < len(layer_names) else f'Layer {i + 1}'}",
            _fmt(gap, " mm"),
        )
        for i, gap in enumerate(gaps_used)
    ]
    fr4_eff_rows = [
        (layer_names[i] if i < len(layer_names) else f"Layer {i}", _fmt(value, " mm"))
        for i, value in enumerate(k_norm_info.get("t_fr4_eff_per_plane_mm") or [])
    ]

    settings_rows = [(str(key), str(value)) for key, value in settings.items()]
    thickness_summary_rows = [
        ("Board thickness (stackup)", _fmt(board_thick_mm, " mm")),
        ("Total thickness used", _fmt(total_thick_mm, " mm")),
        ("Custom stackup override", "Yes" if stackup_derived.get("custom_stackup_used") else "No"),
        ("Uniform gap fallback used", str(bool(gap_fallback_used))),
        ("Layer names", ", ".join(layer_names) if layer_names else "n/a"),
    ]

    physics_rows = _build_solver_physics_rows(settings, k_norm_info)
    solver_summary = {
        "strategy": k_norm_info.get("strategy"),
        "backend": k_norm_info.get("backend"),
        "multi_phase": k_norm_info.get("multi_phase"),
        "N": k_norm_info.get("N"),
        "nnz_K": k_norm_info.get("nnz_K"),
        "steps_total": k_norm_info.get("steps_total"),
        "factorizations": k_norm_info.get("factorizations"),
        "avg_solve_s": k_norm_info.get("avg_solve_s"),
        "pin_w": k_norm_info.get("pin_w"),
        "pout_final_w": k_norm_info.get("pout_final_w"),
        "steady_rel_diff": k_norm_info.get("steady_rel_diff"),
    }
    for label, val in physics_rows:
        solver_summary[label] = val
    env_mode_rep = str(
        k_norm_info.get("environment_mode")
        or settings.get("environment_mode")
        or "open_air"
    ).strip().lower()
    is_closed_enc_rep = env_mode_rep == "closed_enclosure"
    if k_norm_info.get("heatsink_enabled"):
        solver_summary.update({
            "Heatsink Temp": _fmt_num(k_norm_info.get("heatsink_temp_c"), 2, " C"),
            "Heatsink Power": _fmt_num(k_norm_info.get("heatsink_power_w"), 4, " W"),
            "Pad-to-Heatsink Flux": _fmt_num(k_norm_info.get("heatsink_pad_flux_w"), 4, " W"),
            "PCB Convection Power": _fmt_num(k_norm_info.get("pcb_convection_power_w"), 4, " W"),
            "Heatsink Time Constant (tau)": _fmt_num(k_norm_info.get("heatsink_tau_s"), 2, " s"),
        })
        if is_closed_enc_rep:
            solver_summary.update({
                "Internal Top -> Enclosure": _fmt_num(k_norm_info.get("enclosure_convection_top_w"), 4, " W"),
                "Internal Bottom -> Enclosure": _fmt_num(k_norm_info.get("enclosure_convection_bottom_w"), 4, " W"),
                "Total PCB -> Enclosure Flux": _fmt_num(k_norm_info.get("heatsink_total_flux_w"), 4, " W"),
            })
    if k_norm_info.get("heatsink_inactive_reason"):
        solver_summary["Heatsink Status"] = k_norm_info.get("heatsink_inactive_reason")
    solver_summary = {key: value for key, value in solver_summary.items() if value is not None}

    has_electrical = bool(electrical_summary.get("nets") or electrical_summary.get("warnings"))

    # Header eyebrow pills
    ver_label = f"ThermalSim v{software_version}" if software_version else "ThermalSim"
    mode_pill = (
        "Steady-State"
        if settings.get("steady_state")
        else (f"Transient · {float(settings.get('time', 0.0)):.2f} s" if "time" in settings else "Thermal Run")
    )
    eyebrow_pills = [
        f"<span class='pill pill--accent'>{_esc(ver_label)}</span>",
        f"<span class='pill pill--thermal'>{_esc(mode_pill)}</span>",
    ]
    if has_electrical:
        eyebrow_pills.append("<span class='pill pill--accent'>Electro-Thermal</span>")
    if is_closed_enc_rep:
        eyebrow_pills.append("<span class='pill pill--accent'>Closed Enclosure</span>")
    if k_norm_info.get("heatsink_enabled"):
        eyebrow_pills.append("<span class='pill pill--ok'>Dynamic Heatsink</span>")
    elif settings.get("use_heatsink"):
        eyebrow_pills.append("<span class='pill'>Fixed Thermal Pad</span>")
    if stackup_derived.get("custom_stackup_used"):
        eyebrow_pills.append("<span class='pill pill--warn'>Custom Stackup</span>")

    subtitle_text = (
        f"Board: {board_name} — Electro-thermal & multilayer PCB simulation deliverables."
        if board_name
        else "Compact executive summary, print-ready layout, interactive heatmap viewer, and editable documentation."
    )

    meta_lines = []
    if board_name:
        meta_lines.append(f"<div><strong>Board:</strong> {_esc(board_name)}</div>")
    meta_lines.append(f"<div><strong>Layers:</strong> {_esc(', '.join(layer_names) if layer_names else 'n/a')}</div>")
    meta_lines.append(f"<div><strong>Generated:</strong> {_esc(generated_at)}</div>")
    meta_lines.append(f"<div><strong>File:</strong> {_esc(os.path.basename(report_path))}</div>")

    header_html = (
        "<header class='report-header'>"
        "<div class='header-main'>"
        f"<div class='eyebrow-row'>{''.join(eyebrow_pills)}</div>"
        f"<h1 id='report-title-heading' class='report-title'>{_esc(title_text)}</h1>"
        f"<p class='report-subtitle'>{_esc(subtitle_text)}</p>"
        "</div>"
        "<div class='header-side'>"
        f"<div class='report-meta'>{''.join(meta_lines)}</div>"
        "<div class='report-actions'>"
        "<button id='toggle-notes-edit' type='button' class='btn'>Edit Notes</button>"
        "<button id='save-report-html' type='button' class='btn btn--primary' title='Save report HTML (Ctrl+S; Shift+Click for Save As)'>Save HTML "
        "<span id='notes-dirty-badge' class='dirty-badge'>Unsaved</span></button>"
        "<button id='export-notes-md' type='button' class='btn'>Export Notes (.md)</button>"
        "<button id='print-report-btn' type='button' class='btn'>Print / PDF</button>"
        "</div></div></header>"
    )

    nav_links = [
        ("<a href='#sec-summary'>Summary</a>"),
        ("<a href='#sec-notes'>Notes</a>"),
        ("<a href='#sec-visuals'>Visuals</a>"),
        ("<a href='#sec-interactive'>Interactive</a>"),
        ("<a href='#sec-thermal'>Thermal</a>"),
    ]
    if has_electrical:
        nav_links.append("<a href='#sec-electrical'>Electrical</a>")
    nav_links.extend([
        "<a href='#sec-setup'>Stackup &amp; Setup</a>",
        "<a href='#sec-diagnostics'>Diagnostics</a>",
    ])
    nav_html = (
        "<nav class='report-nav' aria-label='Report sections'>"
        + "".join(nav_links)
        + "<span id='notes-draft-status' class='nav-status'></span>"
        + "</nav>"
        + """<script>
        document.addEventListener('DOMContentLoaded', () => {
          const links = Array.from(document.querySelectorAll('.report-nav a'));
          function highlight() {
            const active = links.filter(a => document.querySelector(a.hash)?.getBoundingClientRect().top <= 100).pop() || links[0];
            links.forEach(a => {
              if (a === active) a.setAttribute('aria-current','location');
              else a.removeAttribute('aria-current');
            });
          }
          window.addEventListener('scroll', highlight, {passive:true});
          highlight();
        });
        </script>"""
    )

    # Section 1: Summary
    summary_html = (
        "<section id='sec-summary' class='section-card'>"
        + _section_header("Summary", accent_thermal=True)
        + _build_summary_metrics(
            settings,
            interactive_heatmap,
            k_norm_info,
            snapshot_debug,
            electrical_summary=electrical_summary,
            pad_rth_metrics=pad_rth_metrics,
        )
        + "</section>"
    )

    # Section 2: Engineering Notes
    author_text = str(report_author or "").strip()
    revision_text = str(report_revision or "").strip()
    rendered_notes_html = _render_markdown_safe(initial_notes)
    meta_line_html = _format_notes_meta_html(author_text, revision_text, "")
    notes_payload = {
        "title": title_text,
        "author": author_text,
        "revision": revision_text,
        "main_notes": initial_notes,
        "section_notes": {},
        "rois": [],
        "saved_at": "",
    }
    notes_section_html = (
        "<section id='sec-notes' class='section-card'>"
        + _section_header("Engineering Notes & Documentation")
        + f"<div id='notes-meta-line' class='notes-meta-line' style='display:{'flex' if meta_line_html else 'none'}'>{meta_line_html}</div>"
        + f"<div id='notes-rendered-view' class='notes-rendered' style='display:{'block' if rendered_notes_html else 'none'}'>{rendered_notes_html}</div>"
        + f"<div id='notes-empty-state' class='notes-empty' style='display:{'none' if rendered_notes_html else 'flex'}'>"
        "<span>No engineering notes recorded yet. Add design rationale, measurement comparisons, or sign-off notes directly here.</span>"
        "<button id='notes-add-btn' type='button' class='btn btn--sm'>Add Notes</button>"
        "</div>"
        "<div class='notes-editor'>"
        "<div class='notes-fields-row'>"
        "<div class='field-group'><label for='notes-title-input'>Report Title</label><input id='notes-title-input' type='text'></div>"
        "<div class='field-group'><label for='notes-author-input'>Author</label><input id='notes-author-input' type='text' placeholder='e.g. A. Engineer'></div>"
        "<div class='field-group'><label for='notes-rev-input'>Revision</label><input id='notes-rev-input' type='text' placeholder='e.g. Rev B'></div>"
        "</div>"
        "<div class='md-toolbar'>"
        "<button type='button' class='btn btn--sm md-btn' data-prefix='## ' data-suffix=''>H2</button>"
        "<button type='button' class='btn btn--sm md-btn' data-prefix='### ' data-suffix=''>H3</button>"
        "<button type='button' class='btn btn--sm md-btn' data-prefix='**' data-suffix='**'>Bold</button>"
        "<button type='button' class='btn btn--sm md-btn' data-prefix='*' data-suffix='*'>Italic</button>"
        "<button type='button' class='btn btn--sm md-btn' data-prefix='- ' data-suffix=''>List</button>"
        "<button type='button' class='btn btn--sm md-btn' data-prefix='- [ ] ' data-suffix=''>Checklist</button>"
        "<button type='button' class='btn btn--sm md-btn' data-prefix='`' data-suffix='`'>Code</button>"
        "</div>"
        "<div class='notes-split'>"
        "<textarea id='notes-main-input' class='notes-textarea' placeholder='Write Markdown documentation here...'></textarea>"
        "<div id='notes-live-preview' class='notes-preview-box notes-rendered'></div>"
        "</div>"
        "<div class='notes-editor-footer'>"
        "<span class='small'>Edits autosave in browser storage. Press Ctrl+S or click Save HTML once to link the file for dialog-free auto-save (Shift+Click / Ctrl+Shift+S for Save As).</span>"
        "<div style='display:flex;gap:8px'>"
        "<button id='notes-discard-btn' type='button' class='btn btn--sm'>Discard Draft</button>"
        "<button id='notes-editor-save-btn' type='button' class='btn btn--sm'>Save</button>"
        "<button id='notes-done-btn' type='button' class='btn btn--sm btn--primary'>Done Editing</button>"
        "</div></div></div>"
        f"<script id='report-notes-data' type='application/json'>{_json_for_script(notes_payload)}</script>"
        "</section>"
    )

    # Section 3: Results Overview (Visuals)
    image_cards = [
        _build_image_card("Geometry Preview", preview_rel, "Preview image not available."),
        _build_image_card("Final Heatmap", heatmap_rel, "Heatmap image not available."),
    ]
    if current_density_path:
        image_cards.append(
            _build_image_card("Current Density Map", os.path.basename(current_density_path), "Current density map not available.", badge_text="Electrical")
        )
    if joule_map_path:
        image_cards.append(
            _build_image_card("Joule Loss Map", os.path.basename(joule_map_path), "Joule loss map not available.", badge_text="Electrical")
        )
    results_overview_html = (
        "<section id='sec-visuals' class='section-card'>"
        + _section_header("Results Overview", section_key="visuals")
        + "<p class='section-note'>Static deliverables are embedded here and stay sharp in browser and PDF exports. Click any image to zoom or open full-size.</p>"
        + f"<div class='image-grid'>{''.join(image_cards)}</div>"
        + _section_note_box("visuals")
        + "</section>"
    )

    # Section 4: Interactive Analysis
    interactive_results_html = (
        "<section id='sec-interactive' class='section-card interactive-report'>"
        + _section_header("Interactive Analysis", section_key="interactive")
        + "<p class='section-note'>Use the browser view for layer-by-layer inspection and ROI measurements. Active ROIs are captured into PDF exports.</p>"
        + f"{_build_interactive_viewer(interactive_heatmap)}"
        + _section_note_box("interactive")
        + "</section>"
    )

    # Section 5: Thermal Analysis (Full Width)
    pad_transient_html = _build_pad_transient_chart(pad_transient_history)
    transient_chart_html = _build_transient_chart_svg(snapshot_debug)
    snapshot_stats_html = _build_snapshot_stats_table(snapshot_debug)
    thermal_html = (
        "<section id='sec-thermal' class='section-card'>"
        + _section_header("Thermal Analysis", section_key="thermal", accent_thermal=True)
        + _build_pad_rth_section(pad_power, pad_rth_metrics=pad_rth_metrics)
        + _build_thermal_pad_section(settings, k_norm_info)
        + (f"<div class='spacer-sm'></div>{pad_transient_html}" if pad_transient_html else "")
        + (f"<div class='spacer-sm'></div>{transient_chart_html}" if transient_chart_html else "")
        + snapshot_stats_html
        + _details_block("Snapshots", _build_snapshot_gallery(snapshot_items), open_by_default=False)
        + _section_note_box("thermal")
        + "</section>"
    )

    # Section 6: Electrical & Current Path Diagnostics (Full Width, conditional)
    electrical_html = ""
    if has_electrical:
        electrical_html = (
            "<section id='sec-electrical' class='section-card'>"
            + _section_header("Current Path Diagnostics", section_key="electrical")
            + _build_current_path_diagnostics(electrical_summary, k_norm_info)
            + _section_note_box("electrical")
            + "</section>"
        )

    # Section 7: Board Stackup & Simulation Setup (Balanced 2-Column)
    stackup_diagram_html = _build_stackup_diagram(layer_names, copper_thicknesses, gaps_used)
    curated_setup_rows = _build_curated_setup_rows(settings, k_norm_info, interactive_heatmap)
    setup_html = (
        "<section id='sec-setup' class='section-card'>"
        + _section_header("Board Stackup & Simulation Setup", section_key="setup")
        + "<div class='details-grid'>"
        "<div>"
        "<h3 class='section-title section-title--sub'>Stackup</h3>"
        f"{stackup_diagram_html}"
        f"{_table_html(['Metric', 'Value'], thickness_summary_rows)}<div class='spacer-sm'></div>"
        f"{_table_html(['Layer', 'Thickness'], copper_rows)}<div class='spacer-sm'></div>"
        f"{_table_html(['Interface', 'Gap'], gap_rows)}<div class='spacer-sm'></div>"
        "<h3 class='section-title section-title--sub'>Effective Dielectric Thickness</h3>"
        f"{_table_html(['Plane', 't_fr4_eff'], fr4_eff_rows)}"
        "</div>"
        "<div>"
        "<h3 class='section-title section-title--sub'>Simulation Setup</h3>"
        f"{_table_html(['Parameter', 'Value'], curated_setup_rows)}<div class='spacer-sm'></div>"
        "<h3 class='section-title section-title--sub'>Boundary &amp; Via Model</h3>"
        f"{_table_html(['Parameter', 'Value'], physics_rows)}"
        "</div>"
        "</div>"
        + _section_note_box("setup")
        + "</section>"
    )

    # Section 8: Diagnostics (Collapsed, print-hidden)
    diagnostics_html = (
        "<section id='sec-diagnostics' class='section-card compact diagnostics-section'>"
        + _section_header("Diagnostics")
        + "<p class='section-note'>Debug data and raw simulation settings are kept for troubleshooting, collapsed by default.</p>"
        + _details_block("Simulation Inputs (Raw Settings)", _table_html(["Setting", "Value"], settings_rows, empty_text="No settings recorded."), open_by_default=False)
        + _details_block("Solver Summary", _mapping_table_html(solver_summary), open_by_default=False)
        + _details_block("Solver Normalization and Debug", _mapping_table_html(k_norm_info), open_by_default=False)
        + _details_block("Snapshot Debug", _mapping_table_html(snapshot_debug), open_by_default=False)
        + _details_block("Raw Electrical JSON", "<pre>" + _esc(json.dumps(electrical_summary, indent=2, sort_keys=True)) + "</pre>", open_by_default=False)
        + _details_block("Raw Solver JSON", "<pre>" + _esc(json.dumps(k_norm_info, indent=2, sort_keys=True)) + "</pre>", open_by_default=False)
        + _details_block("Raw Snapshot JSON", "<pre>" + _esc(json.dumps(snapshot_debug, indent=2, sort_keys=True)) + "</pre>", open_by_default=False)
        + "</section>"
    )

    lightbox_html = (
        "<div id='image-lightbox' class='lightbox-backdrop' role='dialog' aria-modal='true'>"
        "<div class='lightbox-dialog'>"
        "<div class='lightbox-head'><strong id='lightbox-caption'>Image Preview</strong>"
        "<button id='lightbox-close' type='button' class='btn btn--sm'>Close</button></div>"
        "<img id='lightbox-img' src='' alt='Zoomed preview'>"
        "</div></div>"
    )

    toast_html = "<div id='report-toast' class='report-toast' role='status' aria-live='polite'></div>"

    html_body = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_esc(title_text)}</title>"
        f"{REPORT_STYLE}</head><body><div class='report-shell'>"
        f"{header_html}{nav_html}{summary_html}{notes_section_html}"
        f"{results_overview_html}{interactive_results_html}{thermal_html}"
        f"{electrical_html}{setup_html}{diagnostics_html}"
        f"</div>{lightbox_html}{toast_html}{REPORT_SCRIPT}</body></html>"
    )

    try:
        with open(report_path, "w", encoding="utf-8") as file_obj:
            file_obj.write(html_body)
    except Exception:
        return None
    return report_path
