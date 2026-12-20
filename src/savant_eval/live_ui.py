"""Live local web monitor for watching savant-eval runs and streaming logs in real time.

Designed to work cleanly both in full browser windows and narrow side panels.
Zero extra dependencies: uses Python's ThreadingHTTPServer + Server-Sent Events (SSE)
to tail `run.log` and `results.jsonl` from the latest (or specified) run directory.
"""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from savant_eval.grading.scorecard import compute_scorecard
from savant_eval.runner import load_results_jsonl

_LIVE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<meta name="color-scheme" content="dark"/>
<title>Savant-Eval — Live Runner &amp; Logs</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --scrollbar-thumb: #475569;
    --scrollbar-track: #0f172a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap { max-inline-size: 1320px; margin-inline: auto; padding: 14px 14px 36px; }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding-block-end: 12px;
    border-block-end: 1px solid var(--border);
    margin-block-end: 14px;
  }
  h1 { margin: 0; font-size: 18px; letter-spacing: -0.01em; }
  .sub { font-size: 12px; color: var(--muted); }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: var(--surface-2); border: 1px solid var(--border);
  }
  .dot { inline-size: 8px; block-size: 8px; border-radius: 50%; background: var(--muted); }
  .pill.running .dot { background: var(--ok); box-shadow: 0 0 8px var(--ok); animation: pulse 1.2s infinite; }
  .pill.done .dot { background: var(--accent); }
  .pill.error .dot { background: var(--err); }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }

  .progress-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    margin-block-end: 12px;
  }
  .progress-top { display: flex; justify-content: space-between; font-size: 12px; margin-block-end: 6px; }
  .bar-bg { block-size: 8px; background: var(--surface-2); border-radius: 999px; overflow: hidden; }
  .bar-fill { block-size: 100%; background: linear-gradient(90deg, #0284c7, #38bdf8, #22c55e); inline-size: 0%; transition: inline-size 0.3s ease; }

  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 8px;
    margin-block-end: 14px;
  }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .kpi .lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .kpi .val { font-size: 18px; font-weight: 700; color: var(--accent); margin-block-start: 2px; }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    margin-block-end: 14px;
  }
  .card-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-block-end: 8px;
  }
  .card h2 { margin: 0; font-size: 14px; }
  .controls { display: flex; gap: 8px; align-items: center; font-size: 12px; color: var(--muted); }
  .controls label { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }
  button.btn {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 9px; font-size: 11px; cursor: pointer;
  }
  button.btn:hover { border-color: var(--accent); }

  .scroller {
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
    scrollbar-width: thin;
  }
  @supports not (scrollbar-color: auto) {
    .scroller { scrollbar-width: auto; }
    .scroller::-webkit-scrollbar { width: 8px; height: 8px; }
    .scroller::-webkit-scrollbar-thumb { background: var(--scrollbar-thumb); border-radius: 4px; }
    .scroller::-webkit-scrollbar-track { background: var(--scrollbar-track); }
  }

  #log-box {
    background: #060a14;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    block-size: min(360px, 44vh);
    overflow: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11.5px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .log-line { margin: 0; }
  .log-pass { color: #4ade80; }
  .log-fail { color: #f87171; }
  .log-warn { color: #fbbf24; }
  .log-info { color: #7dd3fc; }
  .log-dim  { color: #94a3b8; }

  .table-wrapper {
    overflow: auto;
    max-inline-size: 100%;
    max-block-size: min(420px, 50vh);
    container-type: inline-size;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 12px; }
  caption { position: absolute; inline-size: 1px; block-size: 1px; overflow: hidden; clip-path: inset(50%); }
  thead { position: sticky; inset-block-start: 0; z-index: 2; background: var(--surface-2); }
  th, td { text-align: left; padding: 8px 10px; border-block-end: 1px solid var(--border); white-space: nowrap; }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
  tbody th { position: sticky; inset-inline-start: 0; background: var(--surface); z-index: 1; font-family: ui-monospace, monospace; font-size: 11.5px; color: var(--text); text-transform: none; }
  td.notes { white-space: normal; max-inline-size: 280px; color: var(--muted); }
  .badge { padding: 2px 7px; border-radius: 999px; font-weight: 700; font-size: 10.5px; }
  .badge.pass { background: rgba(34,197,94,0.18); color: var(--ok); }
  .badge.fail { background: rgba(239,68,68,0.18); color: var(--err); }

  @container (width < 560px) {
    table, thead, tbody, tr, th, td { display: block; }
    thead { display: none; }
    tr { margin-block-end: 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); padding-block-end: 4px; }
    tbody th { position: sticky; inset-block-start: 0; z-index: 2; background: var(--surface-2); border-radius: 7px 7px 0 0; }
    td { white-space: normal; padding: 4px 10px; border: none; display: flex; justify-content: space-between; gap: 10px; }
    td::before { color: var(--muted); font-weight: 600; font-size: 11px; }
    td:nth-child(2)::before { content: "Context: "; }
    td:nth-child(3)::before { content: "Status: "; }
    td:nth-child(4)::before { content: "Score: "; }
    td:nth-child(5)::before { content: "TTFT: "; }
    td:nth-child(6)::before { content: "Cached: "; }
    td:nth-child(7)::before { content: "Reason Tok: "; }
    td:nth-child(8)::before { content: "Cost: "; }
    td:nth-child(9)::before { content: "Notes: "; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Savant-Eval Live Runner</h1>
      <div class="sub" id="run-meta">Waiting for evaluation run...</div>
    </div>
    <div class="pill" id="status-pill"><span class="dot"></span><span id="status-text">IDLE</span></div>
  </header>

  <section class="progress-wrap" aria-label="Run progress">
    <div class="progress-top">
      <span id="current-case">No active case</span>
      <span id="progress-frac">0 / 0</span>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="bar-fill"></div></div>
  </section>

  <section class="kpis" aria-label="Live telemetry summary">
    <div class="kpi"><div class="lbl">Scorecard</div><div class="val" id="kpi-score">--</div></div>
    <div class="kpi"><div class="lbl">Pass Rate</div><div class="val" id="kpi-pass">--</div></div>
    <div class="kpi"><div class="lbl">Prompt Tokens</div><div class="val" id="kpi-in">0</div></div>
    <div class="kpi"><div class="lbl">Cached Tokens</div><div class="val" id="kpi-cached">0</div></div>
    <div class="kpi"><div class="lbl">Reasoning Tok</div><div class="val" id="kpi-reason">0</div></div>
    <div class="kpi"><div class="lbl">Total Spend</div><div class="val" id="kpi-cost">$0.0000</div></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Live Runner Logs</h2>
      <div class="controls">
        <label><input type="checkbox" id="autoscroll" checked/> Auto-scroll</label>
        <button class="btn" type="button" onclick="refreshState()">Refresh</button>
      </div>
    </div>
    <div id="log-box" class="scroller" role="log" aria-live="polite"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Completed Cases Ledger</h2>
      <div class="controls" id="ledger-count">0 cases</div>
    </div>
    <div tabindex="0" role="region" aria-labelledby="cases-caption" class="table-wrapper scroller">
      <table>
        <caption id="cases-caption">Live Savant 1.4 completed evaluation cases</caption>
        <thead>
          <tr>
            <th>Case ID</th>
            <th>Context</th>
            <th>Status</th>
            <th>Score</th>
            <th>TTFT</th>
            <th>Cached</th>
            <th>Reason Tok</th>
            <th>Cost</th>
            <th>Notes</th>
          </tr>
        </thead>
        <tbody id="cases-body"></tbody>
      </table>
    </div>
  </section>
</div>

<script>
const logBox = document.getElementById('log-box');
const casesBody = document.getElementById('cases-body');
const autoScrollEl = document.getElementById('autoscroll');
let renderedLogCount = 0;

function fmtTok(n) {
  if (!n) return '0';
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  return String(n);
}

function classifyLog(line) {
  if (line.includes('PASS')) return 'log-pass';
  if (line.includes('FAIL') || line.includes('ERROR') || line.includes('Budget cap')) return 'log-fail';
  if (line.includes('SKIP')) return 'log-dim';
  if (line.includes('Running ') || line.includes('Starting ') || line.includes('FINISHED')) return 'log-info';
  if (line.includes('WARN') || line.includes('Resuming')) return 'log-warn';
  return '';
}

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function renderState(data) {
  const meta = data.meta || {};
  const runId = meta.run_id || 'waiting';
  const model = meta.model || 'subq-savant-1.4';
  const provider = meta.provider || 'subq';
  document.getElementById('run-meta').textContent = `${runId} • ${provider} (${model})`;

  const status = meta.status || 'idle';
  const pill = document.getElementById('status-pill');
  pill.className = 'pill ' + (status === 'running' ? 'running' : (status === 'error' ? 'error' : (status === 'done' ? 'done' : '')));
  document.getElementById('status-text').textContent = status.toUpperCase();

  const totalPlanned = meta.planned_cases || data.results.length || 0;
  const done = data.results.length;
  const pct = totalPlanned > 0 ? Math.min(100, Math.round((done / totalPlanned) * 100)) : 0;
  document.getElementById('progress-frac').textContent = `${done} / ${totalPlanned} (${pct}%)`;
  document.getElementById('bar-fill').style.inlineSize = pct + '%';
  document.getElementById('current-case').textContent = meta.current_case
    ? `Active: ${meta.current_case}`
    : (status === 'done' ? 'All cases finished' : 'Idle / waiting for runner');

  const sc = data.scorecard || {};
  const ops = sc.operational || {};
  document.getElementById('kpi-score').textContent = sc.max_evaluated_points
    ? `${sc.total_points.toFixed(1)}/${sc.max_evaluated_points.toFixed(0)}`
    : '--';
  document.getElementById('kpi-pass').textContent = done > 0
    ? `${((ops.overall_pass_rate || 0) * 100).toFixed(0)}%`
    : '--';
  document.getElementById('kpi-in').textContent = fmtTok(ops.total_prompt_tokens || 0);
  document.getElementById('kpi-cached').textContent = fmtTok(ops.total_cached_tokens || 0);
  document.getElementById('kpi-reason').textContent = fmtTok(ops.total_reasoning_tokens || 0);
  document.getElementById('kpi-cost').textContent = '$' + (ops.total_cost_usd || 0).toFixed(4);

  const lines = data.logs || [];
  if (lines.length < renderedLogCount) {
    logBox.innerHTML = '';
    renderedLogCount = 0;
  }
  if (lines.length > renderedLogCount) {
    const frag = document.createDocumentFragment();
    for (let i = renderedLogCount; i < lines.length; i++) {
      const div = document.createElement('div');
      div.className = 'log-line ' + classifyLog(lines[i]);
      div.textContent = lines[i];
      frag.appendChild(div);
    }
    logBox.appendChild(frag);
    renderedLogCount = lines.length;
    if (autoScrollEl.checked) {
      logBox.scrollTop = logBox.scrollHeight;
    }
  }

  document.getElementById('ledger-count').textContent = `${data.results.length} cases`;
  const rows = [...data.results].reverse().map(r => {
    const ok = r.status === 'ok' && r.grade && r.grade.passed;
    const badge = ok ? 'PASS' : (r.status === 'error' ? 'ERR' : 'FAIL');
    const cls = ok ? 'pass' : 'fail';
    const note = r.error_message || (r.grade && r.grade.failure_reason) || 'OK';
    const u = r.usage || {};
    return `<tr>
      <th>${escapeHtml(r.case_id)}</th>
      <td>${fmtTok(r.target_context_tokens)}</td>
      <td><span class="badge ${cls}">${badge}</span></td>
      <td>${((r.grade && r.grade.score) || 0).toFixed(3)}</td>
      <td>${(u.ttft_sec || 0).toFixed(2)}s</td>
      <td>${fmtTok(u.cached_tokens || 0)}</td>
      <td>${(u.reasoning_tokens || 0).toLocaleString()}</td>
      <td>$${(u.total_cost_usd || 0).toFixed(4)}</td>
      <td class="notes">${escapeHtml(String(note).slice(0, 120))}</td>
    </tr>`;
  }).join('');
  casesBody.innerHTML = rows;
}

async function refreshState() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    if (res.ok) renderState(await res.json());
  } catch (e) {}
}

// Connect SSE stream + fallback polling every 2s so updates are instantaneous
function connectStream() {
  const es = new EventSource('/api/stream');
  es.onmessage = (ev) => {
    try { renderState(JSON.parse(ev.data)); } catch (e) {}
  };
  es.onerror = () => {
    es.close();
    setTimeout(connectStream, 2000);
  };
}
refreshState();
connectStream();
setInterval(refreshState, 3000);
</script>
</body>
</html>
"""


def _resolve_active_run_dir(results_dir: Path, explicit_run_dir: Path | None) -> Path | None:
    if explicit_run_dir is not None and explicit_run_dir.exists():
        return explicit_run_dir
    pointer = results_dir / "latest_run.json"
    if pointer.exists():
        try:
            info = json.loads(pointer.read_text(encoding="utf-8"))
            cand = Path(info["run_dir"])
            if cand.exists():
                return cand
        except (OSError, KeyError, json.JSONDecodeError):
            pass
    if not results_dir.exists():
        return None
    dirs = [p for p in results_dir.iterdir() if p.is_dir()]
    if not dirs:
        return None
    return max(dirs, key=lambda p: p.stat().st_mtime)


def build_live_state(results_dir: Path, explicit_run_dir: Path | None = None) -> dict[str, Any]:
    """Assemble live JSON state (meta, logs, completed results, and live scorecard)."""
    run_dir = _resolve_active_run_dir(results_dir, explicit_run_dir)
    if run_dir is None:
        return {"meta": {"status": "idle", "run_id": "waiting"}, "logs": [], "results": [], "scorecard": {}}

    meta: dict[str, Any] = {"run_id": run_dir.name, "status": "idle"}
    meta_file = run_dir / "status.json"
    if meta_file.exists():
        try:
            meta.update(json.loads(meta_file.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass

    log_lines: list[str] = []
    log_file = run_dir / "run.log"
    if log_file.exists():
        try:
            log_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-500:]
        except OSError:
            pass

    ledger = run_dir / "results.jsonl"
    results = load_results_jsonl(ledger) if ledger.exists() else []
    scorecard = compute_scorecard(results).to_dict() if results else {}

    return {
        "meta": meta,
        "logs": log_lines,
        "results": [r.model_dump(mode="json") for r in results],
        "scorecard": scorecard,
    }


def serve_live_ui(
    results_dir: Path = Path("results"),
    run_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Start the local live runner dashboard HTTP + SSE server."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep server stdout quiet

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = _LIVE_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                payload = json.dumps(build_live_state(results_dir, run_dir)).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path == "/api/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last_blob = ""
                try:
                    while True:
                        blob = json.dumps(build_live_state(results_dir, run_dir))
                        if blob != last_blob:
                            self.wfile.write(f"data: {blob}\n\n".encode())
                            self.wfile.flush()
                            last_blob = blob
                        time.sleep(0.75)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Savant-Eval Live Runner UI listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
