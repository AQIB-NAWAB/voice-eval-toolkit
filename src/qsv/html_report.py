"""Self-contained interactive dark-theme HTML call-trace report (no external CDN deps)."""

from __future__ import annotations

import html
import json
import math
from typing import Any

import numpy as np


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _safe_json(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _fmt_num(val: float | None, digits: int = 0, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def _extract_spans(metrics: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    caller_spans = metrics.get("caller_spans")
    agent_spans = metrics.get("agent_spans")
    if caller_spans is None:
        caller_spans = [[t["caller_start_s"], t["caller_end_s"]] for t in metrics.get("turns", [])]
    if agent_spans is None:
        agent_spans = [
            [t["agent_onset_s"], t["agent_end_s"]]
            for t in metrics.get("turns", [])
            if t.get("agent_onset_s") is not None and t.get("agent_end_s") is not None
        ]
    return caller_spans, agent_spans


def _nice_tick_step(duration: float) -> float:
    for step in (0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0):
        if duration / step <= 12:
            return step
    return math.ceil(duration / 10.0)


def _render_timeline_svg(call: dict[str, Any], width: int = 960, height: int = 230) -> str:
    """Render an inline SVG timeline for one call (caller lane, agent lane, markers)."""
    m = call.get("metrics")
    if not call.get("ok") or not m:
        err = _esc(call.get("error") or "Call did not complete.")
        return (
            f'<svg class="timeline-svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-label="Failed call timeline">'
            f'<rect width="{width}" height="{height}" fill="#0d1117" rx="8"/>'
            f'<text x="{width / 2:.0f}" y="{height / 2:.0f}" text-anchor="middle" '
            f'fill="#f85149" font-size="14">Call failed: {err}</text></svg>'
        )

    duration = max(float(m.get("duration_s") or 1.0), 0.5)
    pad_l, pad_r, pad_t, pad_b = 76, 24, 42, 34
    plot_w = width - pad_l - pad_r
    caller_y, agent_y = 66, 134
    bar_h = 34

    def sx(t: float) -> float:
        return pad_l + (max(0.0, min(t, duration)) / duration) * plot_w

    caller_spans, agent_spans = _extract_spans(m)
    parts: list[str] = [
        f'<svg class="timeline-svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Call timeline for {_esc(call.get("call_id", "call"))}">',
        f'<rect width="{width}" height="{height}" fill="#0d1117" rx="8"/>',
    ]

    step = _nice_tick_step(duration)
    t_tick = 0.0
    while t_tick <= duration + 1e-6:
        x = sx(t_tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t - 6}" x2="{x:.1f}" y2="{height - pad_b}" '
            f'stroke="#21262d" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" '
            f'fill="#8b949e" font-size="11">{t_tick:.1f}s</text>'
        )
        t_tick += step

    for label, y, color in (("Caller", caller_y, "#58a6ff"), ("Agent", agent_y, "#3fb950")):
        parts.append(
            f'<rect x="{pad_l}" y="{y}" width="{plot_w}" height="{bar_h}" '
            f'fill="#161b22" stroke="#21262d" rx="4"/>'
        )
        parts.append(
            f'<text x="{pad_l - 12}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="end" '
            f'fill="{color}" font-size="12" font-weight="600">{label}</text>'
        )

    for cs0, cs1 in caller_spans:
        for as0, as1 in agent_spans:
            ov0, ov1 = max(cs0, as0), min(cs1, as1)
            if ov1 > ov0:
                ox0, ox1 = sx(ov0), sx(ov1)
                parts.append(
                    f'<rect x="{ox0:.1f}" y="{caller_y}" width="{max(1.5, ox1 - ox0):.1f}" '
                    f'height="{(agent_y + bar_h) - caller_y}" fill="#f85149" fill-opacity="0.14"/>'
                )

    for cs0, cs1 in caller_spans:
        x0, x1 = sx(cs0), sx(cs1)
        tip = f"Caller speech: {cs0:.2f}s - {cs1:.2f}s ({(cs1 - cs0) * 1000:.0f} ms)"
        parts.append(
            f'<rect class="seg-bar" x="{x0:.1f}" y="{caller_y + 4}" '
            f'width="{max(2.0, x1 - x0):.1f}" height="{bar_h - 8}" rx="4" '
            f'fill="#58a6ff" fill-opacity="0.88" data-tip="{_esc(tip)}"/>'
        )
    for as0, as1 in agent_spans:
        x0, x1 = sx(as0), sx(as1)
        tip = f"Agent speech: {as0:.2f}s - {as1:.2f}s ({(as1 - as0) * 1000:.0f} ms)"
        parts.append(
            f'<rect class="seg-bar" x="{x0:.1f}" y="{agent_y + 4}" '
            f'width="{max(2.0, x1 - x0):.1f}" height="{bar_h - 8}" rx="4" '
            f'fill="#3fb950" fill-opacity="0.88" data-tip="{_esc(tip)}"/>'
        )

    for t in m.get("turns", []):
        c_start = float(t["caller_start_s"])
        x = sx(c_start)
        kind = t.get("kind", "speech")
        bi = t.get("barge_in")
        bc = t.get("backchannel")
        if kind == "backchannel" and bc is not None:
            is_fs = bool(bc.get("false_stop"))
            color = "#f85149" if is_fs else "#d29922"
            tag = "BC FALSE STOP" if is_fs else "BC ok"
            if is_fs and bc.get("stop_latency_ms") is not None:
                tag = f"FS {bc['stop_latency_ms']:.0f}ms"
            tip = f"Turn {t['index']} backchannel at {c_start:.2f}s: {tag.replace('FS ', 'false stop ')}"
            parts.append(
                f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{height - pad_b}" '
                f'stroke="{color}" stroke-width="1.6" stroke-dasharray="4 3"/>'
            )
            parts.append(
                f'<circle class="seg-bar" cx="{x:.1f}" cy="{pad_t - 8}" r="4.5" '
                f'fill="{color}" data-tip="{_esc(tip)}"/>'
            )
            parts.append(
                f'<text x="{x + 5:.1f}" y="{pad_t - 10}" fill="{color}" font-size="10" '
                f'font-weight="600">{_esc(tag)}</text>'
            )
        elif bi is not None and bi.get("agent_was_speaking"):
            yielded = bool(bi.get("yielded"))
            color = "#bc8cff" if yielded else "#f85149"
            lat = bi.get("stop_latency_ms")
            tag = f"BI {lat:.0f}ms" if (yielded and lat is not None) else "BI NO YIELD"
            tip = f"Turn {t['index']} barge-in at {c_start:.2f}s: {tag}"
            parts.append(
                f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{height - pad_b}" '
                f'stroke="{color}" stroke-width="1.6" stroke-dasharray="5 3"/>'
            )
            parts.append(
                f'<polygon class="seg-bar" points="{x:.1f},{pad_t - 13} {x - 5:.1f},{pad_t - 4} '
                f'{x + 5:.1f},{pad_t - 4}" fill="{color}" data-tip="{_esc(tip)}"/>'
            )
            parts.append(
                f'<text x="{x + 6:.1f}" y="{pad_t - 10}" fill="{color}" font-size="10" '
                f'font-weight="600">{_esc(tag)}</text>'
            )
            if yielded and lat is not None:
                stop_s = c_start + lat / 1000.0
                x_stop = sx(stop_s)
                mid_y = caller_y + bar_h + 16
                stop_tip = f"Turn {t['index']} agent stopped at {stop_s:.2f}s ({lat:.0f} ms)"
                parts.append(
                    f'<line class="seg-bar" x1="{x:.1f}" y1="{mid_y}" x2="{x_stop:.1f}" '
                    f'y2="{mid_y}" stroke="#bc8cff" stroke-width="2.2" data-tip="{_esc(stop_tip)}"/>'
                )
                parts.append(
                    f'<line x1="{x_stop:.1f}" y1="{mid_y - 5}" x2="{x_stop:.1f}" y2="{mid_y + 5}" '
                    f'stroke="#bc8cff" stroke-width="2"/>'
                )
        if t.get("false_interruption") and t.get("agent_onset_s") is not None:
            fx = sx(float(t["agent_onset_s"]))
            tip = f"Turn {t['index']} false interruption at {t['agent_onset_s']:.2f}s"
            parts.append(
                f'<line x1="{fx:.1f}" y1="{agent_y - 6}" x2="{fx:.1f}" y2="{agent_y + bar_h + 6}" '
                f'stroke="#f85149" stroke-width="2" stroke-dasharray="3 2"/>'
            )
            parts.append(
                f'<text class="seg-bar" x="{fx + 4:.1f}" y="{agent_y + bar_h + 14}" '
                f'fill="#f85149" font-size="10" font-weight="600" data-tip="{_esc(tip)}">CUT-OFF</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def _render_histogram_svg(
    title: str,
    values: list[float],
    *,
    p50: float | None,
    p95: float | None,
    color: str,
    width: int = 460,
    height: int = 210,
) -> str:
    """Render a self-contained dark-theme SVG histogram with p50/p95 markers."""
    pad_l, pad_r, pad_t, pad_b = 42, 20, 36, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    parts = [
        f'<svg class="hist-svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{_esc(title)}">',
        f'<rect width="{width}" height="{height}" fill="#0d1117" rx="8"/>',
        f'<text x="{pad_l}" y="22" fill="#e6edf3" font-size="13" font-weight="600">{_esc(title)}</text>',
    ]
    if not values:
        parts.append(
            f'<text x="{width / 2:.0f}" y="{height / 2 + 6:.0f}" text-anchor="middle" '
            f'fill="#8b949e" font-size="12">No observations recorded</text></svg>'
        )
        return "".join(parts)

    arr = np.asarray(values, dtype=np.float64)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 20.0:
        lo = max(0.0, lo - 20.0)
        hi = lo + 60.0
    n_bins = min(14, max(5, int(math.sqrt(len(values))) + 2))
    counts, edges = np.histogram(arr, bins=n_bins, range=(lo, hi))
    max_c = max(int(counts.max()), 1)

    def sx(v: float) -> float:
        return pad_l + ((v - lo) / max(hi - lo, 1e-6)) * plot_w

    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" '
        f'stroke="#30363d" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#30363d" stroke-width="1"/>'
    )

    for idx, count in enumerate(counts):
        if count <= 0:
            continue
        x0 = sx(float(edges[idx]))
        x1 = sx(float(edges[idx + 1]))
        bh = (int(count) / max_c) * (plot_h - 14)
        y = pad_t + plot_h - bh
        tip = f"{edges[idx]:.0f}-{edges[idx + 1]:.0f} ms: {int(count)} turns"
        parts.append(
            f'<rect class="seg-bar" x="{x0 + 1:.1f}" y="{y:.1f}" '
            f'width="{max(2.0, x1 - x0 - 2):.1f}" height="{bh:.1f}" rx="2" '
            f'fill="{color}" fill-opacity="0.85" data-tip="{_esc(tip)}"/>'
        )

    for frac in (0.0, 0.5, 1.0):
        val = lo + frac * (hi - lo)
        x = sx(val)
        parts.append(
            f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" '
            f'fill="#8b949e" font-size="10">{val:.0f} ms</text>'
        )
    parts.append(
        f'<text x="{pad_l - 8}" y="{pad_t + 10}" text-anchor="end" '
        f'fill="#8b949e" font-size="10">{max_c}</text>'
    )
    parts.append(
        f'<text x="{pad_l - 8}" y="{pad_t + plot_h}" text-anchor="end" '
        f'fill="#8b949e" font-size="10">0</text>'
    )

    for val, lbl, stroke, dash, y_off in (
        (p50, "p50", "#e6edf3", "", pad_t + 10),
        (p95, "p95", "#d29922", "4 3", pad_t + 23),
    ):
        if val is None:
            continue
        vx = max(pad_l, min(width - pad_r, sx(val)))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{vx:.1f}" y1="{pad_t}" x2="{vx:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="{stroke}" stroke-width="1.4"{dash_attr}/>'
        )
        anchor = "end" if vx > width - 110 else "start"
        dx = -5 if anchor == "end" else 5
        parts.append(
            f'<text x="{vx + dx:.1f}" y="{y_off}" text-anchor="{anchor}" '
            f'fill="{stroke}" font-size="10" font-weight="600">{lbl} {val:.0f}ms</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


_STYLE = """
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --blue: #58a6ff;
    --green: #3fb950;
    --purple: #bc8cff;
    --amber: #d29922;
    --red: #f85149;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }
  code, pre {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.9em;
  }
  .wrap { max-width: 1120px; margin: 0 auto; }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 20px;
  }
  h1 { margin: 0 0 6px; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.01em; }
  h2 { margin: 0 0 12px; font-size: 1.05rem; font-weight: 600; color: var(--text); }
  .sub { color: var(--muted); font-size: 0.9rem; margin: 0; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .badge {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    background: #21262d;
    border: 1px solid var(--border);
    color: var(--text);
  }
  .badge-ok {
    border-color: rgba(63, 185, 80, 0.45);
    color: var(--green);
    background: rgba(63, 185, 80, 0.1);
  }
  .badge-warn {
    border-color: rgba(210, 153, 34, 0.45);
    color: var(--amber);
    background: rgba(210, 153, 34, 0.1);
  }
  .badge-fail {
    border-color: rgba(248, 81, 73, 0.45);
    color: var(--red);
    background: rgba(248, 81, 73, 0.1);
  }
  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .kpi-ok { border-top: 2px solid var(--green); }
  .kpi-warn { border-top: 2px solid var(--amber); }
  .kpi-fail { border-top: 2px solid var(--red); }
  .kpi-neutral { border-top: 2px solid var(--blue); }
  .kpi-label {
    font-size: 0.78rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .kpi-value { font-size: 1.35rem; font-weight: 700; margin: 4px 0 2px; }
  .kpi-sub { font-size: 0.8rem; color: var(--muted); }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 18px;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, button, input[type=range] {
    background: #0d1117;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 0.85rem;
  }
  button { cursor: pointer; }
  button:hover { border-color: var(--blue); }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.8rem;
    color: var(--muted);
    margin-bottom: 10px;
  }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .timeline-scroll {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #0d1117;
  }
  .timeline-svg { display: block; }
  .hist-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 14px;
  }
  .hist-svg {
    width: 100%;
    height: auto;
    display: block;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #21262d; }
  th {
    color: var(--muted);
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  tr.call-row { cursor: pointer; }
  tr.call-row:hover { background: rgba(88, 166, 255, 0.08); }
  tr.call-row.active { background: rgba(88, 166, 255, 0.14); }
  .pill {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
  }
  .pill-ok { background: rgba(63, 185, 80, 0.15); color: var(--green); }
  .pill-fail { background: rgba(248, 81, 73, 0.15); color: var(--red); }
  .pill-warn { background: rgba(210, 153, 34, 0.15); color: var(--amber); }
  .pill-bi { background: rgba(188, 140, 255, 0.15); color: var(--purple); }
  .tooltip {
    position: fixed;
    pointer-events: none;
    z-index: 99;
    display: none;
    background: #1f242c;
    border: 1px solid var(--blue);
    color: var(--text);
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 0.8rem;
    max-width: 320px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
  }
  .call-meta { font-size: 0.82rem; color: var(--muted); margin-bottom: 10px; }
  footer { color: var(--muted); font-size: 0.8rem; text-align: center; padding: 8px 0 16px; }
"""

_SCRIPT_TEMPLATE = """
(function() {
  const CALLS = __CALLS_JSON__;
  let activeIdx = __FIRST_IDX__;
  let zoom = 1;
  const select = document.getElementById("call-select");
  const prevBtn = document.getElementById("prev-call");
  const nextBtn = document.getElementById("next-call");
  const zoomSlider = document.getElementById("zoom-slider");
  const host = document.getElementById("timeline-host");
  const metaEl = document.getElementById("call-meta");
  const turnHost = document.getElementById("turn-table-host");
  const tipEl = document.getElementById("tooltip");

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function niceStep(dur) {
    for (const st of [0.5, 1, 2, 5, 10, 15, 30, 60]) {
      if (dur / st <= 12 * zoom) return st;
    }
    return Math.ceil(dur / (10 * zoom));
  }

  function renderTimeline(call) {
    const width = Math.round(960 * zoom), height = 230;
    if (!call || !call.ok || !call.metrics) {
      const err = call ? (call.error || "Call failed") : "No calls";
      return `<svg class="timeline-svg" viewBox="0 0 ${width} ${height}" `
        + `width="${width}" height="${height}">`
        + `<rect width="${width}" height="${height}" fill="#0d1117" rx="8"/>`
        + `<text x="${width / 2}" y="${height / 2}" text-anchor="middle" `
        + `fill="#f85149" font-size="14">Call failed: ${esc(err)}</text></svg>`;
    }
    const m = call.metrics;
    const dur = Math.max(Number(m.duration_s || 1), 0.5);
    const padL = 76, padR = 24, padT = 42, padB = 34, plotW = width - padL - padR;
    const callerY = 66, agentY = 134, barH = 34;
    const sx = t => padL + (Math.max(0, Math.min(t, dur)) / dur) * plotW;
    const cSpans = m.caller_spans || (m.turns || []).map(t => [t.caller_start_s, t.caller_end_s]);
    const aSpans = m.agent_spans || (m.turns || [])
      .filter(t => t.agent_onset_s != null && t.agent_end_s != null)
      .map(t => [t.agent_onset_s, t.agent_end_s]);

    const p = [
      `<svg class="timeline-svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">`,
      `<rect width="${width}" height="${height}" fill="#0d1117" rx="8"/>`,
    ];
    const step = niceStep(dur);
    for (let t = 0; t <= dur + 1e-6; t += step) {
      const x = sx(t).toFixed(1);
      p.push(
        `<line x1="${x}" y1="${padT - 6}" x2="${x}" y2="${height - padB}" `
        + `stroke="#21262d" stroke-width="1"/>`
      );
      p.push(
        `<text x="${x}" y="${height - 12}" text-anchor="middle" `
        + `fill="#8b949e" font-size="11">${t.toFixed(1)}s</text>`
      );
    }
    for (const [lbl, y, col] of [["Caller", callerY, "#58a6ff"], ["Agent", agentY, "#3fb950"]]) {
      p.push(
        `<rect x="${padL}" y="${y}" width="${plotW}" height="${barH}" `
        + `fill="#161b22" stroke="#21262d" rx="4"/>`
      );
      p.push(
        `<text x="${padL - 12}" y="${(y + barH / 2 + 4).toFixed(1)}" text-anchor="end" `
        + `fill="${col}" font-size="12" font-weight="600">${lbl}</text>`
      );
    }
    for (const [c0, c1] of cSpans) {
      for (const [a0, a1] of aSpans) {
        const o0 = Math.max(c0, a0), o1 = Math.min(c1, a1);
        if (o1 > o0) {
          const ox0 = sx(o0), ox1 = sx(o1);
          p.push(
            `<rect x="${ox0.toFixed(1)}" y="${callerY}" width="${Math.max(1.5, ox1 - ox0).toFixed(1)}" `
            + `height="${(agentY + barH) - callerY}" fill="#f85149" fill-opacity="0.14"/>`
          );
        }
      }
    }
    for (const [c0, c1] of cSpans) {
      const x0 = sx(c0), x1 = sx(c1);
      const tip = `Caller speech: ${c0.toFixed(2)}s - ${c1.toFixed(2)}s (${Math.round((c1 - c0) * 1000)} ms)`;
      p.push(
        `<rect class="seg-bar" x="${x0.toFixed(1)}" y="${callerY + 4}" `
        + `width="${Math.max(2, x1 - x0).toFixed(1)}" height="${barH - 8}" rx="4" `
        + `fill="#58a6ff" fill-opacity="0.88" data-tip="${esc(tip)}"/>`
      );
    }
    for (const [a0, a1] of aSpans) {
      const x0 = sx(a0), x1 = sx(a1);
      const tip = `Agent speech: ${a0.toFixed(2)}s - ${a1.toFixed(2)}s (${Math.round((a1 - a0) * 1000)} ms)`;
      p.push(
        `<rect class="seg-bar" x="${x0.toFixed(1)}" y="${agentY + 4}" `
        + `width="${Math.max(2, x1 - x0).toFixed(1)}" height="${barH - 8}" rx="4" `
        + `fill="#3fb950" fill-opacity="0.88" data-tip="${esc(tip)}"/>`
      );
    }
    for (const t of (m.turns || [])) {
      const x = sx(t.caller_start_s);
      if (t.kind === "backchannel" && t.backchannel) {
        const fs = Boolean(t.backchannel.false_stop);
        const col = fs ? "#f85149" : "#d29922";
        const tag = fs && t.backchannel.stop_latency_ms != null
          ? `FS ${Math.round(t.backchannel.stop_latency_ms)}ms`
          : (fs ? "BC FALSE STOP" : "BC ok");
        const tipTag = tag.replace("FS ", "false stop ");
        const tip = `Turn ${t.index} backchannel at ${t.caller_start_s.toFixed(2)}s: ${tipTag}`;
        p.push(
          `<line x1="${x.toFixed(1)}" y1="${padT - 4}" x2="${x.toFixed(1)}" y2="${height - padB}" `
          + `stroke="${col}" stroke-width="1.6" stroke-dasharray="4 3"/>`
        );
        p.push(
          `<circle class="seg-bar" cx="${x.toFixed(1)}" cy="${padT - 8}" r="4.5" `
          + `fill="${col}" data-tip="${esc(tip)}"/>`
        );
        p.push(
          `<text x="${(x + 5).toFixed(1)}" y="${padT - 10}" fill="${col}" `
          + `font-size="10" font-weight="600">${esc(tag)}</text>`
        );
      } else if (t.barge_in && t.barge_in.agent_was_speaking) {
        const yld = Boolean(t.barge_in.yielded);
        const col = yld ? "#bc8cff" : "#f85149";
        const lat = t.barge_in.stop_latency_ms;
        const tag = (yld && lat != null) ? `BI ${Math.round(lat)}ms` : "BI NO YIELD";
        const tip = `Turn ${t.index} barge-in at ${t.caller_start_s.toFixed(2)}s: ${tag}`;
        p.push(
          `<line x1="${x.toFixed(1)}" y1="${padT - 4}" x2="${x.toFixed(1)}" y2="${height - padB}" `
          + `stroke="${col}" stroke-width="1.6" stroke-dasharray="5 3"/>`
        );
        p.push(
          `<polygon class="seg-bar" points="${x.toFixed(1)},${padT - 13} `
          + `${(x - 5).toFixed(1)},${padT - 4} ${(x + 5).toFixed(1)},${padT - 4}" `
          + `fill="${col}" data-tip="${esc(tip)}"/>`
        );
        p.push(
          `<text x="${(x + 6).toFixed(1)}" y="${padT - 10}" fill="${col}" `
          + `font-size="10" font-weight="600">${esc(tag)}</text>`
        );
        if (yld && lat != null) {
          const stopS = t.caller_start_s + lat / 1000;
          const xStop = sx(stopS);
          const midY = callerY + barH + 16;
          const stopTip = `Turn ${t.index} agent stopped at ${stopS.toFixed(2)}s (${Math.round(lat)} ms)`;
          p.push(
            `<line class="seg-bar" x1="${x.toFixed(1)}" y1="${midY}" x2="${xStop.toFixed(1)}" `
            + `y2="${midY}" stroke="#bc8cff" stroke-width="2.2" data-tip="${esc(stopTip)}"/>`
          );
          p.push(
            `<line x1="${xStop.toFixed(1)}" y1="${midY - 5}" x2="${xStop.toFixed(1)}" `
            + `y2="${midY + 5}" stroke="#bc8cff" stroke-width="2"/>`
          );
        }
      }
      if (t.false_interruption && t.agent_onset_s != null) {
        const fx = sx(t.agent_onset_s);
        const tip = `Turn ${t.index} false interruption at ${t.agent_onset_s.toFixed(2)}s`;
        p.push(
          `<line x1="${fx.toFixed(1)}" y1="${agentY - 6}" x2="${fx.toFixed(1)}" `
          + `y2="${agentY + barH + 6}" stroke="#f85149" stroke-width="2" stroke-dasharray="3 2"/>`
        );
        p.push(
          `<text class="seg-bar" x="${(fx + 4).toFixed(1)}" y="${agentY + barH + 14}" `
          + `fill="#f85149" font-size="10" font-weight="600" data-tip="${esc(tip)}">CUT-OFF</text>`
        );
      }
    }
    p.push("</svg>");
    return p.join("");
  }

  function renderTurns(call) {
    if (!call || !call.ok || !call.metrics) { turnHost.innerHTML = ""; return; }
    const rows = (call.metrics.turns || []).map(t => {
      let badge = '<span class="pill pill-ok">speech</span>';
      if (t.kind === "backchannel") {
        badge = (t.backchannel && t.backchannel.false_stop)
          ? '<span class="pill pill-fail">backchannel (FALSE STOP)</span>'
          : '<span class="pill pill-warn">backchannel</span>';
      } else if (t.interrupt) {
        badge = '<span class="pill pill-bi">barge-in</span>';
      }
      const gap = t.turn_gap_ms == null ? "n/a" : `${Math.round(t.turn_gap_ms)} ms`;
      let outcome = "ok";
      if (t.false_interruption) {
        outcome = '<span class="pill pill-fail">cut-off</span>';
      } else if (t.barge_in && t.barge_in.agent_was_speaking) {
        outcome = t.barge_in.yielded
          ? `yielded (${Math.round(t.barge_in.stop_latency_ms)} ms)`
          : '<span class="pill pill-fail">no yield</span>';
      } else if (t.backchannel && t.backchannel.agent_was_speaking) {
        const ms = Math.round(t.backchannel.stop_latency_ms || 0);
        outcome = t.backchannel.false_stop
          ? `<span class="pill pill-fail">false stop (${ms} ms)</span>`
          : "kept speaking";
      }
      const wer = t.wer == null ? "n/a" : `${(t.wer * 100).toFixed(1)}%`;
      const win = `${t.caller_start_s.toFixed(2)}s - ${t.caller_end_s.toFixed(2)}s`;
      return `<tr><td>${t.index}</td><td>${badge}</td><td>${win}</td><td>${gap}</td>`
        + `<td>${outcome}</td><td>${Math.round(t.overlap_ms)} ms</td><td>${wer}</td></tr>`;
    }).join("");
    turnHost.innerHTML = '<div class="table-wrap"><table><thead><tr>'
      + "<th>#</th><th>Type</th><th>Caller window</th>"
      + "<th>Turn gap</th><th>Outcome</th><th>Overlap</th><th>WER</th></tr></thead>"
      + `<tbody>${rows}</tbody></table></div>`;
  }

  function update() {
    const call = CALLS[activeIdx];
    if (select) select.value = String(activeIdx);
    if (call && call.ok && call.metrics) {
      const m = call.metrics;
      const bits = [
        `Duration: ${Number(m.duration_s || 0).toFixed(2)}s`,
        `Overlap: ${Math.round(m.total_overlap_ms || 0)} ms`,
        `Caller segs: ${m.caller_segments}`,
        `Agent segs: ${m.agent_segments}`,
      ];
      if (call.impairment_stats) {
        const im = call.impairment_stats;
        const pct = (im.drop_rate * 100).toFixed(1);
        bits.push(`Dropped: ${im.frames_dropped}/${im.frames_processed} (${pct}%)`);
        if (im.mean_delay_ms > 0) bits.push(`Mean jitter delay: ${im.mean_delay_ms} ms`);
      }
      metaEl.textContent = bits.join(" · ");
    } else if (call) {
      metaEl.textContent = `Error: ${call.error || "failed"}`;
    }
    host.innerHTML = renderTimeline(call);
    renderTurns(call);
    document.querySelectorAll("tr.call-row").forEach(tr => {
      tr.classList.toggle("active", Number(tr.dataset.idx) === activeIdx);
    });
    bindTooltips();
  }

  function bindTooltips() {
    document.querySelectorAll("[data-tip]").forEach(el => {
      el.addEventListener("mousemove", ev => {
        tipEl.textContent = el.getAttribute("data-tip");
        tipEl.style.display = "block";
        tipEl.style.left = Math.min(window.innerWidth - 330, ev.clientX + 14) + "px";
        tipEl.style.top = (ev.clientY + 14) + "px";
      });
      el.addEventListener("mouseleave", () => { tipEl.style.display = "none"; });
    });
  }

  if (select) select.addEventListener("change", () => { activeIdx = Number(select.value); update(); });
  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (CALLS.length) { activeIdx = (activeIdx - 1 + CALLS.length) % CALLS.length; update(); }
    });
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      if (CALLS.length) { activeIdx = (activeIdx + 1) % CALLS.length; update(); }
    });
  }
  if (zoomSlider) {
    zoomSlider.addEventListener("input", () => { zoom = Number(zoomSlider.value); update(); });
  }
  document.querySelectorAll("tr.call-row").forEach(tr => {
    tr.addEventListener("click", () => { activeIdx = Number(tr.dataset.idx); update(); });
  });
  document.addEventListener("keydown", ev => {
    if (!CALLS.length || ev.target.tagName === "SELECT" || ev.target.tagName === "INPUT") return;
    if (ev.key === "ArrowLeft") { activeIdx = (activeIdx - 1 + CALLS.length) % CALLS.length; update(); }
    if (ev.key === "ArrowRight") { activeIdx = (activeIdx + 1) % CALLS.length; update(); }
  });
  if (CALLS.length) update();
  else bindTooltips();
})();
"""


def render_html(report: dict[str, Any]) -> str:
    """Render an interactive, completely self-contained HTML call-trace report."""
    run = report.get("run", {})
    s = report.get("summary", {})
    calls: list[dict[str, Any]] = report.get("calls", [])
    assertions: list[dict[str, Any]] = report.get("assertions", [])

    all_gaps: list[float] = []
    all_stops: list[float] = []
    for c in calls:
        m = c.get("metrics")
        if not c.get("ok") or not m:
            continue
        for t in m.get("turns", []):
            gap = t.get("turn_gap_ms")
            if gap is not None and gap >= 0:
                all_gaps.append(float(gap))
            bi = t.get("barge_in")
            if bi and bi.get("yielded") and bi.get("stop_latency_ms") is not None:
                all_stops.append(float(bi["stop_latency_ms"]))

    gap_stats = s.get("turn_gap_ms", {})
    bargein = s.get("bargein", {})
    stop_stats = bargein.get("stop_latency_ms", {})
    bc = s.get("backchannel") or {}
    fi = s.get("false_interruptions", {})
    wer = s.get("wer", {})

    first_idx = next((i for i, c in enumerate(calls) if c.get("ok") and c.get("metrics")), 0)
    initial_svg = _render_timeline_svg(calls[first_idx]) if calls else ""
    gap_hist_svg = _render_histogram_svg(
        "Turn gap latency (ms)",
        all_gaps,
        p50=gap_stats.get("p50"),
        p95=gap_stats.get("p95"),
        color="#58a6ff",
    )
    stop_hist_svg = _render_histogram_svg(
        "Barge-in stop latency (ms)",
        all_stops,
        p50=stop_stats.get("p50"),
        p95=stop_stats.get("p95"),
        color="#bc8cff",
    )

    meta_badges: list[str] = [
        f'<span class="badge">{_esc(run.get("mode", "run"))}</span>',
        f'<span class="badge">{_esc(run.get("transport", "unknown"))}</span>',
        f'<span class="badge">{_esc(run.get("sample_rate_hz", 8000))} Hz</span>',
        f'<span class="badge">seed {_esc(run.get("seed", 0))}</span>',
    ]
    if run.get("impairments"):
        imp = run["impairments"]
        imp_parts: list[str] = []
        if imp.get("mulaw"):
            imp_parts.append("mu-law")
        if imp.get("packet_loss_pct"):
            imp_parts.append(f"loss {imp['packet_loss_pct']:g}%")
        if imp.get("burst_loss_ms"):
            imp_parts.append(f"burst {imp['burst_loss_ms']:g}ms")
        if imp.get("jitter_ms"):
            imp_parts.append(f"jitter {imp['jitter_ms']:g}ms")
        if imp.get("snr_db") is not None:
            prof = imp.get("noise_profile")
            snr_s = f"SNR {imp['snr_db']:g}dB"
            if prof and prof != "white":
                snr_s += f" ({prof})"
            imp_parts.append(snr_s)
        meta_badges.append(f'<span class="badge badge-warn">Impaired: {_esc(", ".join(imp_parts))}</span>')

    if assertions:
        failed_a = sum(1 for a in assertions if not a.get("passed"))
        cls = "badge-fail" if failed_a else "badge-ok"
        label = (
            f"{failed_a} assertion(s) FAILED"
            if failed_a
            else f"{len(assertions)}/{len(assertions)} assertions pass"
        )
        meta_badges.append(f'<span class="badge {cls}">{_esc(label)}</span>')

    yr = bargein.get("yield_rate")
    yr_str = "n/a" if yr is None else f"{yr * 100:.0f}%"
    y_cnt = bargein.get("interruptions_yielded", 0)
    a_cnt = bargein.get("interruptions_attempted", 0)
    kpi_cards = [
        (
            "Calls OK",
            f"{s.get('calls_ok', 0)}/{s.get('calls', 0)}",
            f"{(s.get('success_rate', 0.0) * 100):.0f}% success · {s.get('turns', 0)} turns",
            "ok" if s.get("calls_failed", 0) == 0 else "fail",
        ),
        (
            "Turn Gap (p50 / p95)",
            f"{_fmt_num(gap_stats.get('p50'))} / {_fmt_num(gap_stats.get('p95'))} ms",
            f"p99 {_fmt_num(gap_stats.get('p99'))} ms · max {_fmt_num(gap_stats.get('max'))} ms",
            "neutral",
        ),
        (
            "Barge-in Stop (p50 / p95)",
            f"{_fmt_num(stop_stats.get('p50'))} / {_fmt_num(stop_stats.get('p95'))} ms",
            f"p99 {_fmt_num(stop_stats.get('p99'))} ms · yielded {y_cnt}/{a_cnt} ({yr_str})",
            "ok" if (yr is None or yr >= 0.9) else "warn",
        ),
        (
            "False Interruptions",
            str(fi.get("count", 0)),
            "agent cut caller off"
            + (f" ({fi['rate_per_turn'] * 100:.1f}%)" if fi.get("rate_per_turn") is not None else ""),
            "ok" if fi.get("count", 0) == 0 else "fail",
        ),
    ]
    if bc.get("turns"):
        bc_rate = bc.get("backchannel_false_stop_rate")
        bc_rate_s = "n/a" if bc_rate is None else f"{bc_rate * 100:.0f}% false-stop rate"
        kpi_cards.append(
            (
                "Backchannel False Stops",
                f"{bc.get('false_stops', 0)}/{bc.get('attempted', 0)}",
                bc_rate_s,
                "ok" if bc.get("false_stops", 0) == 0 else "fail",
            )
        )
    if wer.get("words"):
        kpi_cards.append(
            (
                "Corpus WER",
                _fmt_num(None if wer.get("corpus") is None else wer["corpus"] * 100, 1, "%"),
                f"{wer.get('errors', 0)} errors / {wer.get('words', 0)} words",
                "neutral",
            )
        )

    kpi_html = "".join(
        f'<div class="kpi kpi-{tone}"><div class="kpi-label">{_esc(lbl)}</div>'
        f'<div class="kpi-value">{_esc(val)}</div><div class="kpi-sub">{_esc(sub)}</div></div>'
        for lbl, val, sub, tone in kpi_cards
    )

    call_options = "".join(
        f'<option value="{i}"{" selected" if i == first_idx else ""}>'
        f'{_esc(c.get("call_id", f"call-{i + 1}"))} ({"ok" if c.get("ok") else "failed"})</option>'
        for i, c in enumerate(calls)
    )

    assertions_section = ""
    if assertions:
        rows = []
        for a in assertions:
            actual = "n/a" if a.get("actual") is None else f"{a['actual']:.3f}".rstrip("0").rstrip(".")
            passed = bool(a.get("passed"))
            rows.append(
                f'<tr><td><code>{_esc(a.get("name"))}</code></td><td>{_esc(a.get("limit"))}</td>'
                f'<td>{_esc(actual)}</td><td><span class="pill {"pill-ok" if passed else "pill-fail"}">'
                f'{"PASS" if passed else "FAIL"}</span></td></tr>'
            )
        assertions_section = (
            '<section class="panel"><h2>Assertions</h2>'
            '<div class="table-wrap">'
            "<table><thead><tr><th>Check</th><th>Limit</th><th>Actual</th><th>Result</th></tr></thead>"
            f'<tbody>{"".join(rows)}</tbody></table></div></section>'
        )

    calls_rows: list[str] = []
    for i, c in enumerate(calls):
        m = c.get("metrics")
        if not c.get("ok") or not m:
            calls_rows.append(
                f'<tr class="call-row" data-idx="{i}"><td><code>{_esc(c.get("call_id"))}</code></td>'
                f'<td><span class="pill pill-fail">FAIL</span></td>'
                f'<td colspan="6">{_esc(c.get("error"))}</td></tr>'
            )
            continue
        sm = m.get("summary", {})
        stops = [
            f"{t['barge_in']['stop_latency_ms']:.0f}"
            for t in m.get("turns", [])
            if t.get("barge_in") and t["barge_in"].get("stop_latency_ms") is not None
        ]
        wer_s = _fmt_num(None if m.get("wer") is None else m["wer"] * 100, 1, "%")
        calls_rows.append(
            f'<tr class="call-row" data-idx="{i}"><td><code>{_esc(c.get("call_id"))}</code></td>'
            f'<td><span class="pill pill-ok">OK</span></td>'
            f'<td>{len(m.get("turns", []))}</td>'
            f'<td>{_fmt_num(sm.get("turn_gap_ms", {}).get("p50"))} ms</td>'
            f'<td>{_esc(", ".join(stops) + " ms" if stops else "n/a")}</td>'
            f'<td>{sm.get("false_interruptions", 0)}</td>'
            f'<td>{sm.get("false_stops", 0)}</td>'
            f"<td>{wer_s}</td></tr>"
        )

    script_body = _SCRIPT_TEMPLATE.replace("__CALLS_JSON__", _safe_json(calls)).replace(
        "__FIRST_IDX__", str(first_idx)
    )
    scenario_esc = _esc(run.get("scenario", "unknown"))
    desc_text = str(run.get("description") or "").strip()
    desc_html = f'\n      <p class="sub" style="margin-top:4px;">{_esc(desc_text)}</p>' if desc_text else ""
    run_id_esc = _esc(run.get("id", "run"))
    started_esc = _esc(run.get("started_utc", ""))
    wall_esc = _esc(run.get("wall_time_s", 0))
    ver_esc = _esc(report.get("tool", {}).get("version", ""))

    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>qsv trace report: {scenario_esc}</title>\n"
        f"<style>{_STYLE}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="wrap">\n'
        "  <header>\n"
        "    <div>\n"
        f"      <h1>qsv call-trace report: {scenario_esc}</h1>\n"
        f'      <p class="sub">Run <code>{run_id_esc}</code> · {started_esc} UTC · '
        f"wall time {wall_esc}s</p>{desc_html}\n"
        "    </div>\n"
        f'    <div class="badges">{"".join(meta_badges)}</div>\n'
        "  </header>\n"
        f'  <section class="kpis">{kpi_html}</section>\n'
        '  <section class="panel">\n'
        '    <div class="toolbar">\n'
        "      <h2>Call Audio Timeline</h2>\n"
        '      <div class="controls">\n'
        '        <button id="prev-call" type="button">&larr; Prev</button>\n'
        f'        <select id="call-select" aria-label="Select call">{call_options}</select>\n'
        '        <button id="next-call" type="button">Next &rarr;</button>\n'
        '        <label style="font-size:0.8rem;color:var(--muted);">Zoom '
        '<input id="zoom-slider" type="range" min="1" max="4" step="0.5" value="1" '
        'style="vertical-align:middle;width:90px;"></label>\n'
        "      </div>\n"
        "    </div>\n"
        '    <div class="legend">\n'
        '      <span><i class="swatch" style="background:#58a6ff"></i>Caller speech</span>\n'
        '      <span><i class="swatch" style="background:#3fb950"></i>Agent speech</span>\n'
        '      <span><i class="swatch" style="background:#bc8cff"></i>Barge-in (yielded)</span>\n'
        '      <span><i class="swatch" style="background:#d29922"></i>Backchannel (ok)</span>\n'
        '      <span><i class="swatch" style="background:#f85149"></i>'
        "False stop / cut-off / no-yield / overlap</span>\n"
        "    </div>\n"
        '    <div id="call-meta" class="call-meta"></div>\n'
        f'    <div class="timeline-scroll" id="timeline-host">{initial_svg}</div>\n'
        '    <div id="turn-table-host" style="margin-top:14px;"></div>\n'
        "  </section>\n"
        '  <section class="panel">\n'
        "    <h2>Latency Histograms</h2>\n"
        '    <div class="hist-grid">\n'
        f"      <div>{gap_hist_svg}</div>\n"
        f"      <div>{stop_hist_svg}</div>\n"
        "    </div>\n"
        "  </section>\n"
        f"  {assertions_section}\n"
        '  <section class="panel">\n'
        f"    <h2>Calls ({len(calls)})</h2>\n"
        '    <div class="table-wrap">\n'
        "    <table><thead><tr><th>Call ID</th><th>Status</th><th>Turns</th><th>Gap p50</th>"
        "<th>Stop (ms)</th><th>False int.</th><th>False stops</th><th>WER</th></tr></thead>"
        f'<tbody id="calls-tbody">{"".join(calls_rows)}</tbody></table>\n'
        "    </div>\n"
        "  </section>\n"
        f"  <footer>Generated by qsv {ver_esc} · Self-contained report (no external assets)</footer>\n"
        "</div>\n"
        '<div class="tooltip" id="tooltip"></div>\n'
        f"<script>{script_body}</script>\n"
        "</body>\n"
        "</html>\n"
    )
