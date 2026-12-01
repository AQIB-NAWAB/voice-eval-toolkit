"""Compare two ``qsv`` JSON reports and gate CI builds on regressions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DiffThresholds:
    """Maximum allowed regressions between baseline and current reports."""

    max_stop_regression_ms: float | None = None
    max_gap_regression_ms: float | None = None
    max_wer_regression: float | None = None
    max_yield_drop: float | None = None
    max_false_interruptions_delta: int | None = None
    max_false_stops_delta: int | None = None


@dataclass(frozen=True)
class MetricDelta:
    key: str
    label: str
    unit: str  # "ms", "%", "count"
    baseline: float | None
    current: float | None
    delta: float | None
    pct_change: float | None
    higher_is_better: bool
    status: str  # "improved", "regressed", "unchanged", "n/a"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "unit": self.unit,
            "baseline": self.baseline,
            "current": self.current,
            "delta": round(self.delta, 4) if self.delta is not None else None,
            "pct_change": round(self.pct_change, 2) if self.pct_change is not None else None,
            "higher_is_better": self.higher_is_better,
            "status": self.status,
        }


@dataclass(frozen=True)
class DiffCheck:
    name: str
    metric: str
    limit: float
    actual_delta: float | None
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "metric": self.metric,
            "limit": self.limit,
            "actual_delta": round(self.actual_delta, 4) if self.actual_delta is not None else None,
            "passed": self.passed,
        }
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass
class DiffReport:
    baseline_path: str
    current_path: str
    baseline_run: dict[str, Any]
    current_run: dict[str, Any]
    metrics: list[MetricDelta] = field(default_factory=list)
    checks: list[DiffCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def metric(self, key: str) -> MetricDelta | None:
        return next((m for m in self.metrics if m.key == key), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": {
                "path": self.baseline_path,
                "id": self.baseline_run.get("id"),
                "scenario": self.baseline_run.get("scenario"),
                "transport": self.baseline_run.get("transport"),
                "callers": self.baseline_run.get("callers"),
            },
            "current": {
                "path": self.current_path,
                "id": self.current_run.get("id"),
                "scenario": self.current_run.get("scenario"),
                "transport": self.current_run.get("transport"),
                "callers": self.current_run.get("callers"),
            },
            "passed": self.passed,
            "metrics": [m.to_dict() for m in self.metrics],
            "checks": [c.to_dict() for c in self.checks],
        }


def load_report(path: str | Path) -> dict[str, Any]:
    """Load and lightly validate a ``qsv`` JSON report file."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read report {p}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict) or "summary" not in raw or "run" not in raw:
        raise ValueError(f"{p}: not a valid qsv report (missing 'run' or 'summary')")
    return raw


def _get_nested(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _delta_row(
    key: str,
    label: str,
    unit: str,
    baseline: float | None,
    current: float | None,
    *,
    higher_is_better: bool = False,
) -> MetricDelta:
    b = float(baseline) if baseline is not None else None
    c = float(current) if current is not None else None
    if b is None or c is None:
        return MetricDelta(
            key=key,
            label=label,
            unit=unit,
            baseline=b,
            current=c,
            delta=None,
            pct_change=None,
            higher_is_better=higher_is_better,
            status="n/a",
        )
    delta = c - b
    pct = ((delta / b) * 100.0) if abs(b) > 1e-12 else None
    if abs(delta) <= 1e-9:
        status = "unchanged"
    elif (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better):
        status = "improved"
    else:
        status = "regressed"
    return MetricDelta(
        key=key,
        label=label,
        unit=unit,
        baseline=b,
        current=c,
        delta=delta,
        pct_change=pct,
        higher_is_better=higher_is_better,
        status=status,
    )


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    thresholds: DiffThresholds | None = None,
    baseline_path: str = "baseline.json",
    current_path: str = "current.json",
) -> DiffReport:
    """Compute metric deltas and evaluate optional regression gates."""
    bs = baseline.get("summary", {})
    cs = current.get("summary", {})

    metrics = [
        _delta_row(
            "turn_gap_p50_ms",
            "Turn gap p50",
            "ms",
            _get_nested(bs, "turn_gap_ms", "p50"),
            _get_nested(cs, "turn_gap_ms", "p50"),
        ),
        _delta_row(
            "turn_gap_p95_ms",
            "Turn gap p95",
            "ms",
            _get_nested(bs, "turn_gap_ms", "p95"),
            _get_nested(cs, "turn_gap_ms", "p95"),
        ),
        _delta_row(
            "bargein_stop_p50_ms",
            "Barge-in stop p50",
            "ms",
            _get_nested(bs, "bargein", "stop_latency_ms", "p50"),
            _get_nested(cs, "bargein", "stop_latency_ms", "p50"),
        ),
        _delta_row(
            "bargein_stop_p95_ms",
            "Barge-in stop p95",
            "ms",
            _get_nested(bs, "bargein", "stop_latency_ms", "p95"),
            _get_nested(cs, "bargein", "stop_latency_ms", "p95"),
        ),
        _delta_row(
            "yield_rate",
            "Barge-in yield rate",
            "%",
            _get_nested(bs, "bargein", "yield_rate"),
            _get_nested(cs, "bargein", "yield_rate"),
            higher_is_better=True,
        ),
        _delta_row(
            "false_interruptions",
            "False interruptions",
            "count",
            _get_nested(bs, "false_interruptions", "count", default=0),
            _get_nested(cs, "false_interruptions", "count", default=0),
        ),
        _delta_row(
            "false_stops",
            "False stops (backchannel)",
            "count",
            _get_nested(bs, "backchannel", "false_stops", default=0),
            _get_nested(cs, "backchannel", "false_stops", default=0),
        ),
    ]

    b_bc_rate = _get_nested(bs, "backchannel", "backchannel_false_stop_rate")
    c_bc_rate = _get_nested(cs, "backchannel", "backchannel_false_stop_rate")
    if b_bc_rate is not None or c_bc_rate is not None:
        metrics.append(
            _delta_row(
                "backchannel_false_stop_rate",
                "Backchannel false-stop rate",
                "%",
                b_bc_rate,
                c_bc_rate,
            )
        )

    metrics.append(
        _delta_row(
            "wer",
            "WER (corpus)",
            "%",
            _get_nested(bs, "wer", "corpus"),
            _get_nested(cs, "wer", "corpus"),
        )
    )
    metrics.append(
        _delta_row(
            "success_rate",
            "Call success rate",
            "%",
            bs.get("success_rate"),
            cs.get("success_rate"),
            higher_is_better=True,
        )
    )

    by_key = {m.key: m for m in metrics}
    th = thresholds or DiffThresholds()
    checks: list[DiffCheck] = []

    def _gate(name: str, metric_key: str, limit: float | None, *, invert: bool = False) -> None:
        if limit is None:
            return
        m = by_key[metric_key]
        if m.baseline is None and m.current is None:
            checks.append(
                DiffCheck(name, metric_key, limit, None, False, "no measurement in either report")
            )
            return
        if m.current is None:
            checks.append(
                DiffCheck(name, metric_key, limit, None, False, "measurement missing in current report")
            )
            return
        if m.baseline is None:
            checks.append(
                DiffCheck(name, metric_key, limit, None, False, "measurement missing in baseline report")
            )
            return
        regression = (m.baseline - m.current) if invert else (m.current - m.baseline)
        checks.append(DiffCheck(name, metric_key, limit, regression, regression <= limit))

    _gate("max_stop_regression_ms", "bargein_stop_p95_ms", th.max_stop_regression_ms)
    _gate("max_gap_regression_ms", "turn_gap_p95_ms", th.max_gap_regression_ms)
    _gate("max_wer_regression", "wer", th.max_wer_regression)
    _gate("max_yield_drop", "yield_rate", th.max_yield_drop, invert=True)
    _gate("max_false_interruptions_delta", "false_interruptions", th.max_false_interruptions_delta)
    _gate("max_false_stops_delta", "false_stops", th.max_false_stops_delta)

    return DiffReport(
        baseline_path=str(baseline_path),
        current_path=str(current_path),
        baseline_run=dict(baseline.get("run", {})),
        current_run=dict(current.get("run", {})),
        metrics=metrics,
        checks=checks,
    )


# --------------------------------------------------------------------------- formatting


def _fmt_val(val: float | None, unit: str) -> str:
    if val is None:
        return "n/a"
    if unit == "ms":
        return f"{val:.0f} ms"
    if unit == "%":
        return f"{val * 100:.1f}%"
    return f"{int(round(val))}"


def _fmt_delta(m: MetricDelta) -> str:
    if m.delta is None:
        return "n/a"
    sign = "+" if m.delta > 1e-9 else ""
    if m.unit == "ms":
        return f"{sign}{m.delta:.0f} ms"
    if m.unit == "%":
        return f"{sign}{m.delta * 100:.1f} pp"
    return f"{sign}{int(round(m.delta))}"


def _fmt_status(status: str) -> str:
    return {
        "improved": "improved",
        "regressed": "REGRESSED",
        "unchanged": "same",
        "n/a": "n/a",
    }.get(status, status)


def render_diff_terminal(diff: DiffReport) -> str:
    """Render an aligned plain-text table suitable for terminals and CI logs."""
    lines: list[str] = []
    b_sc = diff.baseline_run.get("scenario", "?")
    c_sc = diff.current_run.get("scenario", "?")
    lines.append(f"baseline: {diff.baseline_path} ({b_sc}, id={diff.baseline_run.get('id', '?')})")
    lines.append(f"current:  {diff.current_path} ({c_sc}, id={diff.current_run.get('id', '?')})")
    lines.append("")

    rows = [
        (
            m.label,
            _fmt_val(m.baseline, m.unit),
            _fmt_val(m.current, m.unit),
            _fmt_delta(m),
            _fmt_status(m.status),
        )
        for m in diff.metrics
    ]
    headers = ("Metric", "Baseline", "Current", "Delta", "Status")
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]

    def _row(cols: tuple[str, ...]) -> str:
        parts = [cols[0].ljust(widths[0])]
        for i in range(1, len(cols) - 1):
            parts.append(cols[i].rjust(widths[i]))
        parts.append(cols[-1].ljust(widths[-1]))
        return "  ".join(parts)

    lines.append(_row(headers))
    lines.append("  ".join("-" * w for w in widths))
    for r in rows:
        lines.append(_row(r))

    if diff.checks:
        lines.append("")
        for c in diff.checks:
            actual = "n/a" if c.actual_delta is None else f"{c.actual_delta:+g}"
            extra = f" ({c.reason})" if c.reason else ""
            lines.append(
                f"check {c.name}: {'pass' if c.passed else 'FAIL'} "
                f"(max {c.limit:g}, actual {actual}){extra}"
            )
    return "\n".join(lines)


def render_diff_markdown(diff: DiffReport) -> str:
    """Render a GitHub-flavored Markdown regression diff (e.g. for PR comments)."""
    lines: list[str] = []
    add = lines.append
    verdict = ("PASS" if diff.passed else "FAIL") if diff.checks else "no limits set"
    add(f"# qsv regression diff ({verdict})")
    add("")
    add(f"- **Baseline:** `{diff.baseline_path}` (scenario `{diff.baseline_run.get('scenario', '?')}`, "
        f"run `{diff.baseline_run.get('id', '?')}`)")
    add(f"- **Current:** `{diff.current_path}` (scenario `{diff.current_run.get('scenario', '?')}`, "
        f"run `{diff.current_run.get('id', '?')}`)")
    add("")
    add("| Metric | Baseline | Current | Delta | Status |")
    add("| --- | ---: | ---: | ---: | --- |")
    for m in diff.metrics:
        add(
            f"| {m.label} | {_fmt_val(m.baseline, m.unit)} | {_fmt_val(m.current, m.unit)} "
            f"| {_fmt_delta(m)} | {_fmt_status(m.status)} |"
        )
    if diff.checks:
        add("")
        add("## Regression checks")
        add("")
        add("| Check | Max regression | Actual delta | Result |")
        add("| --- | ---: | ---: | --- |")
        for c in diff.checks:
            actual = "n/a" if c.actual_delta is None else f"{c.actual_delta:+g}"
            res = "pass" if c.passed else ("FAIL" + (f" ({c.reason})" if c.reason else ""))
            add(f"| `{c.name}` | {c.limit:g} | {actual} | {res} |")
    add("")
    return "\n".join(lines)
