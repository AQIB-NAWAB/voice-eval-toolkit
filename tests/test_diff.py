from __future__ import annotations

import json
from pathlib import Path

import pytest

from qsv.cli import main
from qsv.diff import (
    DiffThresholds,
    compare_reports,
    load_report,
    render_diff_markdown,
    render_diff_terminal,
)


def _make_report(
    *,
    run_id: str = "r1",
    gap_p50: float | None = 500.0,
    gap_p95: float | None = 700.0,
    stop_p50: float | None = 180.0,
    stop_p95: float | None = 220.0,
    yield_rate: float | None = 1.0,
    false_int: int = 0,
    false_stops: int = 0,
    bc_rate: float | None = 0.0,
    wer: float | None = 0.05,
    success_rate: float = 1.0,
) -> dict:
    return {
        "schema_version": 1,
        "run": {"id": run_id, "scenario": "barge-in", "transport": "loopback", "callers": 5},
        "summary": {
            "calls": 5,
            "calls_ok": 5,
            "calls_failed": 0,
            "success_rate": success_rate,
            "turn_gap_ms": {"count": 10, "p50": gap_p50, "p95": gap_p95},
            "bargein": {
                "yield_rate": yield_rate,
                "stop_latency_ms": {"count": 5, "p50": stop_p50, "p95": stop_p95},
            },
            "false_interruptions": {"count": false_int},
            "backchannel": {
                "turns": 5 if bc_rate is not None else 0,
                "attempted": 5 if bc_rate is not None else 0,
                "false_stops": false_stops,
                "backchannel_false_stop_rate": bc_rate,
            },
            "wer": {"corpus": wer, "words": 50 if wer is not None else 0},
        },
    }


def test_compare_reports_detects_improvements_and_regressions():
    base = _make_report(run_id="base", gap_p95=700, stop_p95=200, yield_rate=1.0, wer=0.05, false_stops=0)
    cur = _make_report(run_id="cur", gap_p95=620, stop_p95=310, yield_rate=0.8, wer=0.09, false_stops=2)

    diff = compare_reports(
        base,
        cur,
        thresholds=DiffThresholds(
            max_stop_regression_ms=50.0,
            max_gap_regression_ms=50.0,
            max_wer_regression=0.02,
            max_yield_drop=0.1,
            max_false_stops_delta=1,
        ),
    )
    assert not diff.passed
    assert diff.metric("turn_gap_p95_ms").status == "improved"
    assert diff.metric("bargein_stop_p95_ms").status == "regressed"
    assert diff.metric("bargein_stop_p95_ms").delta == pytest.approx(110.0)
    assert diff.metric("yield_rate").status == "regressed"
    assert diff.metric("wer").status == "regressed"
    assert diff.metric("false_stops").status == "regressed"

    by_check = {c.name: c.passed for c in diff.checks}
    assert by_check == {
        "max_stop_regression_ms": False,
        "max_gap_regression_ms": True,
        "max_wer_regression": False,
        "max_yield_drop": False,
        "max_false_stops_delta": False,
    }


def test_missing_current_metric_fails_regression_gate():
    base = _make_report(stop_p95=200.0)
    cur = _make_report(stop_p95=None)
    diff = compare_reports(base, cur, thresholds=DiffThresholds(max_stop_regression_ms=50.0))
    assert not diff.passed
    assert diff.checks[0].passed is False
    assert "missing in current" in diff.checks[0].reason


def test_legacy_report_without_backchannel_block_diffs_cleanly():
    base = _make_report(bc_rate=None)
    cur = _make_report(bc_rate=None)
    del base["summary"]["backchannel"]
    del cur["summary"]["backchannel"]
    diff = compare_reports(base, cur)
    assert diff.passed
    assert diff.metric("false_stops").delta == 0.0
    assert diff.metric("backchannel_false_stop_rate") is None


def test_render_terminal_and_markdown_outputs():
    base = _make_report(run_id="b1", stop_p95=180.0, wer=0.04)
    cur = _make_report(run_id="c1", stop_p95=260.0, wer=0.06)
    diff = compare_reports(base, cur, thresholds=DiffThresholds(max_stop_regression_ms=50.0))

    term = render_diff_terminal(diff)
    assert "Barge-in stop p95" in term
    assert "REGRESSED" in term
    assert "check max_stop_regression_ms: FAIL" in term

    md = render_diff_markdown(diff)
    assert "# qsv regression diff (FAIL)" in md
    assert "| Barge-in stop p95 |" in md
    assert "## Regression checks" in md
    assert "`max_stop_regression_ms`" in md


def test_load_report_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="cannot read"):
        load_report(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_report(bad)
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"foo": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid qsv report"):
        load_report(wrong)


def test_cli_diff_end_to_end_from_real_bargein_runs(tmp_path: Path, capsys):
    fast_dir = tmp_path / "fast"
    slow_dir = tmp_path / "slow"
    assert main(["bargein", "--agent-opt", "stop_latency_ms=60", "--out", str(fast_dir), "--quiet"]) == 0
    assert main(["bargein", "--agent-opt", "stop_latency_ms=320", "--out", str(slow_dir), "--quiet"]) == 0

    base_json = str(fast_dir / "report.json")
    cur_json = str(slow_dir / "report.json")

    # Fails strict stop regression gate
    code_fail = main(["diff", base_json, cur_json, "--max-stop-regression-ms", "100"])
    out_fail = capsys.readouterr().out
    assert code_fail == 1
    assert "Barge-in stop p95" in out_fail
    assert "FAIL" in out_fail

    # Passes generous gate and writes Markdown + JSON outputs
    md_out = tmp_path / "diff.md"
    code_md = main(
        [
            "diff",
            base_json,
            cur_json,
            "--max-stop-regression-ms",
            "400",
            "--markdown",
            "--out",
            str(md_out),
        ]
    )
    out_md = capsys.readouterr().out
    assert code_md == 0
    assert "# qsv regression diff (PASS)" in out_md
    assert md_out.read_text() == out_md

    code_json = main(["diff", base_json, cur_json, "--format", "json"])
    parsed = json.loads(capsys.readouterr().out)
    assert code_json == 0
    assert parsed["passed"] is True
    assert any(m["key"] == "bargein_stop_p95_ms" and m["delta"] > 150 for m in parsed["metrics"])

    # Missing file returns exit code 2 (usage error)
    assert main(["diff", str(tmp_path / "nope.json"), cur_json]) == 2
    capsys.readouterr()


def test_markdown_title_says_no_limits_when_no_thresholds():
    base = _make_report(run_id="b1", stop_p95=180.0)
    cur = _make_report(run_id="c1", stop_p95=400.0)
    md = render_diff_markdown(compare_reports(base, cur))
    assert "# qsv regression diff (no limits set)" in md
    assert "REGRESSED" in md
