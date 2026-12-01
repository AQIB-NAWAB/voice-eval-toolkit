from __future__ import annotations

import re

from conftest import SCENARIOS, run
from qsv.cli import main
from qsv.html_report import render_html
from qsv.impair import ImpairmentConfig
from qsv.load import LoadConfig, evaluate_assertions, run_load, summarize
from qsv.report import build_report, write_reports
from qsv.scenario import load_scenario, parse_scenario
from qsv.transports.loopback import LoopbackTransport


def test_write_reports_emits_self_contained_html_with_svgs(tmp_path):
    sc = load_scenario(SCENARIOS / "barge_in.yaml")
    res = run(
        run_load(
            sc,
            LoopbackTransport,
            LoadConfig(
                callers=3,
                agent_options={"jitter_ms": "120", "stop_jitter_ms": "40"},
                impairments=ImpairmentConfig(mulaw=True, packet_loss_pct=2.0),
            ),
            run_id="html-test",
        )
    )
    checks = evaluate_assertions(sc.assertions, summarize(res.results))
    report = build_report(
        res, mode="load", transport="loopback", run_id="html-test", assertion_results=checks
    )
    jp, mp = write_reports(report, tmp_path / "out")
    hp = tmp_path / "out" / "report.html"
    assert jp.exists() and mp.exists() and hp.exists()

    html_doc = hp.read_text(encoding="utf-8")
    assert html_doc.startswith("<!doctype html>")
    # Zero external CDN links or scripts
    assert not re.search(r"<(script|link)[^>]+https?://", html_doc, re.IGNORECASE)
    # Dark theme + visual timeline SVG + histograms + call selector
    assert "#0d1117" in html_doc
    assert 'class="timeline-svg"' in html_doc
    assert 'class="hist-svg"' in html_doc
    assert "Turn gap latency (ms)" in html_doc
    assert "Barge-in stop latency (ms)" in html_doc
    assert "Caller" in html_doc and "Agent" in html_doc
    assert "BI " in html_doc
    assert "Impaired: mu-law, loss 2%" in html_doc
    assert "html-test-001" in html_doc and "html-test-003" in html_doc
    assert "Assertions" in html_doc


def test_html_report_renders_backchannel_and_cutoff_markers():
    sc = parse_scenario(
        {
            "name": "bc-and-hesitation",
            "turns": [
                {
                    "say": "Tell me about the terms, um, for annual plans",
                    "duration_ms": 2600,
                    "hesitation": {"at_ms": 1100, "duration_ms": 800},
                },
                {"say": "mm-hm", "kind": "backchannel", "interrupt_after_ms": 500, "duration_ms": 320},
            ],
            "agent": {"endpointing_ms": 250, "response_delay_ms": 100, "response_ms": [4000]},
        }
    )
    res = run(run_load(sc, LoopbackTransport, LoadConfig(callers=1), run_id="bc-html"))
    rep = build_report(res, mode="bargein", transport="loopback", run_id="bc-html")
    doc = render_html(rep)
    assert "Backchannel False Stops" in doc
    assert "FALSE STOP" in doc
    assert "CUT-OFF" in doc


def test_html_report_handles_failed_calls_legacy_schema_and_xss_escaping():
    report = {
        "schema_version": 1,
        "tool": {"name": "qsv", "version": "0.1.0"},
        "run": {
            "id": "xss</script><img src=x>",
            "mode": "load",
            "transport": "loopback",
            "scenario": '<script>alert("x")</script>',
            "sample_rate_hz": 8000,
            "callers": 2,
            "concurrency": 2,
            "seed": 1,
            "started_utc": "2026-12-01T00:00:00+00:00",
            "wall_time_s": 0.1,
        },
        "summary": {
            "calls": 2,
            "calls_ok": 1,
            "calls_failed": 1,
            "success_rate": 0.5,
            "turns": 1,
            "turn_gap_ms": {"count": 1, "p50": 400, "p95": 400, "p99": 400, "max": 400},
            "bargein": {
                "interrupt_turns": 0,
                "interruptions_attempted": 0,
                "interruptions_yielded": 0,
                "yield_rate": None,
                "stop_latency_ms": {"count": 0, "p50": None, "p95": None, "p99": None, "max": None},
            },
            "false_interruptions": {"count": 0, "rate_per_turn": 0.0},
            "wer": {"corpus": None, "words": 0, "errors": 0},
        },
        "assertions": [],
        "calls": [
            {"call_id": "c-fail", "ok": False, "error": "connect failed: <boom>", "metrics": None},
            {
                "call_id": "c-ok",
                "ok": True,
                "error": None,
                # Legacy call without caller_spans/agent_spans
                "metrics": {
                    "duration_s": 5.0,
                    "caller_segments": 1,
                    "agent_segments": 1,
                    "total_overlap_ms": 0.0,
                    "wer": None,
                    "summary": {"turn_gap_ms": {"p50": 400}, "false_interruptions": 0},
                    "turns": [
                        {
                            "index": 0,
                            "caller_start_s": 0.5,
                            "caller_end_s": 1.5,
                            "agent_onset_s": 1.9,
                            "agent_end_s": 3.5,
                            "turn_gap_ms": 400.0,
                            "interrupt": False,
                            "false_interruption": False,
                            "overlap_ms": 0.0,
                        }
                    ],
                },
            },
        ],
    }
    doc = render_html(report)
    assert '<script>alert("x")</script>' not in doc
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in doc
    assert "connect failed: &lt;boom&gt;" in doc
    assert "No observations recorded" in doc  # empty stop latency histogram


def test_cli_outputs_report_html_path(tmp_path, capsys):
    code = main(["bargein", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert (tmp_path / "report.html").exists()
    assert "report.html" in out
