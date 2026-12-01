from __future__ import annotations

import json

import pytest

from conftest import SR, run, timeline
from qsv.caller import CallerSession
from qsv.cli import main
from qsv.load import LoadConfig, evaluate_assertions, run_load, summarize
from qsv.metrics import AnalysisConfig, TurnPlan, analyze_call
from qsv.report import build_report, render_markdown
from qsv.scenario import Assertions, ScenarioError, parse_scenario
from qsv.session import run_call
from qsv.transports.loopback import LoopbackTransport


def test_scenario_parses_backchannel_turn_and_validates_kind():
    sc = parse_scenario(
        {
            "name": "bc",
            "turns": [
                {"say": "Tell me about the plan", "duration_ms": 1500},
                {"say": "mm-hm", "kind": "backchannel", "duration_ms": 350},
                {"say": "yeah", "kind": "backchannel", "interrupt_after_ms": 900, "duration_ms": 300},
            ],
            "assertions": {"max_false_stops": 0},
        }
    )
    assert sc.turns[0].kind == "speech"
    assert sc.turns[1].kind == "backchannel" and sc.turns[1].interrupt_after_ms == 500
    assert sc.turns[1].reference_text is None  # backchannels don't auto-score WER
    assert sc.turns[2].interrupt_after_ms == 900
    assert sc.assertions.max_false_stops == 0

    with pytest.raises(ScenarioError, match="kind"):
        parse_scenario({"name": "bad", "turns": [{"say": "hi", "kind": "whisper"}]})


def test_caller_timeline_schedules_backchannel_without_marking_bargein():
    sc = parse_scenario(
        {
            "name": "bc-caller",
            "end_silence_ms": 200,
            "turns": [
                {"say": "question", "duration_ms": 600},
                {"say": "mm-hm", "kind": "backchannel", "interrupt_after_ms": 600, "duration_ms": 300},
                {"say": "thanks", "duration_ms": 500, "pause_ms": 200},
            ],
        }
    )
    session = CallerSession(sc)
    # Agent speaks continuously from 2.0 s (tick 100) to 5.0 s (tick 250)
    while not session.done and session.tick < 2000:
        session.next_frame(100 <= session.tick < 250)
    assert len(session.plans) == 3
    bc_plan = session.plans[1]
    assert bc_plan.kind == "backchannel"
    assert bc_plan.interrupt is False
    assert bc_plan.start_s == pytest.approx(2.6, abs=0.04)
    # Polite third turn waits until the agent finishes at 5.0 s + end_silence + pause
    assert session.plans[2].start_s >= 5.0 + 0.2 + 0.2 - 0.06


def test_metrics_scores_false_stop_vs_clean_backchannel():
    # Case 1: Agent keeps talking through the backchannel (3.5..8.0) -> 0 false stops
    caller = timeline(12.0, [(1.0, 2.5), (4.5, 4.85)])
    agent_good = timeline(12.0, [(3.5, 8.0)])
    plans = [
        TurnPlan(0, 1.0, 2.5),
        TurnPlan(1, 4.5, 4.85, interrupt=False, kind="backchannel"),
    ]
    m_good = analyze_call(caller, agent_good, SR, plans)
    assert m_good.backchannels_attempted == 1
    assert m_good.false_stops == 0
    assert m_good.backchannel_false_stop_rate == 0.0
    assert m_good.interruptions_attempted == 0
    assert m_good.turns[1].backchannel is not None
    assert m_good.turns[1].backchannel.agent_was_speaking is True
    assert m_good.turns[1].backchannel.false_stop is False
    assert m_good.turns[1].turn_gap_ms is None
    assert m_good.turns[1].false_interruption is False

    # Case 2: Agent mistakenly stops at 4.75 (250 ms after backchannel onset) -> 1 false stop
    agent_bad = timeline(12.0, [(3.5, 4.75)])
    m_bad = analyze_call(caller, agent_bad, SR, plans)
    assert m_bad.backchannels_attempted == 1
    assert m_bad.false_stops == 1
    assert m_bad.backchannel_false_stop_rate == 1.0
    assert m_bad.turns[1].backchannel.false_stop is True
    assert m_bad.turns[1].backchannel.stop_latency_ms == pytest.approx(250, abs=45)

    # Case 3: Agent stops 150 ms AFTER short backchannel ended (within stop window) -> still a false stop
    agent_delayed = timeline(12.0, [(3.5, 5.0)])
    m_delayed = analyze_call(
        caller, agent_delayed, SR, plans, config=AnalysisConfig(backchannel_stop_window_ms=800.0)
    )
    assert m_delayed.false_stops == 1


def test_backchannel_when_agent_silent_is_not_scored_as_attempted():
    caller = timeline(10.0, [(1.0, 2.0), (6.0, 6.35)])
    agent = timeline(10.0, [(2.8, 4.0)])
    plans = [
        TurnPlan(0, 1.0, 2.0),
        TurnPlan(1, 6.0, 6.35, kind="backchannel"),
    ]
    m = analyze_call(caller, agent, SR, plans)
    assert m.backchannels_attempted == 0
    assert m.false_stops == 0
    assert m.backchannel_false_stop_rate is None


def test_loopback_naive_vs_backchannel_aware_agent():
    sc = parse_scenario(
        {
            "name": "bc-eval",
            "turns": [
                {"say": "Walk me through the coverage limits", "duration_ms": 1800},
                {"say": "mm-hm", "kind": "backchannel", "interrupt_after_ms": 800, "duration_ms": 340},
                {
                    "say": "Wait, hold on, change it to monthly",
                    "interrupt_after_ms": 800,
                    "duration_ms": 1800,
                },
            ],
            "agent": {"response_ms": [5000], "barge_in_min_speech_ms": 120, "stop_latency_ms": 80},
        }
    )

    naive = run(run_call(sc, LoopbackTransport(), call_id="naive", seed=1))
    assert naive.ok
    assert naive.metrics.backchannels_attempted == 1
    assert naive.metrics.false_stops == 1
    assert naive.metrics.backchannel_false_stop_rate == 1.0

    # Backchannel-aware mock ignores "mm-hm" (0 false stops) AND still yields to the real barge-in
    smart = run(
        run_call(
            sc,
            LoopbackTransport(),
            call_id="smart",
            seed=1,
            agent_options={"ignore_backchannels": True},
        )
    )
    assert smart.ok
    assert smart.metrics.backchannels_attempted == 1
    assert smart.metrics.false_stops == 0
    assert smart.metrics.backchannel_false_stop_rate == 0.0
    assert smart.metrics.interruptions_attempted == 1
    assert smart.metrics.interruptions_yielded == 1

    # Higher barge-in min-speech threshold (500 ms) also prevents stopping on 340 ms backchannel
    thresholded = run(
        run_call(
            sc,
            LoopbackTransport(),
            call_id="thresh",
            seed=1,
            agent_options={"barge_in_min_speech_ms": 500},
        )
    )
    assert thresholded.ok
    assert thresholded.metrics.false_stops == 0
    assert thresholded.metrics.interruptions_yielded == 1


def test_load_summary_report_and_cli_max_false_stops_assertion(tmp_path, capsys):
    yaml_path = tmp_path / "bc.yaml"
    yaml_path.write_text(
        """
name: bc-cli
turns:
  - say: "Please explain the onboarding steps"
    duration_ms: 1600
  - say: "mm-hm"
    kind: backchannel
    interrupt_after_ms: 700
    duration_ms: 320
  - say: "Got it, thank you"
    duration_ms: 1000
agent:
  response_ms: [4500]
  barge_in_min_speech_ms: 120
  stop_latency_ms: 80
""",
        encoding="utf-8",
    )

    # Naive agent triggers a false stop -> --max-false-stops 0 fails with exit code 1
    fail_dir = tmp_path / "fail"
    code_fail = main(
        ["bargein", "--scenario", str(yaml_path), "--max-false-stops", "0", "--out", str(fail_dir)]
    )
    out_fail = capsys.readouterr().out
    assert code_fail == 1
    assert "false stops:" in out_fail
    rep_fail = json.loads((fail_dir / "report.json").read_text())
    assert rep_fail["summary"]["backchannel"]["false_stops"] == 1
    assert rep_fail["summary"]["backchannel"]["backchannel_false_stop_rate"] == 1.0
    assert "## Backchannels" in (fail_dir / "report.md").read_text()

    # Backchannel-aware agent passes --max-false-stops 0 with exit code 0
    pass_dir = tmp_path / "pass"
    code_pass = main(
        [
            "bargein",
            "--scenario",
            str(yaml_path),
            "--agent-opt",
            "ignore_backchannels=true",
            "--max-false-stops",
            "0",
            "--out",
            str(pass_dir),
            "--quiet",
        ]
    )
    assert code_pass == 0
    rep_pass = json.loads((pass_dir / "report.json").read_text())
    assert rep_pass["summary"]["backchannel"]["false_stops"] == 0

    # Verify load summary + evaluate_assertions directly
    sc = parse_scenario(
        {
            "name": "bc-load",
            "turns": [
                {"say": "Explain policy", "duration_ms": 1400},
                {"say": "uh-huh", "kind": "backchannel", "interrupt_after_ms": 600, "duration_ms": 300},
            ],
            "agent": {"response_ms": [4000]},
        }
    )
    res = run(run_load(sc, LoopbackTransport, LoadConfig(callers=3)))
    s = summarize(res.results)
    assert s["backchannel"]["turns"] == 3
    assert s["backchannel"]["false_stops"] == 3
    checks = evaluate_assertions(Assertions(max_false_stops=1), s)
    assert len(checks) == 1 and checks[0].passed is False
    md = render_markdown(build_report(res, mode="load", transport="loopback", run_id="bc"))
    assert "False stops" in md
