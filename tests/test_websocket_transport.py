from __future__ import annotations

import asyncio
import base64
import builtins
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT, run
from qsv.audio import synth_speech, to_int16
from qsv.cli import main
from qsv.load import LoadConfig, run_load, summarize
from qsv.scenario import parse_scenario
from qsv.session import run_call
from qsv.transports import CallContext, get_transport_factory
from qsv.transports.loopback import LoopbackConfig
from qsv.transports.websocket_transport import (
    LIVE_LAG_FRAMES,
    WebSocketConfig,
    WebSocketTransport,
)

# Make examples/ importable for reusing the mock WebSocket server in integration tests
if str(ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(ROOT / "examples"))

import websocket_mock_agent  # noqa: E402


def _ctx() -> CallContext:
    return CallContext(call_id="ws-1", scenario_name="s", sample_rate=8000, frame_ms=20)


# --------------------------------------------------------------------------- unit tests


def test_websocket_config_resolution_and_validation(monkeypatch):
    monkeypatch.delenv("QSV_WS_URL", raising=False)
    with pytest.raises(ValueError, match="QSV_WS_URL"):
        WebSocketConfig().resolved()
    with pytest.raises(ValueError, match="ws:// or wss://"):
        WebSocketConfig(url="http://localhost:8000").resolved()

    monkeypatch.setenv("QSV_WS_URL", "ws://127.0.0.1:9000/voice")
    cfg = WebSocketConfig(headers={"Authorization": "Bearer tok"}).resolved()
    assert cfg.url == "ws://127.0.0.1:9000/voice"
    assert cfg.headers == {"Authorization": "Bearer tok"}


def test_websocket_factory_and_missing_dependency_hint(monkeypatch):
    t = get_transport_factory("websocket", {"url": "ws://127.0.0.1:8765", "wait_for_ready": True})()
    assert isinstance(t, WebSocketTransport)

    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "websockets" or name.startswith("websockets."):
            raise ImportError("no websockets")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    t2 = WebSocketTransport(WebSocketConfig(url="ws://127.0.0.1:8765"))
    with pytest.raises(ImportError, match=r"voice-eval-toolkit\[websocket\]"):
        run(t2.connect(_ctx()))


def test_websocket_timeline_lag_and_control_frame_handling():
    t = WebSocketTransport()
    t._ctx = _ctx()
    t._frame_len = 160
    t._t0 = 1.0

    # Binary placement & live lag view
    t._place(np.ones(160, np.float32), 320)
    frames = [run(t.recv_frame()) for _ in range(LIVE_LAG_FRAMES + 3)]
    nonzero = [i for i, f in enumerate(frames) if f.any()]
    assert nonzero == [2 + LIVE_LAG_FRAMES]
    assert len(t.agent_recording()) == 480

    # Control frames: final transcript captured, interim ignored, error recorded, base64 audio ingested
    t._handle_control(json.dumps({"type": "transcript", "text": "partial", "final": False, "time_s": 0.5}))
    t._handle_control(json.dumps({"type": "transcript", "text": "hello world", "final": True, "time_s": 1.2}))
    t._handle_control(json.dumps({"type": "error", "message": "rate limited"}))
    t._handle_control("not valid json")
    pcm_b64 = base64.b64encode(to_int16(synth_speech(20, 8000, seed=1)).astype("<i2").tobytes()).decode()
    t._handle_control(json.dumps({"type": "audio", "data": pcm_b64, "sample_rate": 8000}))

    assert len(t.transcripts) == 1
    assert t.transcripts[0].text == "hello world" and t.transcripts[0].time_s == 1.2
    assert t.server_errors == ["rate limited"]
    assert len(t.agent_recording()) >= 640


# --------------------------------------------------------------------------- real async integration tests


def test_websocket_bargein_end_to_end_against_local_server():
    async def scenario_run():
        started: list[dict] = []
        headers_seen: list[str | None] = []

        def on_start(ctrl, ws):
            started.append(ctrl)
            headers_seen.append(ws.request.headers.get("X-Test-Token"))

        cfg = LoopbackConfig(
            endpointing_ms=200,
            response_delay_ms=100,
            response_ms=[3000.0],
            barge_in=True,
            barge_in_min_speech_ms=100,
            stop_latency_ms=60,
        )
        server, port = await websocket_mock_agent.start_server(
            "127.0.0.1",
            0,
            config=cfg,
            canned_transcripts=["book a room for tonight", "actually make it tomorrow"],
            on_start=on_start,
        )
        async with server:
            sc = parse_scenario(
                {
                    "name": "ws-bargein",
                    "initial_silence_ms": 100,
                    "end_silence_ms": 250,
                    "tail_ms": 250,
                    "response_timeout_ms": 2000,
                    "turns": [
                        {"say": "book a room for tonight", "duration_ms": 600},
                        {
                            "say": "actually make it tomorrow",
                            "duration_ms": 700,
                            "interrupt_after_ms": 400,
                        },
                    ],
                }
            )
            transport = WebSocketTransport(
                WebSocketConfig(
                    url=f"ws://127.0.0.1:{port}",
                    headers={"X-Test-Token": "secret-123"},
                    wait_for_ready=True,
                )
            )
            res = await run_call(sc, transport, call_id="ws-int-1", seed=1)
        return res, started, headers_seen

    res, started, headers_seen = run(scenario_run())
    assert res.ok, res.error
    assert len(started) == 1 and started[0]["call_id"] == "ws-int-1"
    assert started[0]["encoding"] == "pcm_s16le" and started[0]["sample_rate"] == 8000
    assert headers_seen == ["secret-123"]
    assert res.metrics is not None
    assert res.metrics.interruptions_attempted == 1
    assert res.metrics.interruptions_yielded == 1
    assert 60 <= res.metrics.stop_latencies_ms[0] <= 600
    assert res.metrics.wer == 0.0
    assert res.metrics.wer_words == 9


def test_websocket_echo_mode_roundtrips_pcm_audio():
    async def echo_run():
        server, port = await websocket_mock_agent.start_server("127.0.0.1", 0, echo=True)
        async with server:
            sc = parse_scenario(
                {
                    "name": "ws-echo",
                    "initial_silence_ms": 100,
                    "end_silence_ms": 200,
                    "tail_ms": 200,
                    "response_timeout_ms": 600,
                    "turns": [{"say": "testing one two", "duration_ms": 400}],
                }
            )
            transport = WebSocketTransport(WebSocketConfig(url=f"ws://127.0.0.1:{port}", wait_for_ready=True))
            return await run_call(sc, transport, call_id="ws-echo-1", keep_audio=True)

    res = run(echo_run())
    assert res.ok, res.error
    assert res.agent_audio is not None and res.agent_audio.any()
    assert res.metrics is not None and res.metrics.agent_segments >= 1


def test_websocket_concurrent_load_three_callers():
    async def load_run():
        cfg = LoopbackConfig(endpointing_ms=180, response_delay_ms=80, response_ms=[400.0])
        server, port = await websocket_mock_agent.start_server("127.0.0.1", 0, config=cfg)
        async with server:
            sc = parse_scenario(
                {
                    "name": "ws-load",
                    "initial_silence_ms": 80,
                    "end_silence_ms": 200,
                    "tail_ms": 150,
                    "response_timeout_ms": 1500,
                    "turns": [{"say": "hello", "duration_ms": 350}],
                }
            )
            factory = get_transport_factory("websocket", {"url": f"ws://127.0.0.1:{port}"})
            return await run_load(sc, factory, LoadConfig(callers=3, concurrency=3), run_id="wsl")

    res = run(load_run())
    s = summarize(res.results)
    assert s["calls_ok"] == 3 and s["calls_failed"] == 0
    assert s["turn_gap_ms"]["count"] == 3


def test_websocket_connection_failure_is_reported_not_raised():
    sc = parse_scenario({"name": "ws-fail", "turns": [{"say": "hi", "duration_ms": 300}]})
    transport = WebSocketTransport(WebSocketConfig(url="ws://127.0.0.1:1", connect_timeout_s=1.0))
    res = run(run_call(sc, transport, call_id="ws-bad"))
    assert not res.ok and res.error is not None and "connect failed" in res.error


def test_websocket_cli_end_to_end(tmp_path: Path):
    ready = threading.Event()
    stop_holder: dict[str, object] = {}

    def _serve() -> None:
        async def _runner() -> None:
            cfg = LoopbackConfig(
                endpointing_ms=180,
                response_delay_ms=80,
                response_ms=[2000.0],
                barge_in_min_speech_ms=100,
                stop_latency_ms=60,
            )
            server, port = await websocket_mock_agent.start_server("127.0.0.1", 0, config=cfg)
            stop_ev = asyncio.Event()
            stop_holder["port"] = port
            stop_holder["loop"] = asyncio.get_running_loop()
            stop_holder["stop"] = stop_ev
            ready.set()
            async with server:
                await stop_ev.wait()

        asyncio.run(_runner())

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)

    scenario_file = tmp_path / "ws_short.yaml"
    scenario_file.write_text(
        """
name: ws-cli-test
initial_silence_ms: 80
end_silence_ms: 200
tail_ms: 200
response_timeout_ms: 1500
turns:
  - say: "check my reservation"
    duration_ms: 450
  - say: "actually cancel it"
    duration_ms: 500
    interrupt_after_ms: 300
""",
        encoding="utf-8",
    )
    try:
        port = stop_holder["port"]
        code = main(
            [
                "bargein",
                "--transport",
                "websocket",
                "--ws-url",
                f"ws://127.0.0.1:{port}",
                "--ws-wait-ready",
                "--scenario",
                str(scenario_file),
                "--out",
                str(tmp_path / "out"),
                "--quiet",
            ]
        )
    finally:
        loop: asyncio.AbstractEventLoop = stop_holder["loop"]  # type: ignore[assignment]
        stop_ev: asyncio.Event = stop_holder["stop"]  # type: ignore[assignment]
        loop.call_soon_threadsafe(stop_ev.set)
        thread.join(timeout=5.0)

    assert code == 0
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert rep["run"]["transport"] == "websocket"
    assert rep["summary"]["calls_ok"] == 1
    assert rep["summary"]["bargein"]["interruptions_yielded"] == 1
