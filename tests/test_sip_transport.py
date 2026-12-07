from __future__ import annotations

import asyncio
import builtins
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from conftest import run
from qsv.cli import build_parser, main
from qsv.metrics import TranscriptEvent
from qsv.scenario import builtin_bargein_scenario
from qsv.session import run_call
from qsv.transports import CallContext, get_transport_factory
from qsv.transports.livekit_transport import LIVE_LAG_FRAMES, LiveKitConfig, LiveKitTransport
from qsv.transports.loopback import LoopbackTransport
from qsv.transports.sip import SipConfig, SipTransport


def _ctx(call_id: str = "call-1", sample_rate: int = 8000, frame_ms: int = 20) -> CallContext:
    return CallContext(call_id=call_id, scenario_name="sip-test", sample_rate=sample_rate, frame_ms=frame_ms)


def _valid_cfg(**overrides: Any) -> SipConfig:
    base: dict[str, Any] = {
        "uri": "+14155550199",
        "trunk_id": "ST_test123",
        "url": "wss://example.livekit.cloud",
        "api_key": "devkey",
        "api_secret": "s" * 32,
        "call_timeout_s": 15.0,
        "agent_join_timeout_s": 5.0,
    }
    base.update(overrides)
    return SipConfig(**base)


@dataclass
class _FakeTwirpError(Exception):
    code: str
    message: str
    metadata: dict[str, str] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.message


class _FakeSipService:
    def __init__(self, *, error: Exception | None = None, delay_s: float = 0.0, on_dial=None) -> None:
        self.error = error
        self.delay_s = delay_s
        self.on_dial = on_dial
        self.requests: list[Any] = []

    async def create_sip_participant(self, req: Any) -> Any:
        self.requests.append(req)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.on_dial is not None:
            self.on_dial(req)
        if self.error is not None:
            raise self.error

        class _Info:
            sip_call_id = "SCL_fake_001"
            participant_identity = req.participant_identity
            room_name = req.room_name

        return _Info()


class _FakeRoomService:
    def __init__(self) -> None:
        self.removed: list[Any] = []
        self.deleted: list[Any] = []

    async def remove_participant(self, req: Any) -> None:
        self.removed.append(req)

    async def delete_room(self, req: Any) -> None:
        self.deleted.append(req)


class _FakeLiveKitAPI:
    def __init__(
        self,
        *,
        sip_error: Exception | None = None,
        sip_delay_s: float = 0.0,
        on_dial=None,
    ) -> None:
        self.sip = _FakeSipService(error=sip_error, delay_s=sip_delay_s, on_dial=on_dial)
        self.room = _FakeRoomService()
        self.closed = False
        self.init_kwargs: dict[str, Any] = {}

    async def aclose(self) -> None:
        self.closed = True


class _FakeLiveKitTransport(LiveKitTransport):
    """In-memory LiveKitTransport stand-in that still uses real arrival-time timeline scoring."""

    def __init__(
        self,
        config: LiveKitConfig,
        *,
        backend: LoopbackTransport | None = None,
        track_timeout: bool = False,
        events: list[str] | None = None,
    ) -> None:
        super().__init__(config)
        self.sent_frames: list[np.ndarray] = []
        self.closed = False
        self._backend = backend
        self._track_timeout = track_timeout
        self._events = events if events is not None else []

    async def _join_and_publish(self, ctx: CallContext) -> LiveKitConfig:
        cfg = self._cfg.resolved()
        self._ctx = ctx
        self._frame_len = int(ctx.sample_rate * ctx.frame_ms / 1000)
        self.live_lag_ms = LIVE_LAG_FRAMES * ctx.frame_ms
        self.room_name = f"{cfg.room_prefix}-{ctx.call_id}"
        if self._backend is not None:
            await self._backend.connect(ctx)
        self._events.append("join_and_publish")
        return cfg

    async def _wait_for_agent_track(self, timeout_s: float, *, agent_name: str | None = None) -> None:
        self._events.append("wait_for_agent_track")
        if self._track_timeout:
            await self.close()
            raise TimeoutError(f"no agent audio track in {self.room_name}")
        self._t0 = 1.0

    async def send_frame(self, frame: np.ndarray) -> None:
        self.sent_frames.append(frame.copy())
        if self._backend is not None:
            await self._backend.send_frame(frame)
            reply = await self._backend.recv_frame()
            self._place(reply, self._cursor)

    async def close(self) -> None:
        self.closed = True
        if self._backend is not None:
            await self._backend.close()
        self._events.append("lk_close")


# --------------------------------------------------------------------------- config & validation


def test_sip_config_reads_env_and_normalizes_targets(monkeypatch):
    monkeypatch.setenv("LIVEKIT_URL", "wss://proj.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "lk-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "s" * 32)
    monkeypatch.setenv("LIVEKIT_SIP_TRUNK_ID", "ST_env_trunk")
    monkeypatch.setenv("QSV_SIP_URI", "tel:+14155550199")

    cfg = SipConfig().resolved()
    assert cfg.uri == "+14155550199"
    assert cfg.trunk_id == "ST_env_trunk"
    assert cfg.url == "wss://proj.livekit.cloud"
    assert cfg.api_key == "lk-key"

    sip_uri_cfg = SipConfig(uri="  sip:agent@vapi.example.com  ").resolved()
    assert sip_uri_cfg.uri == "sip:agent@vapi.example.com"


def test_sip_config_missing_fields_raise_actionable_errors(monkeypatch):
    for var in (
        "LIVEKIT_URL",
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
        "LIVEKIT_SIP_TRUNK_ID",
        "QSV_SIP_URI",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError, match="--sip-uri"):
        SipConfig().resolved()

    with pytest.raises(ValueError) as exc_info:
        SipConfig(uri="+14155550199").resolved()
    msg = str(exc_info.value)
    for var in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_SIP_TRUNK_ID"):
        assert var in msg

    with pytest.raises(ValueError, match="call_timeout_s"):
        _valid_cfg(call_timeout_s=0).resolved()


def test_sip_sdk_missing_gives_install_hint(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "livekit" or name.startswith("livekit."):
            raise ImportError("no livekit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    t = SipTransport(_valid_cfg())
    with pytest.raises(ImportError, match=r"voice-eval-toolkit\[livekit\]"):
        run(t.connect(_ctx()))


def test_sip_not_connected_raises_on_audio_and_close_is_safe():
    t = SipTransport(_valid_cfg())
    with pytest.raises(RuntimeError, match="not connected"):
        run(t.send_frame(np.zeros(160, dtype=np.float32)))
    with pytest.raises(RuntimeError, match="not connected"):
        run(t.recv_frame())
    assert t.agent_recording() is None
    run(t.close())
    run(t.close())


# --------------------------------------------------------------------------- dial, round-trip & teardown


def test_sip_connect_dials_livekit_trunk_bridges_audio_and_hangs_up_cleanly():
    pytest.importorskip("livekit.api")
    events: list[str] = []
    fake_api = _FakeLiveKitAPI(on_dial=lambda req: events.append(f"dial:{req.sip_call_to}"))
    created_lk: list[_FakeLiveKitTransport] = []

    def api_factory(**kwargs):
        fake_api.init_kwargs = kwargs
        return fake_api

    def lk_factory(lk_cfg: LiveKitConfig) -> _FakeLiveKitTransport:
        lk = _FakeLiveKitTransport(lk_cfg, events=events)
        created_lk.append(lk)
        return lk

    t = SipTransport(
        _valid_cfg(uri="+14155550199", trunk_id="ST_out_42", call_timeout_s=25.0),
        api_factory=api_factory,
        livekit_factory=lk_factory,
    )
    run(t.connect(_ctx("c42")))

    # Joins room before dialing so callee greeting audio is never missed.
    assert events == ["join_and_publish", "dial:+14155550199", "wait_for_agent_track"]
    assert t.room_name == "qsv-sip-c42"
    assert t.sip_participant_identity == "qsv-sip-callee-c42"
    assert t.sip_call_id == "SCL_fake_001"
    assert t.live_lag_ms == LIVE_LAG_FRAMES * 20

    assert len(fake_api.sip.requests) == 1
    req = fake_api.sip.requests[0]
    assert req.sip_trunk_id == "ST_out_42"
    assert req.sip_call_to == "+14155550199"
    assert req.room_name == "qsv-sip-c42"
    assert req.participant_identity == "qsv-sip-callee-c42"
    assert req.wait_until_answered is True
    assert req.ringing_timeout.seconds == 25

    # Audio round-trip + arrival-time recording + shared transcripts list.
    lk = created_lk[0]
    tx = np.full(160, 0.25, dtype=np.float32)
    run(t.send_frame(tx))
    assert len(lk.sent_frames) == 1 and np.allclose(lk.sent_frames[0], tx)

    lk._place(np.full(160, 0.5, dtype=np.float32), 0)
    frames = [run(t.recv_frame()) for _ in range(LIVE_LAG_FRAMES + 1)]
    assert np.allclose(frames[-1], 0.5)
    rec = t.agent_recording()
    assert rec is not None and len(rec) == 160 and np.allclose(rec, 0.5)

    lk.transcripts.append(TranscriptEvent(time_s=0.4, text="hello there"))
    assert len(t.transcripts) == 1 and t.transcripts[0].text == "hello there"

    # Clean teardown removes SIP participant, deletes room, closes API & LiveKit room.
    run(t.close())
    assert lk.closed is True
    assert fake_api.closed is True
    assert len(fake_api.room.removed) == 1
    assert fake_api.room.removed[0].room == "qsv-sip-c42"
    assert fake_api.room.removed[0].identity == "qsv-sip-callee-c42"
    assert len(fake_api.room.deleted) == 1
    assert fake_api.room.deleted[0].room == "qsv-sip-c42"

    # Second close() is a no-op (idempotent).
    run(t.close())
    assert len(fake_api.room.removed) == 1
    assert len(fake_api.room.deleted) == 1


def test_sip_end_to_end_bargein_call_with_mocked_livekit():
    pytest.importorskip("livekit.api")
    sc = builtin_bargein_scenario([600])
    fake_api = _FakeLiveKitAPI()

    def lk_factory(lk_cfg: LiveKitConfig) -> _FakeLiveKitTransport:
        return _FakeLiveKitTransport(lk_cfg, backend=LoopbackTransport())

    transport = SipTransport(
        _valid_cfg(),
        api_factory=lambda **_: fake_api,
        livekit_factory=lk_factory,
    )
    res = run(run_call(sc, transport, call_id="sip-e2e-1", realtime=False))
    assert res.ok, res.error
    assert res.metrics is not None
    assert len(res.metrics.turns) == 2
    assert res.metrics.interruptions_attempted == 1
    assert res.metrics.interruptions_yielded == 1
    assert len(res.metrics.stop_latencies_ms) == 1
    assert fake_api.closed is True
    assert len(fake_api.room.removed) == 1
    assert len(fake_api.room.deleted) == 1


# --------------------------------------------------------------------------- error handling


def test_sip_answer_timeout_cleans_up_room():
    pytest.importorskip("livekit.api")
    fake_api = _FakeLiveKitAPI(
        sip_error=_FakeTwirpError("deadline_exceeded", "ringing timeout", {"sip_status_code": "408"})
    )
    created_lk: list[_FakeLiveKitTransport] = []

    t = SipTransport(
        _valid_cfg(call_timeout_s=10.0),
        api_factory=lambda **_: fake_api,
        livekit_factory=lambda cfg: (lk := _FakeLiveKitTransport(cfg), created_lk.append(lk))[0],
    )
    with pytest.raises(TimeoutError, match="timed out waiting for answer"):
        run(t.connect(_ctx("timeout-1")))

    assert created_lk[0].closed is True
    assert fake_api.closed is True
    assert len(fake_api.room.deleted) == 1
    assert len(fake_api.room.removed) == 0  # never answered, only delete room


def test_sip_local_wait_for_timeout_raises_timeout_and_cleans_up():
    pytest.importorskip("livekit.api")
    fake_api = _FakeLiveKitAPI(sip_error=asyncio.TimeoutError())

    t = SipTransport(
        _valid_cfg(call_timeout_s=5.0),
        api_factory=lambda **_: fake_api,
        livekit_factory=lambda cfg: _FakeLiveKitTransport(cfg),
    )
    with pytest.raises(TimeoutError, match="not answered within 5s"):
        run(t.connect(_ctx("timeout-2")))
    assert fake_api.closed is True
    assert len(fake_api.room.deleted) == 1


@pytest.mark.parametrize(
    ("err", "expected_type", "pattern"),
    [
        (
            _FakeTwirpError(
                "failed_precondition", "busy", {"sip_status_code": "486", "sip_status": "Busy Here"}
            ),
            ConnectionRefusedError,
            "busy.*486",
        ),
        (
            _FakeTwirpError(
                "permission_denied", "declined", {"sip_status_code": "603", "sip_status": "Decline"}
            ),
            ConnectionRefusedError,
            "rejected.*603",
        ),
        (
            _FakeTwirpError(
                "not_found", "no route", {"sip_status_code": "404", "sip_status": "Not Found"}
            ),
            ConnectionError,
            "unreachable.*404",
        ),
        (
            _FakeTwirpError(
                "unauthenticated", "bad auth", {"sip_status_code": "401", "sip_status": "Unauthorized"}
            ),
            PermissionError,
            "authentication failed.*401",
        ),
        (
            _FakeTwirpError("not_found", "trunk missing"),
            ValueError,
            "LIVEKIT_SIP_TRUNK_ID",
        ),
        (
            _FakeTwirpError("unauthenticated", "invalid token"),
            PermissionError,
            "LIVEKIT_API_KEY",
        ),
    ],
)
def test_sip_dial_errors_are_actionable_and_tear_down(err, expected_type, pattern):
    pytest.importorskip("livekit.api")
    fake_api = _FakeLiveKitAPI(sip_error=err)

    t = SipTransport(
        _valid_cfg(),
        api_factory=lambda **_: fake_api,
        livekit_factory=lambda cfg: _FakeLiveKitTransport(cfg),
    )
    with pytest.raises(expected_type, match=pattern):
        run(t.connect(_ctx("err-1")))
    assert fake_api.closed is True
    assert len(fake_api.room.deleted) == 1


def test_sip_answered_but_no_audio_track_hangs_up_callee():
    pytest.importorskip("livekit.api")
    fake_api = _FakeLiveKitAPI()

    t = SipTransport(
        _valid_cfg(agent_join_timeout_s=2.0),
        api_factory=lambda **_: fake_api,
        livekit_factory=lambda cfg: _FakeLiveKitTransport(cfg, track_timeout=True),
    )
    with pytest.raises(TimeoutError, match="answered, but no remote audio track"):
        run(t.connect(_ctx("no-audio")))
    # Because the SIP leg answered before track timeout, we must remove the SIP participant too!
    assert len(fake_api.room.removed) == 1
    assert len(fake_api.room.deleted) == 1
    assert fake_api.closed is True


# --------------------------------------------------------------------------- CLI wiring


def test_cli_parses_sip_flags_and_factory_passes_them():
    parser = build_parser()
    args = parser.parse_args(
        [
            "bargein",
            "--transport",
            "sip",
            "--sip-uri",
            "+14155550199",
            "--sip-trunk-id",
            "ST_cli_1",
            "--sip-call-timeout-s",
            "45",
        ]
    )
    assert args.sip_uri == "+14155550199"
    assert args.sip_trunk_id == "ST_cli_1"
    assert args.sip_call_timeout_s == 45.0

    t = get_transport_factory(
        "sip",
        {
            "uri": args.sip_uri,
            "trunk_id": args.sip_trunk_id,
            "call_timeout_s": args.sip_call_timeout_s,
        },
    )()
    assert isinstance(t, SipTransport)
    assert t.config.uri == "+14155550199"
    assert t.config.trunk_id == "ST_cli_1"
    assert t.config.call_timeout_s == 45.0


def test_cli_sip_without_credentials_fails_cleanly(monkeypatch, tmp_path):
    pytest.importorskip("livekit.api")
    for var in (
        "LIVEKIT_URL",
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
        "LIVEKIT_SIP_TRUNK_ID",
        "QSV_SIP_URI",
    ):
        monkeypatch.delenv(var, raising=False)

    code = main(
        [
            "bargein",
            "--transport",
            "sip",
            "--sip-uri",
            "+14155550199",
            "--out",
            str(tmp_path),
            "--quiet",
        ]
    )
    assert code == 1
    data = json.loads((tmp_path / "report.json").read_text())
    assert "LIVEKIT_SIP_TRUNK_ID" in data["summary"]["errors"][0]
