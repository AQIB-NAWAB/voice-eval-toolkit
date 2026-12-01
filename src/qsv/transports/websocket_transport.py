"""PCM-over-WebSocket transport for custom, FastAPI, or Pipecat voice agents.

Protocol
--------
A minimal, language-agnostic wire protocol using standard WebSocket text (JSON) and
binary (raw PCM) frames:

* **Client -> Server (on connect)**: UTF-8 JSON ``start`` control frame::

      {
        "type": "start",
        "call_id": "bargein-20261201-001",
        "scenario": "barge-in",
        "sample_rate": 8000,
        "channels": 1,
        "encoding": "pcm_s16le",
        "frame_ms": 20
      }

* **Client -> Server (audio)**: Binary frames containing mono 16-bit signed little-endian
  PCM (``pcm_s16le``) at ``sample_rate``.
* **Server -> Client (audio)**: Binary frames containing mono ``pcm_s16le`` PCM (or JSON
  ``{"type": "audio", "data": "<base64 pcm_s16le>", "sample_rate": 8000}``).
* **Server -> Client (optional control frames)**:
  - ``{"type": "ready", "sample_rate": 8000}``: optional readiness signal / agent rate.
  - ``{"type": "transcript", "text": "...", "final": true, "time_s": 1.2}``: caller-side
    STT transcript collected for WER (interim frames with ``"final": false`` are ignored).
  - ``{"type": "error", "message": "..."}``: server-side error notification.
* **Client -> Server (on hangup)**: UTF-8 JSON ``{"type": "stop", "call_id": "..."}``.

Incoming audio is placed onto an arrival-time timeline (matching ``LiveKitTransport``), so
network jitter and transport latency appear accurately in the recorded agent channel while
``recv_frame`` provides a lagged live view for the scripted caller.

Requires the ``websocket`` extra: ``pip install voice-eval-toolkit[websocket]``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qsv.audio import frame_samples, from_int16, resample, to_int16
from qsv.metrics import TranscriptEvent
from qsv.transports.base import CallContext, Transport

LIVE_LAG_FRAMES = 2


@dataclass
class WebSocketConfig:
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    connect_timeout_s: float = 10.0
    wait_for_ready: bool = False
    ready_timeout_s: float = 10.0
    subprotocol: str | None = None
    sample_rate: int | None = None

    def resolved(self) -> WebSocketConfig:
        url = self.url or os.environ.get("QSV_WS_URL")
        if not url:
            raise ValueError(
                "WebSocket transport needs a URL (--ws-url or QSV_WS_URL environment variable)."
            )
        if not (url.startswith("ws://") or url.startswith("wss://")):
            raise ValueError(f"WebSocket URL must start with ws:// or wss://, got '{url}'.")
        return WebSocketConfig(
            url=url,
            headers=dict(self.headers),
            connect_timeout_s=self.connect_timeout_s,
            wait_for_ready=self.wait_for_ready,
            ready_timeout_s=self.ready_timeout_s,
            subprotocol=self.subprotocol,
            sample_rate=self.sample_rate,
        )


def _require_websockets():
    try:
        from websockets.asyncio import client as ws_client
    except ImportError:
        try:
            import websockets as ws_client  # type: ignore[no-redef]
        except ImportError as exc:
            raise ImportError(
                "The WebSocket transport needs the websockets package. "
                "Install it with `pip install voice-eval-toolkit[websocket]`."
            ) from exc
    return ws_client


class WebSocketTransport(Transport):
    """Stream mono 16-bit PCM over a standard WebSocket connection."""

    name = "websocket"
    realtime = True

    def __init__(self, config: WebSocketConfig | None = None) -> None:
        super().__init__()
        self._cfg = config or WebSocketConfig()
        self._ws: Any = None
        self._ctx: CallContext | None = None
        self._wire_sr = 8000
        self._agent_sr = 8000
        self._frame_len = 0
        self._t0 = 0.0
        self._timeline = np.zeros(0, dtype=np.float32)
        self._cursor = 0
        self._tick = 0
        self._reader_task: asyncio.Task | None = None
        self._ready_event = asyncio.Event()
        self.server_errors: list[str] = []

    async def connect(self, ctx: CallContext) -> None:
        cfg = self._cfg.resolved()
        ws_mod = _require_websockets()
        self._ctx = ctx
        self._wire_sr = cfg.sample_rate or ctx.sample_rate
        self._agent_sr = self._wire_sr
        self._frame_len = frame_samples(ctx.sample_rate, ctx.frame_ms)
        self.live_lag_ms = LIVE_LAG_FRAMES * ctx.frame_ms

        kwargs: dict[str, Any] = {
            "open_timeout": cfg.connect_timeout_s,
            "compression": None,
        }
        if cfg.headers:
            kwargs["additional_headers"] = cfg.headers
        if cfg.subprotocol:
            kwargs["subprotocols"] = [cfg.subprotocol]

        assert cfg.url is not None
        self._ws = await ws_mod.connect(cfg.url, **kwargs)
        self._ready_event.clear()
        self._reader_task = asyncio.ensure_future(self._read_loop())

        start_msg = {
            "type": "start",
            "call_id": ctx.call_id,
            "scenario": ctx.scenario_name,
            "sample_rate": self._wire_sr,
            "channels": 1,
            "encoding": "pcm_s16le",
            "frame_ms": ctx.frame_ms,
        }
        await self._ws.send(json.dumps(start_msg))

        if cfg.wait_for_ready:
            try:
                await asyncio.wait_for(self._ready_event.wait(), cfg.ready_timeout_s)
            except asyncio.TimeoutError as exc:
                await self.close()
                raise TimeoutError(
                    f"WebSocket agent at '{cfg.url}' did not send a 'ready' frame within "
                    f"{cfg.ready_timeout_s:.1f}s."
                ) from exc

        self._t0 = time.perf_counter()

    async def send_frame(self, frame: np.ndarray) -> None:
        if self._ws is None or self._ctx is None:
            raise RuntimeError("transport is not connected")
        tx = (
            resample(frame, self._ctx.sample_rate, self._wire_sr)
            if self._wire_sr != self._ctx.sample_rate
            else frame
        )
        payload = to_int16(tx).astype("<i2", copy=False).tobytes()
        await self._ws.send(payload)

    async def recv_frame(self) -> np.ndarray:
        await asyncio.sleep(0)
        n = self._frame_len
        start = (self._tick - LIVE_LAG_FRAMES) * n
        self._tick += 1
        out = np.zeros(n, dtype=np.float32)
        if start < 0 or self._timeline.size <= start:
            return out
        chunk = self._timeline[start : start + n]
        out[: len(chunk)] = chunk
        return out

    def agent_recording(self) -> np.ndarray:
        return self._timeline[: self._cursor].copy()

    def _ingest_pcm(self, raw: bytes, src_rate: int | None = None) -> None:
        if self._ctx is None or not raw:
            return
        usable = len(raw) - (len(raw) % 2)
        if usable <= 0:
            return
        pcm = from_int16(np.frombuffer(raw[:usable], dtype="<i2"))
        in_rate = src_rate or self._agent_sr
        sr = self._ctx.sample_rate
        if in_rate != sr:
            pcm = resample(pcm, in_rate, sr)
        if self._t0 == 0.0:
            return
        arrival = int(round((time.perf_counter() - self._t0) * sr)) - len(pcm)
        self._place(pcm, arrival)

    def _handle_control(self, text: str) -> None:
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return
        mtype = msg.get("type")
        if mtype == "ready":
            if isinstance(msg.get("sample_rate"), (int, float)) and msg["sample_rate"] >= 8000:
                self._agent_sr = int(msg["sample_rate"])
            self._ready_event.set()
        elif mtype == "transcript":
            if msg.get("final", True) is False:
                return
            content = str(msg.get("text", "")).strip()
            if content:
                ts = msg.get("time_s")
                if isinstance(ts, (int, float)):
                    time_s = float(ts)
                else:
                    time_s = max(0.0, time.perf_counter() - self._t0) if self._t0 > 0.0 else 0.0
                self.transcripts.append(TranscriptEvent(time_s=time_s, text=content))
        elif mtype == "audio":
            data_b64 = msg.get("data")
            if isinstance(data_b64, str) and data_b64:
                with contextlib.suppress(Exception):
                    raw = base64.b64decode(data_b64)
                    rate = msg.get("sample_rate")
                    self._ingest_pcm(raw, int(rate) if isinstance(rate, (int, float)) else None)
        elif mtype == "error":
            self.server_errors.append(str(msg.get("message", "unknown error")))

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for message in self._ws:
                if isinstance(message, (bytes, bytearray)):
                    self._ingest_pcm(bytes(message))
                elif isinstance(message, str):
                    self._handle_control(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    def _place(self, data: np.ndarray, at: int) -> None:
        at = max(at, self._cursor)
        end = at + len(data)
        if self._timeline.size < end:
            grown = np.zeros(max(end, int(self._timeline.size * 1.5) + self._frame_len), dtype=np.float32)
            grown[: self._timeline.size] = self._timeline
            self._timeline = grown
        self._timeline[at:end] = data
        self._cursor = end

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None and self._ctx is not None:
            with contextlib.suppress(Exception):
                await ws.send(json.dumps({"type": "stop", "call_id": self._ctx.call_id}))
        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader_task
            self._reader_task = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
