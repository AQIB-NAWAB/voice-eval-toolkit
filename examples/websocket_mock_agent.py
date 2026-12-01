"""A mock voice agent over WebSocket for trying ``--transport websocket`` locally.

Speaks the ``qsv`` PCM-over-WebSocket protocol:

* Accepts a JSON ``start`` control frame with ``call_id``, ``sample_rate`` and ``frame_ms``.
* Replies with a JSON ``ready`` control frame.
* Receives mono ``pcm_s16le`` binary frames, feeds them into ``LoopbackAgent`` (or echoes
  them back with ``--echo``), and streams the agent's reply as binary ``pcm_s16le`` frames.
* Optionally sends JSON ``transcript`` control frames when caller turns finish.

Usage::

    python examples/websocket_mock_agent.py --port 8765 --agent-opt stop_latency_ms=100
    qsv bargein --transport websocket --ws-url ws://127.0.0.1:8765

Requires the ``websocket`` extra (``pip install voice-eval-toolkit[websocket]``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from websockets.asyncio.server import Server, ServerConnection, serve

from qsv.audio import frame_samples, from_int16, to_int16
from qsv.transports.base import CallContext
from qsv.transports.loopback import LoopbackAgent, LoopbackConfig


async def handle_connection(
    ws: ServerConnection,
    cfg: LoopbackConfig,
    *,
    echo: bool = False,
    canned_transcripts: Sequence[str] = (),
    send_ready: bool = True,
    on_start: Any = None,
) -> None:
    """Serve one simulated voice call over ``ws``."""
    sample_rate = 8000
    frame_ms = 20
    call_id = "ws-call"
    scenario_name = "live"

    agent: LoopbackAgent | None = None
    turn_counter = [0]
    buf = np.zeros(0, dtype=np.float32)
    n = frame_samples(sample_rate, frame_ms)
    emitted_transcripts = 0

    def _init_agent() -> LoopbackAgent:
        ctx = CallContext(
            call_id=call_id,
            scenario_name=scenario_name,
            sample_rate=sample_rate,
            frame_ms=frame_ms,
            reference_texts=list(canned_transcripts),
            current_turn=lambda: turn_counter[0],
        )
        return LoopbackAgent(cfg, ctx)

    async for message in ws:
        if isinstance(message, str):
            try:
                ctrl = json.loads(message)
            except json.JSONDecodeError:
                continue
            if not isinstance(ctrl, dict):
                continue
            mtype = ctrl.get("type")
            if mtype == "start":
                call_id = str(ctrl.get("call_id", call_id))
                scenario_name = str(ctrl.get("scenario", scenario_name))
                sample_rate = int(ctrl.get("sample_rate", sample_rate))
                frame_ms = int(ctrl.get("frame_ms", frame_ms))
                n = frame_samples(sample_rate, frame_ms)
                if not echo:
                    agent = _init_agent()
                if on_start is not None:
                    on_start(ctrl, ws)
                if send_ready:
                    await ws.send(json.dumps({"type": "ready", "sample_rate": sample_rate}))
            elif mtype == "stop":
                break
        elif isinstance(message, (bytes, bytearray)):
            if echo:
                await ws.send(bytes(message))
                continue
            if agent is None:
                agent = _init_agent()
            usable = len(message) - (len(message) % 2)
            if usable <= 0:
                continue
            samples = from_int16(np.frombuffer(message[:usable], dtype="<i2"))
            buf = np.concatenate([buf, samples])
            while len(buf) >= n:
                chunk = buf[:n]
                buf = buf[n:]
                was_active = agent.gate.active
                out = agent.process(chunk)
                if was_active and not agent.gate.active:
                    # Caller finished an utterance: forward any new mock transcript
                    while emitted_transcripts < len(agent.transcripts):
                        ev = agent.transcripts[emitted_transcripts]
                        emitted_transcripts += 1
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "transcript",
                                    "text": ev.text,
                                    "final": True,
                                    "time_s": ev.time_s,
                                }
                            )
                        )
                    turn_counter[0] += 1
                if out.any():
                    await ws.send(to_int16(out).astype("<i2", copy=False).tobytes())


async def start_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    config: LoopbackConfig | None = None,
    echo: bool = False,
    canned_transcripts: Sequence[str] = (),
    send_ready: bool = True,
    on_start: Any = None,
) -> tuple[Server, int]:
    """Start the mock WebSocket server and return ``(server, bound_port)``."""
    cfg = config or LoopbackConfig(response_ms=[4000.0])

    async def _handler(ws: ServerConnection) -> None:
        await handle_connection(
            ws,
            cfg,
            echo=echo,
            canned_transcripts=canned_transcripts,
            send_ready=send_ready,
            on_start=on_start,
        )

    server = await serve(_handler, host, port, compression=None)
    sockets = list(server.sockets)
    bound_port = int(sockets[0].getsockname()[1]) if sockets else port
    return server, bound_port


async def _main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--echo", action="store_true", help="echo raw PCM frames instead of running LoopbackAgent")
    p.add_argument("--agent-opt", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()

    opts = dict(item.split("=", 1) for item in args.agent_opt)
    cfg = LoopbackConfig.from_options(opts)
    server, port = await start_server(args.host, args.port, config=cfg, echo=args.echo)
    mode = "echo" if args.echo else "mock agent"
    print(f"qsv websocket {mode} listening on ws://{args.host}:{port}", flush=True)
    async with server:
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(_main())
