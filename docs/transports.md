# Transports

A transport carries audio between the simulated caller and the agent. Pick one with `--transport`.

| Name | Status | Needs |
| --- | --- | --- |
| `loopback` | Working. In-process mock agent, no network. | nothing |
| `livekit` | Working. Real WebRTC through a LiveKit server. | `livekit` extra, server URL and API key |
| `websocket` | Working. PCM over a WebSocket, for custom, FastAPI or Pipecat agents. | `websocket` extra, a `ws://` or `wss://` URL |
| `sip` | Working. Real outbound PSTN/SIP dialing via LiveKit SIP trunk. | `livekit` (or `sip`) extra, LiveKit credentials and outbound SIP trunk ID |

## loopback

The mock agent is configured with `--agent-opt key=value` (repeatable) or the `agent:` block in a scenario. Options:

| Option | Default | Effect |
| --- | --- | --- |
| `endpointing_ms` | 500 | silence that ends the caller's turn |
| `response_delay_ms` | 300 | wait after end of turn before speaking |
| `jitter_ms` | 0 | seeded random plus or minus on the response delay |
| `response_ms` | `2500,2000,3000` | reply durations, cycled |
| `greeting_ms` | 0 | greet first for this long (0 disables) |
| `greeting_delay_ms` | 200 | delay before the greeting |
| `barge_in` | true | stop when the caller speaks |
| `barge_in_min_speech_ms` | 120 | caller speech needed to trigger a stop |
| `ignore_backchannels` | false | keep talking through `kind: backchannel` turns (a backchannel-aware agent) |
| `stop_latency_ms` | 80 | audio that keeps playing after the stop decision |
| `stop_jitter_ms` | 0 | seeded random plus or minus on `stop_latency_ms`, so stop latencies vary between calls |
| `stt_word_error_rate` | 0 | simulated transcript errors |
| `vad_threshold_db` | -45 | the mock's own VAD floor |

A reply that gets interrupted before it starts is cancelled, which matches how real agents behave when the caller resumes quickly. The numbers it produces describe the mock, not any real agent.

## livekit

```bash
pip install -e ".[livekit]"
export LIVEKIT_URL=wss://your-project.livekit.cloud
export LIVEKIT_API_KEY=...
export LIVEKIT_API_SECRET=...
qsv bargein --transport livekit --livekit-agent-name my-agent
```

What happens per call:

1. A token is minted with `livekit-api` (`AccessToken` with `VideoGrants(room_join=True, room=...)`). With `--livekit-agent-name`, the token carries a `RoomConfiguration` with a `RoomAgentDispatch` so that agent is dispatched when the caller joins. Without it, automatic dispatch applies.
2. The caller joins the room `qsv-<call id>` with `livekit.rtc`, publishes an `AudioSource` as a microphone track and waits (up to `--livekit-join-timeout`, 20 s) for the agent's audio track.
3. Each tick, caller audio goes in through `AudioSource.capture_frame`. Agent audio is read from `AudioStream` and placed on a timeline at its arrival time.
4. Caller transcripts published on the `lk.transcription` text stream (final ones, attributed to the caller's track) are collected for WER.
5. The call ends by disconnecting.

Notes:

- The first turn on a fresh connection can be slower than later turns (subscription and jitter-buffer warm-up on both sides). Give the scenario a longer `initial_silence_ms`, or have the agent greet and use `wait_for_greeting_ms`.
- Reported timings include the transport path (network, SFU, jitter buffers). That is what a caller experiences, but it means numbers from a LAN dev server and from a cloud region will differ.
- Run the caller close to the agent, or measure and report the round-trip separately, if you want to isolate agent latency.

### Trying it with no agent of your own

```bash
livekit-server --dev                                    # keys devkey / secret, ws://127.0.0.1:7880
python examples/livekit_mock_agent.py &                 # joins rooms named qsv-*
export LIVEKIT_URL=ws://127.0.0.1:7880 LIVEKIT_API_KEY=devkey LIVEKIT_API_SECRET=secret
qsv bargein --transport livekit
```

`examples/livekit_mock_agent.py` reuses the loopback agent as a LiveKit participant. It is a development aid. The optional test `QSV_LIVEKIT_INTEGRATION=1 pytest tests/test_livekit_integration.py` does the same thing automatically.

## websocket

A small, standard protocol so any agent that can open a WebSocket can be tested. Text frames carry JSON control messages. Binary frames carry mono 16-bit little-endian PCM (`pcm_s16le`).

| Direction | Frame | Content |
| --- | --- | --- |
| harness to agent | text, once on connect | `{"type": "start", "call_id": "...", "scenario": "...", "sample_rate": 8000, "channels": 1, "encoding": "pcm_s16le", "frame_ms": 20}` |
| harness to agent | binary, every 20 ms | caller audio |
| agent to harness | binary | agent audio, any frame size (or text `{"type": "audio", "data": "<base64 pcm_s16le>", "sample_rate": 8000}`) |
| agent to harness | text, optional | `{"type": "ready", "sample_rate": 16000}`: agent is ready, and its output rate if it differs |
| agent to harness | text, optional | `{"type": "transcript", "text": "...", "final": true}`: what the agent heard, used for WER. Non-final ones are ignored. |
| agent to harness | text, optional | `{"type": "error", "message": "..."}` |
| harness to agent | text, on hang-up | `{"type": "stop", "call_id": "..."}` |

```bash
pip install -e ".[websocket]"
python examples/websocket_mock_agent.py --port 8765 &          # the loopback agent behind a WebSocket
qsv bargein --transport websocket --ws-url ws://127.0.0.1:8765
qsv load --transport websocket --ws-url ws://127.0.0.1:8765 --callers 5 \
         --scenario examples/scenarios/barge_in.yaml
```

Options: `--ws-url` (or `QSV_WS_URL`), `--ws-header KEY=VALUE` (repeatable, for auth), `--ws-wait-ready` (wait for the `ready` frame before sending audio). Agent audio at another sample rate is resampled to the scenario rate.

Like LiveKit, incoming audio is placed on a timeline at its arrival time, and the analysis uses that timeline, so network and buffering delay are included in the numbers. Run against the bundled mock agent on localhost, the barge-in scenario measured 200 ms stop latency and 760 ms turn gap, for 1 call and for 5 concurrent calls. That is the mock's configured behavior plus the harness overhead, not a real agent.

The integration tests in `tests/test_websocket_transport.py` start a real server on an ephemeral local port and run full calls through it.

## sip

`qsv.transports.sip.SipTransport` places real outbound PSTN or SIP calls through a [LiveKit SIP outbound trunk](https://docs.livekit.io/sip/outbound-calls/), then reuses `LiveKitTransport` for WebRTC audio publishing, remote SIP audio recording, and arrival-time timeline scoring. Because the agent under test is dialed like any regular phone number or SIP URI, it works as a pure black box against **Vapi, Retell, Twilio, Bland, ElevenLabs, LiveKit Agents, or any SIP-reachable voice agent**.

### One-command recipe (dial any Vapi, Retell, LiveKit, or Twilio phone number)

```bash
pip install -e ".[livekit]"   # or ".[sip]"
export LIVEKIT_URL=wss://your-project.livekit.cloud
export LIVEKIT_API_KEY=...
export LIVEKIT_API_SECRET=...
export LIVEKIT_SIP_TRUNK_ID=ST_your_outbound_trunk_id

qsv bargein --transport sip --sip-uri +14155550199 \
            --scenario examples/scenarios/real_speech_bargein.yaml \
            --save-audio
```

You can also pass a SIP URI (`--sip-uri sip:agent@example.com`), override the trunk per run with `--sip-trunk-id`, or adjust the ringing/answer wait with `--sip-call-timeout-s` (default `30` s). `QSV_SIP_URI` is supported as an environment fallback for `--sip-uri`.

### What happens per call

1. `SipConfig.resolved()` validates `--sip-uri` (E.164 phone number, `tel:+...`, or `sip:`/`sips:` URI), `LIVEKIT_SIP_TRUNK_ID` (or `--sip-trunk-id`), and `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET`.
2. The caller joins a fresh LiveKit room (`<room_prefix>-<call_id>`) and publishes its microphone track first so our audio subscriber is already attached before the callee answers (avoiding clipped greetings).
3. `LiveKitAPI.sip.create_sip_participant(...)` dials `sip_call_to` into that room with `wait_until_answered=True` and `ringing_timeout` set to `--sip-call-timeout-s`.
4. Once answered, `LiveKitTransport` waits for the remote SIP participant's audio track and records arrival-time audio for VAD scoring.
5. On hang-up (`close()`), `SipTransport` disconnects the local WebRTC session, calls `room.remove_participant` on the SIP leg, and calls `room.delete_room` so calls are never left hung open on the trunk.

### Error handling & telephony notes

- Answer timeouts (`408` / `deadline_exceeded`), busy lines (`486` / `600`), rejected calls (`403` / `603`), unreachable numbers (`404` / `480`), trunk auth failures (`401` / `407`), and missing credentials all surface concise actionable errors and cleanly tear down the room.
- Real STT-backed phone agents need intelligible speech rather than synthetic VAD tones. Start with [`examples/scenarios/real_speech_bargein.yaml`](../examples/scenarios/real_speech_bargein.yaml), which bundles 16 kHz CC BY 4.0 human speech clips under `examples/audio/`.
- Telephony bridges narrowband audio to 8 kHz G.711; `qsv` resamples caller WAVs automatically to the scenario `sample_rate`. Watch for acoustic echo on poorly configured SIP bridges, since the energy VAD will treat leaked caller audio on the agent channel as agent speech.
- Direct wire-level PJSUA2 SIP/RTP (for custom SDP codec negotiation, DTMF, and raw RTP stats) remains on the roadmap as an optional second backend.

## Writing a transport

Subclass `qsv.transports.base.Transport`, implement `connect`, `send_frame`, `recv_frame` and `close`, set `realtime = True` unless you simulate time, and register a name in `qsv.transports.get_transport_factory`. If your transport can place incoming audio on a timeline better than one-frame-per-tick (as LiveKit does), also implement `agent_recording` and set `live_lag_ms` to how far the live view trails it.

If it needs an optional dependency, import it inside `connect` and raise an `ImportError` that names the extra to install. Keep one fresh transport instance per call.
