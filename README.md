# voice-eval-toolkit

Measure what a caller actually experiences when they talk to a voice agent: how fast it stops talking when you interrupt, how often it cuts you off, how long it leaves you waiting, and how all of that holds up when a few dozen calls hit it at once.

The package is called `qsv` and ships one CLI with three tools:

- **`qsv bargein`** is a barge-in and turn-taking harness. It plays scripted caller audio, with interruptions at the offsets you choose, against an agent and scores stop latency, false interruptions, turn gaps and overlap.
- **`qsv load`** is a simulated-caller load and eval runner. It starts N concurrent scripted callers from YAML scenarios and reports per-turn latency percentiles, barge-in results and (optionally) word error rate, as JSON, Markdown and a self-contained HTML call trace.
- **`qsv diff`** compares two reports (for example `main` against a pull request) and exits 1 when stop latency, turn gap, yield rate, false interruptions, false stops or WER regress past the limits you set.

Callers can talk over a degraded phone line (mu-law, bursty packet loss, jitter, and realistic `white` / `pink` / `babble` / `cafe` background noise), play bundled CC BY 4.0 real-speech WAV utterances, and say backchannels like "mm-hm" that a good agent should talk through.

It is built by Aqib Nawab as part of the groundwork for QuickStart AI, an open-source voice agent infrastructure project that is still in development. Loopback CI ground-truth numbers (bundled mock agent) and live LiveKit Cloud voice-agent runs are kept strictly separate and labeled explicitly below.

[Landing page](https://voice-eval-toolkit.vercel.app) | [Live Interactive Call Trace (Loopback)](https://voice-eval-toolkit.vercel.app/report.html) | [Real LiveKit Cloud Trace](https://voice-eval-toolkit.vercel.app/livekit-report.html) | [Docs](docs) | [Research notes](docs/research.md) | Related: [telephony-wer-bench](https://github.com/AQIB-NAWAB/telephony-wer-bench)

![Timeline of one loopback call. The caller interrupts the agent and the agent goes quiet 200 ms later.](docs/images/bargein-timeline.png)

*One loopback call, three interruptions, zoomed in on the first. The agent stops 200 ms after the caller starts talking. This is the bundled mock agent, not a real voice agent, so the 200 ms is simply what the mock was configured to do and what the harness recovered.*

## Why another tool

Pipecat and LiveKit Agents already emit good per-stage timings (TTFB, LLM time to first token, per-turn latency) and OpenTelemetry traces. Langfuse and Phoenix already give you dashboards. What those don't tell you is what happened on the line: did the agent actually go quiet when the caller spoke, and by how many milliseconds? `qsv` treats the agent as a black box, listens to both audio channels with a VAD, and measures from the audio alone, so the same scoring works for any stack. See [docs/research.md](docs/research.md) for the landscape, including the open-source projects that are closest to this one (voicebench, rtpbench, LiveKit EOT Bench) and what is different here.

### How it works

![Architecture: scenario YAML feeds simulated callers, which talk through a transport (loopback, LiveKit or SIP) to the voice agent. Both audio streams are recorded, run through a VAD, scored, and written to a report or exported over OpenTelemetry.](docs/images/architecture.png)

*Scenario in, audio through a transport (`loopback`, `livekit`, `websocket`, or LiveKit `sip`), metrics and interactive HTML trace out.*

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Barge-in harness against the built-in mock agent (no network, runs in well under a second)
qsv bargein --transport loopback

# Five simulated callers running a scenario
qsv load --transport loopback --scenario examples/scenarios/basic.yaml --callers 5
```

Both commands write `report.json`, `report.md` and `report.html` into `qsv-report/<command>/` (change it with `--out`). The HTML file has no external assets: open it from disk, attach it to a CI run, or send it to someone.

Real output from the first command:

```
calls: 1/1 ok in 0.1s, 3 turns scored
turn gap       p50 780 ms  p95 780 ms  p99 780 ms
barge-in stop  p50 180 ms  p95 180 ms  p99 180 ms  (yielded 2/2, 100%)
false interruptions: 0
WER (corpus): 0.0% over 23 words
report: qsv-report/bargein/report.json
        qsv-report/bargein/report.md
        qsv-report/bargein/report.html
```

![Terminal output of qsv bargein.](docs/images/terminal-bargein.png)

*The same output as an image, from the bundled mock agent.*

Those figures describe the mock agent's configured behavior (500 ms endpointing, 300 ms response delay, 120 ms of caller speech to trigger barge-in, 80 ms audio tail), which is exactly what the harness should recover. That is the point of the loopback transport: it gives the analyser a known ground truth and lets the whole toolkit run in CI.

And a load run with 20 simulated callers (random jitter is switched on for the mock agent, so the numbers spread out):

![Terminal output of qsv load with 20 callers.](docs/images/terminal-load.png)

*Output of `qsv load`, taken from a real run against the bundled mock agent. These numbers describe the mock, not a real agent.*

![Histograms of turn gap and barge-in stop latency from 20 loopback calls, with p50 and p95 marked.](docs/images/latency-distribution.png)

*Turn gap and barge-in stop latency from the same 20 calls. Mock agent again.*

The images in this README are regenerated from real runs with `python scripts/make_images.py` (needs `pip install matplotlib pillow`).

### Install extras

| Extra | Adds | Needed for |
| --- | --- | --- |
| `livekit` / `sip` | `livekit`, `livekit-api` | `--transport livekit` and `--transport sip` |
| `websocket` | `websockets` | `--transport websocket` |
| `otel` | OpenTelemetry SDK and OTLP/HTTP exporter | Langfuse, Phoenix or any OTLP export |
| `wer` | `jiwer` | WER through jiwer (a built-in scorer is used without it) |
| `vad` | `webrtcvad-wheels` | `--vad webrtc` |
| `dev` | pytest, ruff, jiwer, livekit-api, websockets, OTel | running the tests |

## CLI examples

```bash
# Interrupt the agent 400, 800 and 1200 ms into its replies, five times in a row
qsv bargein --interrupt-at 400,800,1200 --repeat 5

# Make the mock agent slow to yield, and fail the run if p95 stop latency exceeds 500 ms
qsv bargein --agent-opt stop_latency_ms=600 --max-stop-p95-ms 500     # exit code 1

# An agent with no barge-in at all
qsv bargein --agent-opt barge_in=false

# A scenario file, using the WebRTC VAD, saving a stereo WAV (caller left, agent right)
qsv bargein --scenario examples/scenarios/barge_in.yaml --vad webrtc --save-audio

# 50 callers, 10 at a time, started over 5 seconds, with a pass/fail gate for CI
qsv load --scenario examples/scenarios/telephony_wer.yaml --callers 50 \
         --concurrency 10 --ramp-up 5 --max-wer 0.15

# Check scenario files
qsv validate examples/scenarios/*.yaml
```

### Degraded phone lines & ambient noise presets

```bash
# Barge-in test over 8 kHz mu-law with 3% bursty loss, 30 ms jitter and 25 dB SNR cafe noise
qsv load --scenario examples/scenarios/barge_in.yaml --callers 20 \
         --mulaw --packet-loss-pct 3 --burst-loss-ms 60 --jitter-ms 30 \
         --snr-db 25 --noise-profile cafe
```

Available `--noise-profile` (or YAML `impairments.noise_profile`) presets:

- `white` (default): flat-spectrum broadband noise.
- `pink`: 1/f spectral slope (warm room / HVAC ambience).
- `babble`: deterministic multi-talker speech-shaped background chatter (250–3000 Hz vocal formants + syllabic modulation).
- `cafe`: room bed + distant multi-talker babble + sparse transient dishware/cup clinks to stress VAD false triggers.

Impairments are applied to the caller audio before it reaches any transport, and are seeded, so a run is repeatable. The analyser scores the clean caller track. Against the mock agent (20 callers, seed 1, white noise), this line moved barge-in stop p95 from 200 ms to 421 ms and turn gap p95 from 780 ms to 860 ms. At 20 dB SNR, the noise sits above the mock agent's -45 dBFS VAD threshold and it never replies. Those are facts about the mock's simple energy VAD, which is exactly the kind of thing the impairments are there to expose in a real agent. See [examples/scenarios/degraded_line.yaml](examples/scenarios/degraded_line.yaml).

### Real-speech caller pack (ready for real STT agents)

Synthetic caller audio works for energy-VAD and loopback CI tests, but real STT-backed voice agents need real human speech. `qsv` bundles a 16 kHz mono WAV clip pack under [`examples/audio/`](examples/audio) (derived from LibriSpeech `test-clean`, CC BY 4.0) covering an opening request, mid-sentence interruption, short backchannel, and follow-up utterance, wired into [`examples/scenarios/real_speech_bargein.yaml`](examples/scenarios/real_speech_bargein.yaml) with ground-truth `expected_transcript` fields for real WER scoring:

```bash
# Sanity-check the real-speech scenario locally on loopback
qsv bargein --transport loopback --scenario examples/scenarios/real_speech_bargein.yaml

# Run the same real-speech scenario over a noisy cafe line
qsv load --transport loopback --scenario examples/scenarios/real_speech_bargein.yaml \
         --callers 10 --mulaw --packet-loss-pct 2 --burst-loss-ms 60 \
         --jitter-ms 20 --snr-db 28 --noise-profile cafe
```

### Backchannels

```bash
qsv bargein --scenario examples/scenarios/backchannel.yaml                 # exit 1: false stops 2/2
qsv bargein --scenario examples/scenarios/backchannel.yaml \
            --agent-opt ignore_backchannels=true                           # exit 0: false stops 0/2
```

A `kind: backchannel` turn ("mm-hm", "yeah") is said while the agent talks. If the agent stops anyway, that is a **false stop**. `--max-false-stops` (or `max_false_stops` in the scenario) gates on it.

### Regression diff for CI

```bash
qsv diff baseline/report.json current/report.json \
         --max-stop-regression-ms 50 --max-gap-regression-ms 50 --max-false-stops-delta 0
qsv diff baseline/report.json current/report.json --markdown --out diff.md   # for a PR comment
```

![Terminal output of qsv diff showing barge-in stop p95 regressing from 200 ms to 421 ms.](docs/images/terminal-diff.png)

*A clean-line run against the impaired-line run above, both from the mock agent. Two limits fail, so the exit code is 1.*

### Against any WebSocket agent

```bash
pip install -e ".[websocket]"
python examples/websocket_mock_agent.py --port 8765 &      # or your own agent
qsv bargein --transport websocket --ws-url ws://127.0.0.1:8765
```

JSON control frames (`start`, `ready`, `transcript`, `stop`) plus binary 16-bit PCM frames. Any agent that can open a WebSocket (FastAPI, Pipecat, hand-written) can speak it. The protocol is in [docs/transports.md](docs/transports.md#websocket).

Exit codes: `0` success, `1` a limit failed or every call failed, `2` bad usage or configuration.

### Against any phone number or SIP URI (Vapi, Retell, Twilio, LiveKit SIP)

Dial any PSTN phone number (E.164) or SIP URI through a LiveKit outbound SIP trunk with a single command:

```bash
pip install -e ".[livekit]"
export LIVEKIT_URL=wss://your-project.livekit.cloud
export LIVEKIT_API_KEY=...
export LIVEKIT_API_SECRET=...
export LIVEKIT_SIP_TRUNK_ID=ST_your_outbound_trunk_id

qsv bargein --transport sip --sip-uri +14155550199 \
            --scenario examples/scenarios/real_speech_bargein.yaml \
            --sip-call-timeout-s 30 --save-audio
```

`qsv` joins a fresh LiveKit room first so no greeting audio is clipped, calls `LiveKitAPI.sip.create_sip_participant(..., wait_until_answered=True)`, scores arrival-time caller/agent audio, and cleanly disconnects the SIP participant and deletes the room on teardown. Pass `--sip-trunk-id` to override `LIVEKIT_SIP_TRUNK_ID`, or dial a SIP URI directly (`--sip-uri sip:agent@example.com`). See [docs/transports.md](docs/transports.md#sip).

### Against LiveKit

```bash
pip install -e ".[livekit]"
export LIVEKIT_URL=wss://your-project.livekit.cloud
export LIVEKIT_API_KEY=...  LIVEKIT_API_SECRET=...

qsv load --transport livekit --scenario examples/scenarios/basic.yaml --callers 10 \
         --livekit-agent-name my-agent        # omit for automatic dispatch
```

Each call joins its own room (`qsv-<call id>`), publishes the caller audio as a microphone track and records the agent's audio track. To try it without an agent of your own, run `livekit-server --dev` and `python examples/livekit_mock_agent.py` (see [docs/transports.md](docs/transports.md)).

### Real LiveKit Cloud voice-agent run (non-mock)

To separate real voice-agent behavior from the loopback mock numbers above, we ran `qsv bargein` and `qsv load` over **LiveKit Cloud WebRTC** using our bundled 16 kHz CC BY 4.0 real-speech clips against a live cascaded agent worker (`acme-dental-receptionist`: Silero VAD, Deepgram Nova-3 STT, Groq Llama 3.3 70B LLM, Deepgram Aura-2 TTS; interrupting the agent's spoken greeting at 1200 ms, followed by a quiet turn). Full saved reports live in [docs/reports/livekit-bargein/](docs/reports/livekit-bargein/report.md) and [docs/reports/livekit-load/](docs/reports/livekit-load/report.md) (and interactively at [livekit-report.html](https://voice-eval-toolkit.vercel.app/livekit-report.html)):

| Run (LiveKit Cloud, real speech) | Calls ok | Time to first audio | Barge-in stop latency | Yielded | Live STT WER (corpus) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `qsv bargein` (1 call, 2 turns) | 1/1 | 2520 ms | 1180 ms | 1/1 (100%) | 14.8% (4/27 words) | 33.3% WER during barge-in overlap (first 4 words clipped) vs **0.0% WER** (15/15) on quiet turn; 40 ms trailing audio blip flagged as false interruption |
| `qsv load` (3 concurrent calls, 2 s ramp) | 2/3 (67%) | p50 1780 ms (max 1800 ms) | 1020 ms | 1/1 (100%) | 13.0% (7/54 words) | 1/3 calls timed out waiting 30 s for agent track under simultaneous load; **0.0% WER** (30/30) on both quiet turns vs 25–33% during barge-in overlap |

In both runs, `qsv` also flagged that zero post-turn LLM replies arrived within the 8 s response timeout (`timed_out_turns: [0, 1]`) even while Silero VAD, Deepgram Nova-3 STT, barge-in cancellation, and Deepgram Aura-2 TTS were all active — showing the kind of end-to-end production issue black-box audio evaluation surfaces immediately.

### Exporting traces to Langfuse or Phoenix

```bash
pip install -e ".[otel]"

# Langfuse (cloud or self-hosted)
export LANGFUSE_PUBLIC_KEY=pk-lf-...  LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_HOST=https://cloud.langfuse.com        # or your own host
qsv load --scenario examples/scenarios/basic.yaml --callers 5 --otel-preset langfuse

# Arize Phoenix (local default is http://localhost:6006)
qsv load --scenario examples/scenarios/basic.yaml --callers 5 --otel-preset phoenix

# Any OTLP/HTTP backend
qsv load --scenario examples/scenarios/basic.yaml --otel-endpoint http://localhost:4318 \
         --otel-header "x-team=voice" --otel-metrics
```

Every call becomes a trace (`qsv.call`) with one child span per caller turn (`qsv.turn`). Nothing is exported unless you configure it. Details are in [docs/architecture.md](docs/architecture.md#opentelemetry-export).

## Scenarios

```yaml
name: refund-interrupt
sample_rate: 8000
wait_for_greeting_ms: 2000          # let the agent say hello first
turns:
  - say: "Hi, I need a refund for order 1234"
    duration_ms: 2400
    expected_transcript: "hi i need a refund for order 1234"   # WER reference
  - say: "Sorry, it was order 1243"
    interrupt_after_ms: 900          # start talking 900 ms into the agent's reply
  - say: "mm-hm"
    kind: backchannel                # the agent should keep talking through this
    interrupt_after_ms: 1200
  - say: "I want to change my flight to, um, Tuesday"
    duration_ms: 3000
    hesitation: { at_ms: 1400, duration_ms: 900 }              # a mid-sentence pause
impairments:                         # optional degraded phone line on the caller audio
  mulaw: true
  packet_loss_pct: 2
  burst_loss_ms: 60
  jitter_ms: 20
  snr_db: 25
  noise_profile: cafe                # white | pink | babble | cafe
agent:                               # loopback mock agent settings
  endpointing_ms: 500
  stop_latency_ms: 100
assertions:                          # optional pass/fail limits
  max_bargein_stop_p95_ms: 500
  max_false_interruptions: 0
```

The caller audio is synthetic speech-like audio by default, or a WAV file per turn (`audio: hello.wav`, resampled to the scenario rate). The full field list is in [`src/qsv/scenario.py`](src/qsv/scenario.py) and the examples live in [`examples/scenarios/`](examples/scenarios).

## Metrics

All timings are measured from the recorded audio with a VAD on both channels. Short definitions here, precise ones in [docs/metrics.md](docs/metrics.md).

| Metric | Meaning |
| --- | --- |
| Barge-in stop latency | Caller speech onset to the moment the agent's audio stops |
| Yield rate | Share of interruptions, with the agent mid-sentence, where it stopped before the caller finished |
| False interruption | The agent started talking before the caller's turn ended, or less than `--min-gap-ms` (300 by default) after it |
| Turn gap | Caller end of speech to the agent's first audio |
| False stop | The agent stopped talking on a backchannel ("mm-hm") that should not take the turn |
| Overlap | Time both sides were speaking at once |
| Time to first audio | Call start to the agent's first audio |
| p50 / p95 / p99 | Percentiles over all scored turns in a run |
| WER | Word error rate of the agent's own transcript of the caller, against the scenario reference |

## What is real and what is simulated

- **Loopback CI ground truth vs live voice agents:** The quickstart charts, histograms, and [loopback interactive trace](https://voice-eval-toolkit.vercel.app/report.html) come from the bundled **loopback** mock agent (CI ground truth). The separate **Real LiveKit Cloud voice-agent run** table above and [docs/reports/](docs/reports) ([livekit-report.html](https://voice-eval-toolkit.vercel.app/livekit-report.html)) come from real, unedited WebRTC calls against a live Silero + Deepgram Nova-3 + Deepgram Aura-2 worker on LiveKit Cloud.
- The **LiveKit** transport has been exercised end to end against both a local `livekit-server --dev` (`QSV_LIVEKIT_INTEGRATION=1`) and LiveKit Cloud with real STT transcription (`lk.transcription`) and WebRTC audio (`publish_options.dtx = False` avoids `libwebrtc` Opus PT 111 BUNDLE collisions).
- The **SIP** transport implements real LiveKit SIP outbound dialing (`create_sip_participant` with `wait_until_answered=True`), error mapping for busy/rejected/timeout calls, and clean room + SIP participant hang-up on teardown, verified with mocked LiveKit API & round-trip tests in `tests/test_sip_transport.py`. Supply `LIVEKIT_SIP_TRUNK_ID` and `--sip-uri` to dial any live Vapi, Retell, Twilio, or LiveKit phone number.
- The **WebSocket** transport is tested with real calls over a local socket against the bundled mock agent (integration tests start a server on an ephemeral port).
- **Impairments** are deterministic seeded models of a degraded line (filters, G.711 codec, jitter buffer, Gilbert-Elliott burst loss, and `white` / `pink` / `babble` / `cafe` background noise). They are great for reproducible comparisons and CI regression gates, not for predicting a specific carrier.
- **Caller audio:** Synthetic speech is VAD-realistic but not intelligible to real STT. For real STT-backed agents, use the bundled CC BY 4.0 16 kHz real-speech WAV pack in [`examples/audio/`](examples/audio) via [`examples/scenarios/real_speech_bargein.yaml`](examples/scenarios/real_speech_bargein.yaml), or supply your own `audio:` WAV files.

## Project layout

```
src/qsv/
  audio.py          synthetic speech, resampling, WAV, mu-law
  vad.py            energy VAD, optional WebRTC VAD, SpeechGate and segments
  impair.py         caller line impairments: mu-law, packet loss, jitter, white/pink/babble/cafe noise
  scenario.py       YAML scenarios and caller audio
  caller.py         the tick-driven scripted caller
  session.py        run one call over a transport and analyse it
  metrics.py        metric definitions, WER, the call analyser
  load.py           concurrent callers, aggregation, assertions
  report.py         JSON and Markdown reports
  html_report.py    self-contained HTML call-trace report
  diff.py           qsv diff: compare two reports, CI regression gates
  observability.py  OpenTelemetry export (optional)
  transports/       base, loopback, livekit_transport, websocket_transport, sip (LiveKit SIP outbound)
  cli.py            qsv bargein | load | validate | diff
examples/           real-speech CC BY 4.0 WAV pack, scenarios, LiveKit and WebSocket mock agents
site/               static landing page + live report.html demo (deployed on Vercel)
scripts/            make_images.py regenerates docs/images and site/report.html
```

## Roadmap

- Direct wire-level SIP/RTP via PJSUA2 (alongside the implemented LiveKit SIP outbound transport) for codec negotiation, DTMF, and `tc netem` tests.
- A native Pipecat transport (Pipecat agents can already be tested through `--transport websocket`).
- Recorded real-world acoustic crosstalk and echo impairments alongside the seeded `white` / `pink` / `babble` / `cafe` profiles.
- A semantic turn-detection comparison mode: VAD only, transcript triggered and model based, on the same scenarios.
- Streaming-STT WER under telephony impairments. This now lives in its own project, [telephony-wer-bench](https://github.com/AQIB-NAWAB/telephony-wer-bench).
- A published results page for QuickStart AI once there is something real to measure, with method and limitations stated.

## Related

[telephony-wer-bench](https://github.com/AQIB-NAWAB/telephony-wer-bench) ([site](https://telephony-wer-bench.vercel.app)) is a sibling project by the same author. It measures streaming speech-to-text on 8 kHz phone audio: WER and CER, time to first partial, final latency and partial stability, under G.711, packet loss and noise. This toolkit tests how an agent behaves in a call. That one tests how well the speech-to-text stage hears the call.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed.
