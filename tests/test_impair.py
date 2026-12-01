from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import run
from qsv.audio import rms, rms_db, silence, synth_speech
from qsv.cli import main
from qsv.impair import CallerImpairer, ImpairmentConfig, impair_audio
from qsv.scenario import ScenarioError, builtin_bargein_scenario, parse_scenario
from qsv.session import run_call
from qsv.transports.loopback import LoopbackTransport


def test_impairment_config_validation_and_from_dict():
    default = ImpairmentConfig()
    assert not default.enabled
    assert default.to_dict() == {}

    cfg = ImpairmentConfig.from_dict(
        {"mulaw": True, "packet_loss_pct": 5, "burst_loss_ms": 60, "jitter_ms": 30, "snr_db": 18}
    )
    assert cfg.enabled
    assert cfg.to_dict() == {
        "mulaw": True,
        "packet_loss_pct": 5.0,
        "burst_loss_ms": 60.0,
        "jitter_ms": 30.0,
        "snr_db": 18.0,
    }

    with pytest.raises(ValueError, match="packet_loss_pct"):
        ImpairmentConfig(packet_loss_pct=105.0)
    with pytest.raises(ValueError, match="packet_loss_pct"):
        ImpairmentConfig(packet_loss_pct=-1.0)
    with pytest.raises(ValueError, match="burst_loss_ms"):
        ImpairmentConfig(burst_loss_ms=-10.0)
    with pytest.raises(ValueError, match="jitter_ms"):
        ImpairmentConfig(jitter_ms=-5.0)
    with pytest.raises(ValueError, match="unknown impairment"):
        ImpairmentConfig.from_dict({"echo_ms": 10})
    with pytest.raises(ValueError, match="mulaw"):
        ImpairmentConfig.from_dict({"mulaw": "yes"})


def test_impair_audio_is_deterministic_per_seed():
    speech = synth_speech(2000, 8000, seed=1)
    cfg = ImpairmentConfig(mulaw=True, packet_loss_pct=10.0, burst_loss_ms=60.0, jitter_ms=30.0, snr_db=20.0)
    a, sa = impair_audio(speech, 8000, cfg, seed=7)
    b, sb = impair_audio(speech, 8000, cfg, seed=7)
    c, _ = impair_audio(speech, 8000, cfg, seed=8)
    assert np.array_equal(a, b)
    assert sa.to_dict() == sb.to_dict()
    assert not np.array_equal(a, c)


def test_mulaw_bandlimiting_attenuates_out_of_band_frequencies():
    sr = 16000
    t = np.arange(sr) / sr
    # 1 kHz in-band tone vs 100 Hz sub-band and 5.5 kHz wideband tone
    in_band = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    low_tone = (0.3 * np.sin(2 * np.pi * 100 * t)).astype(np.float32)
    high_tone = (0.3 * np.sin(2 * np.pi * 5500 * t)).astype(np.float32)

    cfg = ImpairmentConfig(mulaw=True)
    y_in, _ = impair_audio(in_band, sr, cfg, seed=1)
    y_low, _ = impair_audio(low_tone, sr, cfg, seed=1)
    y_high, _ = impair_audio(high_tone, sr, cfg, seed=1)

    assert len(y_in) == len(in_band)
    # 1 kHz passes with very little attenuation; 100 Hz and 5.5 kHz are heavily suppressed
    assert rms(y_in) > 0.7 * rms(in_band)
    assert rms(y_low) < 0.25 * rms(low_tone)
    assert rms(y_high) < 0.25 * rms(high_tone)
    # Mu-law companding introduces small but non-zero quantisation error at 8 kHz too
    s8 = synth_speech(500, 8000, seed=2)
    y8, _ = impair_audio(s8, 8000, cfg, seed=2)
    assert len(y8) == len(s8)
    assert rms(s8 - y8) > 0.001


def test_random_packet_loss_matches_configured_rate():
    x = synth_speech(20_000, 8000, seed=1)  # 1000 frames of 20 ms
    cfg = ImpairmentConfig(packet_loss_pct=15.0)
    y, stats = impair_audio(x, 8000, cfg, seed=42)
    assert stats.frames_processed == 1000
    assert 0.11 <= stats.drop_rate <= 0.19
    # Verify dropped frames are zeroed out
    frame_len = 160
    zero_frames = sum(1 for i in range(0, len(y), frame_len) if not y[i : i + frame_len].any())
    assert zero_frames == stats.frames_dropped


def test_gilbert_elliott_burst_loss_creates_longer_runs_than_bernoulli():
    x = synth_speech(40_000, 8000, seed=1)  # 2000 frames
    rand_cfg = ImpairmentConfig(packet_loss_pct=15.0, burst_loss_ms=0.0)
    burst_cfg = ImpairmentConfig(packet_loss_pct=15.0, burst_loss_ms=100.0)  # mean 5 frames per burst

    _, s_rand = impair_audio(x, 8000, rand_cfg, seed=11)
    _, s_burst = impair_audio(x, 8000, burst_cfg, seed=11)

    assert 0.10 <= s_burst.drop_rate <= 0.22
    mean_run_rand = s_rand.frames_dropped / max(1, s_rand.burst_events)
    mean_run_burst = s_burst.frames_dropped / max(1, s_burst.burst_events)
    assert mean_run_burst > mean_run_rand * 2.0


def test_snr_background_noise_calibrates_to_requested_snr():
    quiet = silence(4000, 8000)
    cfg = ImpairmentConfig(snr_db=25.0)
    noisy, _ = impair_audio(quiet, 8000, cfg, seed=3, speech_level_db=-20.0)
    # Expected noise RMS: -20 - 25 = -45 dBFS
    assert rms_db(noisy) == pytest.approx(-45.0, abs=1.0)


def test_jitter_introduces_delay_and_increases_bargein_stop_latency():
    sc = builtin_bargein_scenario([500])
    opts = {"response_ms": [5000], "barge_in_min_speech_ms": 120, "stop_latency_ms": 80}

    clean = run(run_call(sc, LoopbackTransport(), call_id="clean", seed=5, agent_options=opts))
    jittery = run(
        run_call(
            sc,
            LoopbackTransport(),
            call_id="jitter",
            seed=5,
            agent_options=opts,
            impairments=ImpairmentConfig(jitter_ms=120.0),
        )
    )
    assert clean.ok and jittery.ok
    assert clean.impairment_stats is None
    assert jittery.impairment_stats is not None
    assert jittery.impairment_stats["mean_delay_ms"] > 80.0
    assert jittery.impairment_stats["jitter_underruns"] > 0
    # Caller packets arrive ~120 ms later, so observed barge-in stop latency increases
    assert jittery.metrics.stop_latencies_ms[0] > clean.metrics.stop_latencies_ms[0] + 40.0


def test_total_packet_loss_prevents_agent_from_hearing_caller():
    sc = parse_scenario(
        {
            "name": "drop-all",
            "response_timeout_ms": 800,
            "tail_ms": 200,
            "turns": [{"say": "hello", "duration_ms": 1000}],
            "impairments": {"packet_loss_pct": 100.0},
        }
    )
    res = run(run_call(sc, LoopbackTransport(), call_id="drop"))
    assert res.ok
    assert res.timed_out_turns == [0]
    assert res.metrics.agent_segments == 0
    assert res.impairment_stats["drop_rate"] == 1.0


def test_scenario_impairments_parsing_and_cli_overrides(tmp_path):
    with pytest.raises(ScenarioError, match="packet_loss_pct"):
        parse_scenario({"name": "bad", "turns": [{"say": "hi"}], "impairments": {"packet_loss_pct": 200}})

    code = main(
        [
            "bargein",
            "--mulaw",
            "--packet-loss-pct",
            "5",
            "--burst-loss-ms",
            "40",
            "--jitter-ms",
            "20",
            "--snr-db",
            "30",
            "--out",
            str(tmp_path),
            "--quiet",
        ]
    )
    assert code == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["run"]["impairments"] == {
        "mulaw": True,
        "packet_loss_pct": 5.0,
        "burst_loss_ms": 40.0,
        "jitter_ms": 20.0,
        "snr_db": 30.0,
    }
    assert "impairment_stats" in report["calls"][0]
    md = (tmp_path / "report.md").read_text()
    assert "Caller impairments" in md
    assert "G.711 mu-law" in md


def test_caller_impairer_passthrough_length_for_16khz():
    imp = CallerImpairer(ImpairmentConfig(mulaw=True, jitter_ms=20.0, snr_db=25.0), sample_rate=16000, seed=1)
    frame = synth_speech(20, 16000, seed=1)
    assert len(frame) == 320
    out = imp.process(frame)
    assert len(out) == 320 and out.dtype == np.float32
