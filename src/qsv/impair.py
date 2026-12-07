"""Caller-side telephony impairments for testing VAD and barge-in robustness.

Simulates degraded phone-line conditions on outgoing caller audio before it reaches any
transport:

* **Background noise** (``snr_db``): continuous seeded additive noise calibrated against
  a nominal caller speech level (dBFS).
* **G.711 mu-law PSTN coding** (``mulaw``): 300-3400 Hz narrowband bandpass filter,
  8 kHz band-limiting, and 8-bit mu-law companding/quantisation.
* **Network jitter** (``jitter_ms``): seeded per-packet transit delay with a bounded
  playout buffer that produces realistic underrun gaps, bursts, and packet reordering.
* **Packet loss** (``packet_loss_pct``, ``burst_loss_ms``): independent Bernoulli drops
  or a 2-state Gilbert-Elliott Markov burst-loss process matching the requested steady-state
  loss rate and mean burst length.

Everything is seeded and deterministic, uses only numpy and the standard library, and
operates frame-by-frame so it sits cleanly between ``CallerSession`` and any ``Transport``.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from qsv.audio import (
    DEFAULT_FRAME_MS,
    TELEPHONY_RATE,
    db_to_amp,
    frame_samples,
    mulaw_roundtrip,
    resample,
    rms,
)

NOISE_PROFILES = ("white", "pink", "babble", "cafe")
_CONFIG_KEYS = {"mulaw", "packet_loss_pct", "burst_loss_ms", "jitter_ms", "snr_db", "noise_profile"}


@dataclass(frozen=True)
class ImpairmentConfig:
    """Configuration for caller-side telephony line impairments."""

    mulaw: bool = False
    packet_loss_pct: float = 0.0
    burst_loss_ms: float = 0.0
    jitter_ms: float = 0.0
    snr_db: float | None = None
    noise_profile: str = "white"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.mulaw, bool):
            raise ValueError(f"'mulaw' must be a boolean, got {self.mulaw!r}")
        if not (0.0 <= self.packet_loss_pct <= 100.0) or not math.isfinite(self.packet_loss_pct):
            raise ValueError(f"'packet_loss_pct' must be in [0, 100], got {self.packet_loss_pct}")
        if self.burst_loss_ms < 0.0 or not math.isfinite(self.burst_loss_ms):
            raise ValueError(f"'burst_loss_ms' must be >= 0, got {self.burst_loss_ms}")
        if self.jitter_ms < 0.0 or not math.isfinite(self.jitter_ms):
            raise ValueError(f"'jitter_ms' must be >= 0, got {self.jitter_ms}")
        if self.snr_db is not None and not math.isfinite(self.snr_db):
            raise ValueError(f"'snr_db' must be finite, got {self.snr_db}")
        if not isinstance(self.noise_profile, str) or self.noise_profile not in NOISE_PROFILES:
            raise ValueError(
                f"'noise_profile' must be one of {list(NOISE_PROFILES)}, got {self.noise_profile!r}"
            )

    @property
    def enabled(self) -> bool:
        return (
            self.mulaw
            or self.packet_loss_pct > 0.0
            or self.jitter_ms > 0.0
            or self.snr_db is not None
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.mulaw:
            out["mulaw"] = True
        if self.packet_loss_pct > 0.0:
            out["packet_loss_pct"] = self.packet_loss_pct
        if self.burst_loss_ms > 0.0:
            out["burst_loss_ms"] = self.burst_loss_ms
        if self.jitter_ms > 0.0:
            out["jitter_ms"] = self.jitter_ms
        if self.snr_db is not None:
            out["snr_db"] = self.snr_db
            if self.noise_profile != "white":
                out["noise_profile"] = self.noise_profile
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ImpairmentConfig:
        if not isinstance(raw, dict):
            raise ValueError("'impairments' must be a mapping")
        unknown = set(raw) - _CONFIG_KEYS
        if unknown:
            raise ValueError(
                f"unknown impairment field(s) {sorted(unknown)}; allowed: {sorted(_CONFIG_KEYS)}"
            )
        mulaw_raw = raw.get("mulaw", False)
        if not isinstance(mulaw_raw, bool):
            raise ValueError(f"'impairments.mulaw' must be a boolean, got {mulaw_raw!r}")
        profile_raw = raw.get("noise_profile", "white")
        if not isinstance(profile_raw, str):
            raise ValueError(f"'impairments.noise_profile' must be a string, got {profile_raw!r}")
        profile = profile_raw.strip().lower()

        def _num(name: str, default: float | None = 0.0) -> float | None:
            val = raw.get(name, default)
            if val is None:
                return None
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"'impairments.{name}' must be a number, got {val!r}")
            return float(val)

        return cls(
            mulaw=mulaw_raw,
            packet_loss_pct=float(_num("packet_loss_pct", 0.0) or 0.0),
            burst_loss_ms=float(_num("burst_loss_ms", 0.0) or 0.0),
            jitter_ms=float(_num("jitter_ms", 0.0) or 0.0),
            snr_db=_num("snr_db", None),
            noise_profile=profile,
        )


@dataclass
class ImpairmentStats:
    """Observed packet and line impairment counters for one call."""

    frames_processed: int = 0
    frames_dropped: int = 0
    burst_events: int = 0
    jitter_underruns: int = 0
    jitter_overflow_drops: int = 0
    total_delay_ms: float = 0.0
    max_delay_ms: float = 0.0

    @property
    def drop_rate(self) -> float:
        return (self.frames_dropped / self.frames_processed) if self.frames_processed else 0.0

    @property
    def mean_delay_ms(self) -> float:
        return (self.total_delay_ms / self.frames_processed) if self.frames_processed else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_processed": self.frames_processed,
            "frames_dropped": self.frames_dropped,
            "drop_rate": round(self.drop_rate, 4),
            "burst_events": self.burst_events,
            "jitter_underruns": self.jitter_underruns,
            "jitter_overflow_drops": self.jitter_overflow_drops,
            "mean_delay_ms": round(self.mean_delay_ms, 2),
            "max_delay_ms": round(self.max_delay_ms, 2),
        }


# --------------------------------------------------------------------------- DSP building blocks


class _Biquad:
    """Stateful 2nd-order IIR filter (Direct Form II Transposed)."""

    def __init__(self, b0: float, b1: float, b2: float, a1: float, a2: float) -> None:
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
        self.z1 = 0.0
        self.z2 = 0.0

    @classmethod
    def butterworth_highpass(cls, cutoff_hz: float, sample_rate: int) -> _Biquad:
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        a0 = 1.0 + alpha
        return cls(
            b0=(1.0 + cos_w0) / (2.0 * a0),
            b1=-(1.0 + cos_w0) / a0,
            b2=(1.0 + cos_w0) / (2.0 * a0),
            a1=(-2.0 * cos_w0) / a0,
            a2=(1.0 - alpha) / a0,
        )

    @classmethod
    def butterworth_lowpass(cls, cutoff_hz: float, sample_rate: int) -> _Biquad:
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        a0 = 1.0 + alpha
        return cls(
            b0=(1.0 - cos_w0) / (2.0 * a0),
            b1=(1.0 - cos_w0) / a0,
            b2=(1.0 - cos_w0) / (2.0 * a0),
            a1=(-2.0 * cos_w0) / a0,
            a2=(1.0 - alpha) / a0,
        )

    def process(self, samples: np.ndarray) -> np.ndarray:
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        z1, z2 = self.z1, self.z2
        out = [0.0] * len(samples)
        for i, x in enumerate(samples.tolist()):
            y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            out[i] = y
        self.z1, self.z2 = z1, z2
        return np.asarray(out, dtype=np.float32)


class _GilbertElliottLoss:
    """2-state Markov burst packet-loss model (simplifies to Bernoulli when burst_loss_ms == 0)."""

    def __init__(
        self, loss_pct: float, burst_loss_ms: float, frame_ms: int, rng: np.random.Generator
    ) -> None:
        self._p_loss = loss_pct / 100.0
        self._rng = rng
        self._bursty = burst_loss_ms > frame_ms and 0.0 < self._p_loss < 1.0
        if self._bursty:
            mean_burst = burst_loss_ms / frame_ms
            self._q = 1.0 / mean_burst  # Bad -> Good
            self._p = min(1.0, (self._p_loss * self._q) / (1.0 - self._p_loss))  # Good -> Bad
            self._in_bad = bool(rng.random() < self._p_loss)
        else:
            self._q = 1.0
            self._p = self._p_loss
            self._in_bad = False
        self._prev_bad = False

    def next_dropped(self) -> tuple[bool, bool]:
        """Return ``(dropped, started_new_burst)`` for the next frame."""
        if self._p_loss <= 0.0:
            return False, False
        if self._p_loss >= 1.0:
            started = not self._prev_bad
            self._prev_bad = True
            return True, started
        if not self._bursty:
            dropped = bool(self._rng.random() < self._p_loss)
            started = dropped and not self._prev_bad
            self._prev_bad = dropped
            return dropped, started
        dropped = self._in_bad
        started = dropped and not self._prev_bad
        self._prev_bad = dropped
        if self._in_bad:
            if self._rng.random() < self._q:
                self._in_bad = False
        else:
            if self._rng.random() < self._p:
                self._in_bad = True
        return dropped, started


class _JitterBuffer:
    """Simulated network jitter and bounded playout queue."""

    def __init__(self, jitter_ms: float, frame_ms: int, rng: np.random.Generator) -> None:
        self._jitter_ms = jitter_ms
        self._frame_ms = frame_ms
        self._rng = rng
        self._tick = 0
        self._pending: list[tuple[int, int, np.ndarray]] = []
        self._ready: deque[np.ndarray] = deque()
        self._max_buf = max(4, int(math.ceil(jitter_ms * 2.0 / frame_ms)) + 2)

    def push_pop(self, frame: np.ndarray) -> tuple[np.ndarray, float, bool, int]:
        """Queue ``frame`` with simulated transit jitter and pop the frame playable on this tick.

        Returns ``(out_frame, delay_ms, underrun, overflow_drops)``.
        """
        delay_ms = float(
            np.clip(
                self._rng.normal(self._jitter_ms, self._jitter_ms * 0.5),
                0.0,
                self._jitter_ms * 3.0,
            )
        )
        delay_ticks = int(round(delay_ms / self._frame_ms))
        heapq.heappush(self._pending, (self._tick + delay_ticks, self._tick, frame.copy()))

        overflow = 0
        while self._pending and self._pending[0][0] <= self._tick:
            _, _, arrived = heapq.heappop(self._pending)
            self._ready.append(arrived)
            if len(self._ready) > self._max_buf:
                self._ready.popleft()
                overflow += 1

        self._tick += 1
        if self._ready:
            return self._ready.popleft(), delay_ms, False, overflow
        return np.zeros(len(frame), dtype=np.float32), delay_ms, True, overflow


# --------------------------------------------------------------------------- noise generators


def _normalize_unit_rms(x: np.ndarray) -> np.ndarray:
    level = rms(x)
    if level <= 1e-12:
        return np.zeros(len(x), dtype=np.float32)
    return (x / level).astype(np.float32)


def _synth_pink_buffer(
    n: int, sample_rate: int, rng: np.random.Generator, exponent: float = 0.5
) -> np.ndarray:
    """Synthesize a circularly periodic unit-RMS 1/f^exponent noise buffer."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    freqs[0] = max(freqs[1], 1.0) if len(freqs) > 1 else 1.0
    # Attenuate DC and sub-20 Hz rumble while preserving smooth 1/f slope above 20 Hz.
    gain = np.where(freqs < 20.0, 0.0, 1.0 / np.power(freqs, exponent))
    out = np.fft.irfft(spec * gain, n=n)
    return _normalize_unit_rms(out)


def _synth_babble_buffer(
    n: int, sample_rate: int, rng: np.random.Generator, n_talkers: int = 8
) -> np.ndarray:
    """Synthesize deterministic multi-talker speech-shaped babble (unit RMS, periodic)."""
    dur_s = n / sample_rate
    t = np.arange(n, dtype=np.float64) / sample_rate
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    # Speech-band spectral weighting (peaks around 300-1400 Hz, rolls off outside 200-3400 Hz).
    f_safe = np.maximum(freqs, 1.0)
    speech_env = (
        np.exp(-0.5 * ((np.log2(f_safe / 650.0)) / 1.15) ** 2)
        * np.where((freqs >= 140.0) & (freqs <= min(3600.0, sample_rate * 0.45)), 1.0, 0.12)
    )
    speech_env[0] = 0.0

    mix = np.zeros(n, dtype=np.float64)
    for _ in range(n_talkers):
        # Independent broadband vocal source shaped into speech formants.
        raw = rng.standard_normal(n)
        f1 = float(rng.uniform(400.0, 900.0))
        f2 = float(rng.uniform(1100.0, 2300.0))
        formant = (
            1.0
            + 0.9 * np.exp(-0.5 * ((freqs - f1) / 140.0) ** 2)
            + 0.55 * np.exp(-0.5 * ((freqs - f2) / 220.0) ** 2)
        )
        voiced = np.fft.irfft(np.fft.rfft(raw) * speech_env * formant, n=n)

        # Add a gentle glottal harmonic undertone so the babble has vocal pitch structure.
        f0_cycles = int(rng.integers(max(1, int(95 * dur_s)), max(2, int(230 * dur_s))))
        f0 = f0_cycles / dur_s
        p0 = float(rng.uniform(0.0, 2.0 * math.pi))
        tone = 0.25 * np.sin(2.0 * math.pi * f0 * t + p0) + 0.15 * np.sin(
            4.0 * math.pi * f0 * t + p0 * 1.3
        )
        voice = _normalize_unit_rms(voiced).astype(np.float64) + tone * 0.35

        # Periodic syllabic and phrase amplitude modulation (integer cycles -> seamless wrap).
        syll_cycles = int(rng.integers(max(1, int(2.5 * dur_s)), max(2, int(5.5 * dur_s)) + 1))
        phrase_cycles = int(rng.integers(max(1, int(0.35 * dur_s)), max(2, int(0.85 * dur_s)) + 1))
        s_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        p_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        env = (0.55 + 0.45 * np.sin(2.0 * math.pi * (syll_cycles / dur_s) * t + s_phase)) * (
            0.68 + 0.32 * np.sin(2.0 * math.pi * (phrase_cycles / dur_s) * t + p_phase)
        )
        gain = float(rng.uniform(0.7, 1.3))
        mix += gain * voice * env
    return _normalize_unit_rms(mix)


def _synth_cafe_buffer(n: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize deterministic coffee-shop ambient noise (room rumble + distant babble + clinks)."""
    room_bed = _synth_pink_buffer(n, sample_rate, rng, exponent=0.65).astype(np.float64)
    babble = _synth_babble_buffer(n, sample_rate, rng, n_talkers=6).astype(np.float64)

    # Low-pass distant chatter slightly so the cafe feels spacious.
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    lp = 1.0 / np.sqrt(1.0 + (freqs / 2100.0) ** 4)
    distant_babble = np.fft.irfft(np.fft.rfft(babble) * lp, n=n)
    distant_babble = _normalize_unit_rms(distant_babble).astype(np.float64)

    mix = 0.62 * room_bed + 0.72 * distant_babble

    # Add sparse transient dishware/cup clinks and short ambient rustles to stress VADs.
    dur_s = n / sample_rate
    n_clinks = max(4, int(round(dur_s * 1.8)))
    nyq = sample_rate * 0.45
    for _ in range(n_clinks):
        start = int(rng.integers(0, n))
        decay_s = float(rng.uniform(0.025, 0.085))
        clink_len = min(n, max(16, int(round(decay_s * 5.0 * sample_rate))))
        tc = np.arange(clink_len, dtype=np.float64) / sample_rate
        f_ring = float(rng.uniform(1400.0, min(3600.0, nyq)))
        amp = float(rng.uniform(0.6, 1.35))
        ping = (
            amp
            * np.exp(-tc / decay_s)
            * (
                np.sin(2.0 * math.pi * f_ring * tc)
                + 0.45 * np.sin(2.0 * math.pi * min(f_ring * 1.61, nyq) * tc)
            )
        )
        idx = (start + np.arange(clink_len)) % n
        mix[idx] += ping

    return _normalize_unit_rms(mix)


class _NoiseGenerator:
    """Streaming unit-RMS noise generator supporting white, pink, babble and cafe profiles."""

    def __init__(self, profile: str, sample_rate: int, rng: np.random.Generator) -> None:
        self.profile = profile
        self._rng = rng
        self._pos = 0
        self._buf: np.ndarray | None = None
        if profile == "white":
            return
        buf_len = max(sample_rate * 12, 8000)
        if profile == "pink":
            self._buf = _synth_pink_buffer(buf_len, sample_rate, rng)
        elif profile == "babble":
            self._buf = _synth_babble_buffer(buf_len, sample_rate, rng)
        elif profile == "cafe":
            self._buf = _synth_cafe_buffer(buf_len, sample_rate, rng)
        else:
            raise ValueError(f"unknown noise profile {profile!r}")

    def next_frame(self, n: int) -> np.ndarray:
        if self._buf is None:
            return self._rng.standard_normal(n).astype(np.float32)
        buf = self._buf
        total = len(buf)
        if self._pos + n <= total:
            out = buf[self._pos : self._pos + n]
            self._pos = (self._pos + n) % total
            return out
        first = total - self._pos
        out = np.empty(n, dtype=np.float32)
        out[:first] = buf[self._pos :]
        rem = n - first
        pos = 0
        while rem > 0:
            take = min(rem, total)
            out[n - rem : n - rem + take] = buf[:take]
            pos = take % total
            rem -= take
        self._pos = pos
        return out


# --------------------------------------------------------------------------- streaming pipeline


class CallerImpairer:
    """Stateful per-call pipeline applying telephony impairments to caller frames."""

    def __init__(
        self,
        config: ImpairmentConfig,
        *,
        sample_rate: int,
        frame_ms: int = DEFAULT_FRAME_MS,
        seed: int = 0,
        speech_level_db: float = -20.0,
    ) -> None:
        self.config = config
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_len = frame_samples(sample_rate, frame_ms)
        self.speech_level_db = speech_level_db
        self.stats = ImpairmentStats()

        self._noise_rng = np.random.default_rng(seed + 1103)
        self._loss_rng = np.random.default_rng(seed + 2207)
        self._jitter_rng = np.random.default_rng(seed + 3313)

        self._noise_amp = (
            db_to_amp(speech_level_db - config.snr_db) if config.snr_db is not None else 0.0
        )
        self._noise = (
            _NoiseGenerator(config.noise_profile, sample_rate, self._noise_rng)
            if self._noise_amp > 0.0
            else None
        )
        self._hp = _Biquad.butterworth_highpass(300.0, sample_rate) if config.mulaw else None
        self._lp = (
            [
                _Biquad.butterworth_lowpass(3400.0, sample_rate),
                _Biquad.butterworth_lowpass(3400.0, sample_rate),
            ]
            if config.mulaw
            else []
        )
        self._loss = (
            _GilbertElliottLoss(config.packet_loss_pct, config.burst_loss_ms, frame_ms, self._loss_rng)
            if config.packet_loss_pct > 0.0
            else None
        )
        self._jitter = (
            _JitterBuffer(config.jitter_ms, frame_ms, self._jitter_rng) if config.jitter_ms > 0.0 else None
        )

    def _apply_mulaw_bandlimit(self, frame: np.ndarray) -> np.ndarray:
        n = len(frame)
        assert self._hp is not None
        filtered = self._hp.process(frame)
        for lp in self._lp:
            filtered = lp.process(filtered)
        narrow = (
            resample(filtered, self.sample_rate, TELEPHONY_RATE)
            if self.sample_rate != TELEPHONY_RATE
            else filtered
        )
        coded = mulaw_roundtrip(narrow)
        if self.sample_rate == TELEPHONY_RATE:
            return coded
        restored = resample(coded, TELEPHONY_RATE, self.sample_rate)
        if len(restored) == n:
            return restored
        if len(restored) > n:
            return restored[:n]
        return np.concatenate([restored, np.zeros(n - len(restored), dtype=np.float32)])

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Apply all configured impairments to one caller frame."""
        x = frame.astype(np.float32, copy=True)
        self.stats.frames_processed += 1

        if self._noise is not None and self._noise_amp > 0.0:
            x = x + (self._noise.next_frame(len(x)) * self._noise_amp).astype(np.float32)

        if self.config.mulaw:
            x = self._apply_mulaw_bandlimit(x)

        if self._jitter is not None:
            x, delay_ms, underrun, overflow = self._jitter.push_pop(x)
            self.stats.total_delay_ms += delay_ms
            if delay_ms > self.stats.max_delay_ms:
                self.stats.max_delay_ms = delay_ms
            if underrun:
                self.stats.jitter_underruns += 1
            self.stats.jitter_overflow_drops += overflow

        if self._loss is not None:
            dropped, started_burst = self._loss.next_dropped()
            if dropped:
                self.stats.frames_dropped += 1
                if started_burst:
                    self.stats.burst_events += 1
                return np.zeros(len(x), dtype=np.float32)

        return np.clip(x, -1.0, 1.0).astype(np.float32, copy=False)


def impair_audio(
    samples: np.ndarray,
    sample_rate: int,
    config: ImpairmentConfig,
    *,
    seed: int = 0,
    frame_ms: int = DEFAULT_FRAME_MS,
    speech_level_db: float = -20.0,
) -> tuple[np.ndarray, ImpairmentStats]:
    """Apply ``config`` across a full mono float32 waveform frame by frame."""
    if not config.enabled or samples.size == 0:
        return samples.astype(np.float32, copy=True), ImpairmentStats()
    impairer = CallerImpairer(
        config,
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        seed=seed,
        speech_level_db=speech_level_db,
    )
    n = impairer.frame_len
    chunks: list[np.ndarray] = []
    for start in range(0, len(samples), n):
        chunk = samples[start : start + n]
        pad = n - len(chunk)
        if pad > 0:
            chunk = np.concatenate([chunk, np.zeros(pad, dtype=np.float32)])
        out = impairer.process(chunk)
        chunks.append(out[:-pad] if pad > 0 else out)
    return np.concatenate(chunks).astype(np.float32, copy=False), impairer.stats
