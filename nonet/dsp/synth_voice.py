"""Synthetic *classical* source-filter singing voice generator (test fixture).

NONET-TVS needs a deterministic way to exercise the whole pipeline without
shipping a real singer's recording.  This module synthesises a "mock singer"
from a phone sequence using a cascaded formant synthesiser driven by a
pulse-train source — pure signal processing, no learning involved.

It is deliberately *not* part of the vocoder; it is a test/demo utility used by
``tests/`` and by ``nonet demo``.  Because every phone's formants are known
exactly, it doubles as ground truth for the unsupervised phoneme discovery
tests: we can check that the clusterer recovers roughly the phone boundaries we
generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

from ..phones import PhoneProto, phone_proto

__all__ = ["MockSingerConfig", "synthesize_phone_sequence", "synth_demo_take"]


@dataclass
class MockSingerConfig:
    sample_rate: int = 44100
    f0_base: float = 220.0       # A3
    vibrato_rate: float = 5.6    # Hz
    vibrato_depth: float = 0.18  # semitones
    vibrato_onset: float = 0.18  # seconds before vibrato kicks in
    noise_level: float = 0.003
    breathiness: float = 0.06
    seed: int = 7


def _resonator(x: np.ndarray, f: float, bw: float, sr: int) -> np.ndarray:
    r = np.exp(-np.pi * bw / sr)
    theta = 2.0 * np.pi * f / sr
    return lfilter([1.0 - r], [1.0, -2.0 * r * np.cos(theta), r * r], x)


def _formant_chain(x: np.ndarray, formants: Sequence[float], sr: int) -> np.ndarray:
    y = x
    for i, f in enumerate(formants):
        if not np.isfinite(f) or f <= 0:
            continue
        bw = 70.0 + 20.0 * i
        y = _resonator(y, f, bw, sr)
    return y


def _phone_formants(proto: PhoneProto) -> Tuple[float, float, float]:
    return proto.formants


def synthesize_phone_sequence(
    phones: Sequence[str],
    durations: Sequence[float],
    f0_curve: Optional[np.ndarray] = None,
    config: Optional[MockSingerConfig] = None,
    sample_rate: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a phone sequence with a formant synthesiser.

    Parameters
    ----------
    phones:
        ARPAbet symbols (``"pau"`` for silence).
    durations:
        Seconds per phone (same length as ``phones``).
    f0_curve:
        Optional per-sample F0 in Hz; otherwise a shaped tone at ``f0_base``
        with vibrato and a slight downward phrase contour.
    config:
        Synthesiser settings.

    Returns
    -------
    audio, f0_used:
        The rendered signal and the ground-truth per-sample F0.
    """
    cfg = config or MockSingerConfig()
    sr = sample_rate or cfg.sample_rate
    total = int(round(sum(durations) * sr))
    t = np.arange(total) / sr

    # --- global F0 with vibrato and phrase contour -------------------------
    if f0_curve is None:
        vib_gate = 1.0 - np.exp(-np.maximum(t - cfg.vibrato_onset, 0.0) / 0.25)
        vib = cfg.vibrato_depth * vib_gate * np.sin(
            2.0 * np.pi * cfg.vibrato_rate * t
        )
        contour = np.exp(-0.15 * t)  # gentle fall across the take
        f0_curve = cfg.f0_base * contour * (2.0 ** (vib / 12.0))
    f0_curve = np.asarray(f0_curve, dtype=np.float64)
    if f0_curve.shape[0] != total:
        f0_curve = np.interp(np.linspace(0, 1, total),
                             np.linspace(0, 1, f0_curve.shape[0]), f0_curve)

    # --- pulse train at period boundaries ----------------------------------
    per_samples = sr / np.maximum(f0_curve, 1e-6)
    acc = np.cumsum(1.0 / per_samples)
    idx = np.flatnonzero(np.diff(np.floor(acc)) > 0) + 1
    pulses = np.zeros(total)
    pulses[idx] = 1.0

    rng = np.random.default_rng(cfg.seed)
    voiced_src = pulses + cfg.breathiness * 0.02 * rng.standard_normal(total)

    # --- per-phone rendering ----------------------------------------------
    out = np.zeros(total)
    pos = 0
    f0_out = np.zeros(total)
    for ph, dur in zip(phones, durations):
        n = int(round(dur * sr))
        if n <= 0:
            continue
        proto = phone_proto(ph)
        seg_f0 = f0_curve[pos:pos + n]
        if ph.lower() in ("pau", "sil", "sp"):
            out[pos:pos + n] = 0.0
            f0_out[pos:pos + n] = 0.0
            pos += n
            continue
        if proto.manner in ("fricative",):
            # shaped noise in the right spectral region
            noise = rng.standard_normal(n)
            fric = _formant_chain(noise, proto.formants, sr)
            fric /= max(np.max(np.abs(fric)), 1e-9)
            out[pos:pos + n] += 0.12 * fric
            f0_out[pos:pos + n] = 0.0
        elif proto.manner in ("stop",):
            # brief burst + voicing bar
            noise = rng.standard_normal(n)
            burst = _formant_chain(noise, proto.formants, sr)
            burst /= max(np.max(np.abs(burst)), 1e-9)
            shape = np.exp(-np.arange(n) / max(1.0, 0.015 * sr))
            voiced = _formant_chain(voiced_src[pos:pos + n], proto.formants, sr)
            if np.max(np.abs(voiced)) > 0:
                voiced /= np.max(np.abs(voiced))
            out[pos:pos + n] += 0.35 * burst * shape + (
                0.25 * voiced if proto.voiced else 0.0
            )
            f0_out[pos:pos + n] = seg_f0 if proto.voiced else 0.0
        else:
            y = _formant_chain(voiced_src[pos:pos + n], proto.formants, sr)
            peak = np.max(np.abs(y))
            if peak > 0:
                y = y / peak
            if proto.manner == "nasal":
                y *= 0.7
            out[pos:pos + n] += y
            f0_out[pos:pos + n] = seg_f0
        pos += n

    # --- smooth onset/offset of each phone, global noise, normalise --------
    out = _apply_fades(out, phones, durations, sr)
    out += cfg.noise_level * rng.standard_normal(total)
    peak = np.max(np.abs(out))
    if peak > 0:
        out = 0.85 * out / peak
    return out, f0_out


def _apply_fades(
    x: np.ndarray, phones: Sequence[str], durations: Sequence[float], sr: int
) -> np.ndarray:
    """5 ms raised-cosine fades at every phone edge (avoids clicks)."""
    out = x.copy()
    fade = max(4, int(0.005 * sr))
    pos = 0
    for dur in durations:
        n = int(round(dur * sr))
        n = min(n, out.shape[0] - pos)
        if n > 2 * fade:
            w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
            out[pos:pos + fade] *= w
            out[pos + n - fade:pos + n] *= w[::-1]
        pos += n
        if pos >= out.shape[0]:
            break
    return out


#: A short "la la la" style take used by demos & tests (no lyrics needed).
DEFAULT_PHONES: Tuple[str, ...] = (
    "pau", "L", "AA", "pau", "M", "IY", "pau", "N", "AE",
    "pau", "S", "AH", "T", "pau", "R", "OW", "pau",
    "D", "EY", "pau", "V", "EH", "pau", "K", "UW",
)


def synth_demo_take(
    config: Optional[MockSingerConfig] = None,
    phones: Sequence[str] = DEFAULT_PHONES,
    phone_dur: float = 0.22,
    repetitions: int = 2,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Render a repeatable demo take (with a small per-repetition pitch shift)."""
    cfg = config or MockSingerConfig()
    seq: List[str] = []
    durs: List[float] = []
    for _rep in range(repetitions):
        for ph in phones:
            seq.append(ph)
            durs.append(phone_dur * (1.0 if ph.lower() != "pau" else 0.8))
    # vary pitch across repetitions so the singer profile has intervals
    sr = cfg.sample_rate
    total = int(round(sum(durs) * sr))
    t = np.arange(total) / sr
    vib_gate = 1.0 - np.exp(-np.maximum(t - cfg.vibrato_onset, 0.0) / 0.25)
    vib = cfg.vibrato_depth * vib_gate * np.sin(2 * np.pi * cfg.vibrato_rate * t)
    f0 = np.full(total, cfg.f0_base)
    rep_len = sum(durs) / max(repetitions, 1)
    steps = [0.0, 2.0, -1.5, 3.0, 0.0, -2.0]
    for rep in range(repetitions):
        a = int(rep * rep_len * sr)
        b = int(min(total, (rep + 1) * rep_len * sr))
        st = steps[rep % len(steps)]
        f0[a:b] = cfg.f0_base * (2.0 ** (st / 12.0))
    f0 = f0 * (2.0 ** (vib / 12.0))
    audio, f0_out = synthesize_phone_sequence(seq, durs, f0_curve=f0, config=cfg)
    return audio, f0_out, seq
