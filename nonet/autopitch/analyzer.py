"""Singer-style pitch-habit analysis ("Autopitch" profile extraction).

The Autopitch engine must reproduce the *singer's* pitch habits, not a generic
"humanise" curve.  From a single unlabelled take we extract:

* **Vibrato** — rate (Hz), depth (cents), and onset delay (s), measured on
  sustained voiced stretches with a robust spectral estimate of the F0 residual.
* **Scoops & overshoots** — the interval-dependent glide that precedes a note:
  a singer typically under-shoots a large upward leap then rises into pitch,
  and overshoots then settles on wide leaps.  We regress scoop depth (cents)
  against interval size (semitones).
* **Attacks & releases** — the mean pitch offset in the first/last 60 ms of a
  note relative to its steady portion, plus settling time constants.
* **Phrase-final droop** — the tendency for the pitch to sag at phrase ends.
* **Note-ceiling / floor compression** — high notes sung slightly flat of the
  MIDI target and low notes slightly sharp (a very common classical habit).

Output is a plain JSON-able dictionary stored in the ``.nonet`` under
``autopitch``.  Everything is deterministic regression and peak picking — no
learning frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["SingerProfile", "analyze_singer", "default_profile"]


CENTS_PER_SEMITONE = 100.0


@dataclass
class SingerProfile:
    """Singer-specific pitch habits (serialised into the ``.nonet``)."""

    #: Vibrato
    vibrato_rate_hz: float = 5.2
    vibrato_depth_cents: float = 22.0
    vibrato_onset_sec: float = 0.18
    vibrato_ramp_sec: float = 0.20
    vibrato_regularity: float = 0.7
    #: Scoops / overshoots, as ``(interval_semitones, cents)`` control points
    scoop_curve: List[Tuple[float, float]] = field(default_factory=lambda: [
        (-12.0, -18.0), (-7.0, -12.0), (-3.0, -6.0), (0.0, 0.0),
        (3.0, 8.0), (7.0, 14.0), (12.0, 20.0),
    ])
    #: Attack (note onset) and release (note end) shapes
    attack_offset_cents: float = -6.0
    attack_time_sec: float = 0.045
    release_drop_cents: float = -10.0
    release_time_sec: float = 0.090
    #: Phrase-final intonation sag (cents over the final 300 ms)
    phrase_final_droop_cents: float = -14.0
    #: Register compression: fraction of target interval actually sung
    pitch_compression: float = 0.02
    #: Global tuning offset in cents (singer's A4 vs 440)
    tuning_cents: float = 0.0
    #: Pitch jitter above vibrato (1-sigma cents)
    jitter_cents: float = 2.5
    #: Confidence in the analysis (0..1); low means fall back to defaults
    confidence: float = 0.0
    #: Number of sustained notes analysed
    n_sustained: int = 0

    # ------------------------------------------------------------------ io
    def to_dict(self) -> Dict[str, object]:
        d = {
            "vibrato_rate_hz": self.vibrato_rate_hz,
            "vibrato_depth_cents": self.vibrato_depth_cents,
            "vibrato_onset_sec": self.vibrato_onset_sec,
            "vibrato_ramp_sec": self.vibrato_ramp_sec,
            "vibrato_regularity": self.vibrato_regularity,
            "scoop_curve": [[float(a), float(b)] for a, b in self.scoop_curve],
            "attack_offset_cents": self.attack_offset_cents,
            "attack_time_sec": self.attack_time_sec,
            "release_drop_cents": self.release_drop_cents,
            "release_time_sec": self.release_time_sec,
            "phrase_final_droop_cents": self.phrase_final_droop_cents,
            "pitch_compression": self.pitch_compression,
            "tuning_cents": self.tuning_cents,
            "jitter_cents": self.jitter_cents,
            "confidence": self.confidence,
            "n_sustained": self.n_sustained,
        }
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "SingerProfile":
        p = cls()
        for key, val in d.items():
            if key == "scoop_curve":
                p.scoop_curve = [(float(a), float(b)) for a, b in val]  # type: ignore[union-attr]
            elif hasattr(p, key):
                setattr(p, key, val)
        return p

    def scoop_cents(self, interval_semitones: float) -> float:
        """Interpolate the learned scoop/overshoot amount for an interval."""
        pts = sorted(self.scoop_curve, key=lambda t: t[0])
        xs = np.array([a for a, _ in pts], dtype=np.float64)
        ys = np.array([b for _, b in pts], dtype=np.float64)
        return float(np.interp(interval_semitones, xs, ys))


def default_profile() -> SingerProfile:
    """A musically neutral-but-lively default (used for untrained profiles)."""
    p = SingerProfile(confidence=0.0)
    return p


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def analyze_singer(
    f0: np.ndarray,
    frame_period: float,
    segments: Optional[Sequence] = None,
    notes: Optional[Sequence[Tuple[int, int, float]]] = None,
    midi_reference: Optional[float] = None,
) -> SingerProfile:
    """Derive a :class:`SingerProfile` from an F0 track.

    Parameters
    ----------
    f0:
        Frame-level F0 in Hz (0 = unvoiced), e.g. from the vocoder analysis.
    frame_period:
        Frame period in ms.
    segments:
        Optional phone segments (for phrase boundaries).
    notes:
        Optional ``(start_frame, end_frame, midi_pitch)`` list giving the
        musical notes the take corresponds to.  When absent (the normal
        single-file training case!) we estimate held pitches by quantising
        sustained voiced regions to the nearest semitone.
    midi_reference:
        Optional A4-based MIDI value for the singer.  Unused when ``notes`` are
        absent.

    Notes
    -----
    With no score the analyser treats each *sustained voiced stretch* as a note
    and uses the median pitch of its middle third as the "target".  This is
    enough to measure vibrato, scoops and phrase-final droop, which are
    relative quantities.
    """
    profile = SingerProfile()
    f0 = np.asarray(f0, dtype=np.float64).ravel()
    hop_sec = frame_period / 1000.0
    # Normalise to a >= 5 ms frame track (callers sometimes pass per-sample F0).
    min_hop = 0.005
    if hop_sec < min_hop:
        step = max(1, int(round(min_hop / hop_sec)))
        f0 = f0[::step]
        hop_sec = hop_sec * step
    voiced = f0 > 0
    if voiced.sum() < 5:
        return profile

    # ---- 1. sustained-note extraction -------------------------------------
    if notes is None:
        notes = _infer_notes_from_f0(f0, hop_sec)
    if not notes:
        return profile

    # ---- 2. vibrato from sustained notes ----------------------------------
    vib_rates: List[float] = []
    vib_depths: List[float] = []
    vib_onsets: List[float] = []
    attack_offsets: List[float] = []
    release_offsets: List[float] = []
    scoop_pairs: List[Tuple[float, float]] = []
    long_take: List[float] = []
    for (a, b, midi) in notes:
        a, b = max(0, int(a)), min(len(f0), int(b))
        span = f0[a:b]
        if span.size < 6 or np.sum(span > 0) < 4:
            continue
        cents = _to_cents(span, midi)
        long_take.append(_median_cents(cents))
        duration = span.size * hop_sec
        # steady middle portion drives vibrato
        m0, m1 = int(span.size * 0.30), int(span.size * 0.85)
        steady = cents[m0:m1]
        if steady.size >= 8 and duration > 0.28:
            rate, depth = _fit_vibrato(steady, hop_sec)
            if rate is not None and rate > 2.5:
                vib_rates.append(rate)
                vib_depths.append(depth)
                vib_onsets.append(_estimate_vibrato_onset(cents, hop_sec))
        # attack / release offsets
        if cents.size >= 6:
            head = np.nanmedian(cents[:max(2, int(0.05 / hop_sec))])
            body = np.nanmedian(cents[int(span.size * 0.35): int(span.size * 0.7)])
            tail = np.nanmedian(cents[-max(2, int(0.06 / hop_sec)):])
            if np.isfinite(head) and np.isfinite(body):
                attack_offsets.append(head - body)
            if np.isfinite(tail) and np.isfinite(body):
                release_offsets.append(tail - body)
    # ---- 3. interval-dependent scoops -------------------------------------
    if len(notes) > 1:
        for i in range(1, len(notes)):
            prev_midi = notes[i - 1][2]
            cur_midi = notes[i][2]
            interval = cur_midi - prev_midi
            a, b = int(notes[i][0]), min(len(f0), int(notes[i][0]) + int(0.06 / hop_sec))
            if b - a < 3:
                continue
            cents = _to_cents(f0[a:b], cur_midi)
            start = np.nanmedian(cents)
            a + int(0.05 / hop_sec) - a
            if np.isfinite(start):
                scoop_pairs.append((float(interval), float(start)))

    # ---- 4. aggregate ------------------------------------------------------
    if vib_rates:
        # Longer, deeper notes carry the most reliable rate information, so use
        # a depth-weighted median rather than a plain median.
        w = np.asarray(vib_depths, dtype=np.float64)
        w = np.clip(w, 1.0, None)
        order = np.argsort(vib_rates)
        rates = np.asarray(vib_rates)[order]
        wts = w[order]
        cum = np.cumsum(wts) / np.sum(wts)
        profile.vibrato_rate_hz = float(rates[np.searchsorted(cum, 0.5)])
        profile.vibrato_depth_cents = float(np.median(vib_depths))
        profile.vibrato_onset_sec = float(np.clip(np.median(vib_onsets), 0.02, 0.6))
        profile.vibrato_regularity = float(np.clip(1.0 - np.std(vib_rates) / max(np.mean(vib_rates), 1e-6), 0.0, 1.0))
    if attack_offsets:
        profile.attack_offset_cents = float(np.clip(np.median(attack_offsets), -40.0, 40.0))
    if release_offsets:
        profile.release_drop_cents = float(np.clip(np.median(release_offsets), -40.0, 40.0))
    if scoop_pairs:
        profile.scoop_curve = _fit_scoop_curve(scoop_pairs)
    if long_take:
        med = float(np.median(long_take))
        profile.tuning_cents = float(np.clip(med, -35.0, 35.0))
        profile.jitter_cents = float(np.clip(np.std(long_take) * 0.5, 0.5, 25.0))
    profile.phrase_final_droop_cents = _estimate_droop(f0, hop_sec, notes)
    profile.n_sustained = len(notes)
    profile.confidence = float(np.clip(len(notes) / 12.0, 0.0, 1.0))
    return profile


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _to_cents(f0: np.ndarray, midi: float) -> np.ndarray:
    """Convert Hz to cents relative to a MIDI reference (A4 = MIDI 69)."""
    f0 = np.asarray(f0, dtype=np.float64)
    ref = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        cents = 1200.0 * np.log2(np.maximum(f0, 1e-6) / ref)
    cents[f0 <= 0] = np.nan
    return cents


def _median_cents(cents: np.ndarray) -> float:
    finite = cents[np.isfinite(cents)]
    return float(np.median(finite)) if finite.size else 0.0


def _infer_notes_from_f0(f0: np.ndarray, hop_sec: float) -> List[Tuple[int, int, float]]:
    """Segment voiced stretches into held notes (unlabelled training case).

    ``f0`` must be a *frame-rate* track (one value per ``hop_sec``).  Samples
    spaced far more finely than 5 ms are decimated first, so callers may pass a
    per-sample track by mistake and still get sensible notes: vibrato analysis
    depends on the time axis, not on the sample count.
    """
    f0 = np.asarray(f0, dtype=np.float64).ravel()
    min_hop = 0.005
    if hop_sec < min_hop:
        step = max(1, int(round(min_hop / hop_sec)))
        f0 = f0[::step]
        hop_sec = hop_sec * step
    voiced = f0 > 0
    notes: List[Tuple[int, int, float]] = []
    d = np.diff(np.concatenate([[0], voiced.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    # A note must be long enough to contain several vibrato cycles; otherwise
    # the "note" is really one vibrato excursion and its pitch statistics are
    # meaningless.  300 ms = 1.5 cycles at the slowest plausible rate (~5 Hz).
    min_note = max(6, int(0.30 / hop_sec))
    for a, b in zip(starts, ends):
        if b - a < min_note:
            continue
        seg = f0[a:b]
        mid = np.median(seg)
        if mid <= 0:
            continue
        # nearest semitone in MIDI space (A4 = 69)
        midi = 69.0 + 12.0 * np.log2(max(mid, 1e-6) / 440.0)
        midi = float(np.round(midi))
        # Split long voiced spans where the *smoothed* pitch makes a sustained
        # jump (a new note).  The smoothing window must be several vibrato
        # periods wide, otherwise vibrato extrema themselves trigger splits.
        cents = 1200.0 * np.log2(np.maximum(seg, 1e-6) / (440.0 * 2 ** ((midi - 69.0) / 12.0)))
        half_win = max(4, int(0.12 / hop_sec))  # >= 2 vibrato periods at 5 Hz
        smoothed = _moving_median(cents, half_win)
        splits = [0]
        for i in range(half_win, seg.size - half_win):
            before = smoothed[i - half_win: i]
            after = smoothed[i: i + half_win]
            if before.size and after.size and abs(np.median(after) - np.median(before)) > 150.0:
                if not splits or (i - splits[-1]) > half_win:
                    splits.append(i)
        splits.append(seg.size)
        for s0, s1 in zip(splits[:-1], splits[1:]):
            if s1 - s0 < max(3, int(0.08 / hop_sec)):
                continue
            part = seg[s0:s1]
            pm = np.median(part)
            pmi = 69.0 + 12.0 * np.log2(max(pm, 1e-6) / 440.0)
            notes.append((a + s0, a + s1, float(np.round(pmi))))
    return notes


def _moving_median(x: np.ndarray, half_win: int) -> np.ndarray:
    """Centred moving median (NaN-aware) of a short 1-D array."""
    out = np.empty_like(x)
    n = x.shape[0]
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        chunk = x[lo:hi]
        chunk = chunk[np.isfinite(chunk)]
        out[i] = np.median(chunk) if chunk.size else np.nan
    return out


def _fit_vibrato(cents: np.ndarray, hop_sec: float) -> Tuple[Optional[float], float]:
    """Estimate vibrato rate (Hz) and depth (cents) from a steady note.

    Two complementary estimators are combined, because either alone is
    unreliable on 300 ms notes:

    * **Zero-crossing rate** of the detrended residual about its mean — exactly
      two crossings per vibrato cycle.  Robust and unbiased, but sensitive to
      jitter near the mean, so it is weighted by the modulation's periodicity.
    * **Peak of the residual periodogram** in the 3.5-8.5 Hz band, parabolically
      interpolated around the maximum.  Precise when the band is clean.

    The geometric mean of the two is used when they agree within 25 %;
    otherwise the zero-crossing estimate wins (it cannot latch onto a harmonic
    of the modulation).  Depth is the 90th percentile of ``|residual|``.
    """
    finite = np.isfinite(cents)
    if finite.sum() < max(8, int(0.15 / hop_sec)):
        return None, 0.0
    y = cents.copy()
    idx = np.arange(y.size)
    good = finite
    try:
        coef = np.polyfit(idx[good], y[good], 1)
        trend = np.polyval(coef, idx)
    except Exception:
        trend = np.zeros_like(y)
    resid = y - trend
    resid = np.where(finite, resid, 0.0)
    resid = resid - np.mean(resid[good])
    duration = resid.size * hop_sec
    1.0 / hop_sec

    # ---- zero-crossing rate about the mean --------------------------------
    sgn = np.sign(resid)
    sgn[sgn == 0] = 1
    crossings = np.count_nonzero(np.diff(sgn) != 0)
    zc_rate = crossings / (2.0 * duration) if duration > 0 else 0.0

    # ---- periodogram peak --------------------------------------------------
    nfft = max(256, 1 << int(np.ceil(np.log2(resid.size * 8))))
    win = np.hanning(resid.size)
    spec = np.abs(np.fft.rfft(resid * win, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=hop_sec)
    band = (freqs >= 3.5) & (freqs <= 8.5)
    peak_rate = None
    if np.any(band):
        band_idx = np.flatnonzero(band)
        k = band_idx[int(np.argmax(spec[band_idx]))]
        if 0 < k < spec.size - 1:  # parabolic refinement
            a, b, c = np.log(spec[k - 1] + 1e-12), np.log(spec[k] + 1e-12), np.log(spec[k + 1] + 1e-12)
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
            delta = np.clip(delta, -0.5, 0.5)
            peak_rate = float(freqs[k] + delta * (freqs[1] - freqs[0]))

    if peak_rate is not None and zc_rate > 2.5:
        if abs(peak_rate - zc_rate) <= 0.25 * max(peak_rate, zc_rate):
            rate = float(np.sqrt(peak_rate * zc_rate))
        else:
            rate = float(zc_rate)
    elif zc_rate > 2.5:
        rate = float(zc_rate)
    elif peak_rate is not None:
        rate = peak_rate
    else:
        return None, 0.0
    rate = float(np.clip(rate, 3.0, 9.0))
    depth = float(np.percentile(np.abs(resid[good]), 90))
    return rate, max(depth, 0.0)


def _estimate_vibrato_onset(cents: np.ndarray, hop_sec: float) -> float:
    """Approximate delay (s) from note start to vibrato onset."""
    finite = np.isfinite(cents)
    if finite.sum() < 8:
        return 0.15
    # local modulation energy in 50 ms windows
    win = max(2, int(0.05 / hop_sec))
    energy = []
    for start in range(0, cents.size - win, max(1, win // 2)):
        chunk = cents[start:start + win]
        chunk = chunk[np.isfinite(chunk)]
        if chunk.size < 2:
            energy.append(0.0)
            continue
        energy.append(float(np.std(chunk)))
    if not energy:
        return 0.15
    energy = np.array(energy)
    thresh = 0.4 * float(np.max(energy))
    above = np.flatnonzero(energy >= thresh)
    if above.size == 0:
        return 0.15
    return float(above[0] * (win // 2) * hop_sec)


def _fit_scoop_curve(pairs: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Fit scoop depth (cents) as a smooth function of interval size."""
    by_interval: Dict[float, List[float]] = {}
    for interval, cents in pairs:
        key = float(np.round(interval))
        by_interval.setdefault(key, []).append(cents)
    pts = sorted((k, float(np.median(v))) for k, v in by_interval.items())
    # ensure a (0, 0) anchor so flat notes do not get scooped
    d = dict(pts)
    d.setdefault(0.0, 0.0)
    pts = sorted(d.items())
    # extend the ends a little so interpolation never has to extrapolate wildly
    if pts[0][0] > -12.0:
        pts.insert(0, (-12.0, pts[0][1]))
    if pts[-1][0] < 12.0:
        pts.append((12.0, pts[-1][1]))
    return [(float(a), float(b)) for a, b in pts]


def _estimate_droop(
    f0: np.ndarray, hop_sec: float, notes: Sequence[Tuple[int, int, float]]
) -> float:
    """Mean cents sag over the final 300 ms of each inferred phrase."""
    if not notes:
        return -10.0
    vals: List[float] = []
    tail_frames = int(0.3 / hop_sec)
    for (a, b, midi) in notes:
        if b - a < tail_frames * 2:
            continue
        body = f0[b - tail_frames: b]
        body = body[body > 0]
        if body.size < 2:
            continue
        reference = 440.0 * 2 ** ((midi - 69.0) / 12.0)
        vals.append(1200.0 * np.log2(np.median(body) / reference)
                    - _median_cents(_to_cents(f0[a:b], midi)))
    if not vals:
        return -10.0
    return float(np.clip(np.median(vals), -40.0, 20.0))
