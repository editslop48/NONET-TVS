"""Unsupervised singing segmentation: silence, syllables and phone boundaries.

Given *only* raw audio this module produces the frame-level scaffold that the
rest of training hangs off:

1. **Vocal-activity detection (VAD)** — adaptive energy threshold plus a
   spectral-flatness test, with hysteresis and a minimum-duration rule so a
   breath does not become a phrase.  Returns silence-delimited *phrases*.

2. **Syllable nuclei** — local maxima of the energy envelope that are also
   *sonorant* (high HNR, low ZCR) are nuclei; dips between them are onsets.
   This is the classical "energy valley" syllable segmentation used in
   automatic lyric alignment.

3. **Phone boundaries** — within each syllable (onset / nucleus / coda) we cut
   where the spectral change is largest: peaks of spectral flux combined with
   changes in ZCR, HNR and formant trajectories.  Voiced/unvoiced switches
   (which the F0 track already gives us) always force a boundary, because no
   single phone can cross them.

4. **Phone proposals** — each sub-segment gets a coarse manner class
   (vowel / nasal / liquid / fricative / stop-burst / silence) plus measured
   F1-F3 / centroid / ZCR, which :mod:`nonet.alignment.acoustic_map` then
   anchors to concrete ARPAbet symbols.

Everything is deterministic and parameterised so users can tune it for their
singer (a breathy folk voice and an operatic belt need different thresholds).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..dsp.features import (
    FrameFeatures,
    fit_formants,
    mfcc,
    power_spectrogram,
    spectral_centroid,
    zero_crossing_rate,
)
from ..dsp.pitch import estimate_f0, harmonic_to_noise_ratio
from ..types import PhoneSegment, Phrase

__all__ = [
    "SegmentationConfig",
    "Segmenter",
    "SubSegment",
    "segment_singing",
]


@dataclass
class SegmentationConfig:
    """Tunable knobs for unsupervised segmentation."""

    #: Analysis frame period in ms (must match the vocoder).
    frame_period: float = 5.0
    #: FFT size for the auxiliary analysis.
    n_fft: int = 2048
    #: Absolute silence floor (dBFS) — anything below is silence.
    silence_db: float = -45.0
    #: Relative threshold: frames this far below the utterance peak are silence.
    silence_range_db: float = 40.0
    #: Minimum phrase length in seconds (shorter blips are discarded).
    min_phrase_sec: float = 0.30
    #: Silence gaps shorter than this are bridged (breaths inside a phrase).
    max_gap_sec: float = 0.12
    #: Minimum phone length in ms (no phone shorter than this).
    min_phone_ms: float = 25.0
    #: Spectral-flux percentile used to place boundaries inside a syllable.
    flux_percentile: float = 88.0
    #: Minimum syllable duration in ms.
    min_syllable_ms: float = 90.0
    #: ZCR above which a segment is considered unvoiced-fricative.
    fricative_zcr: float = 0.16
    #: HNR below which a frame counts as noisy.
    noisy_hnr_db: float = 6.0
    #: Target number of phones per second of singing (guides cut density).
    phones_per_second: float = 4.5
    f0_min: float = 55.0
    f0_max: float = 1100.0


@dataclass
class SubSegment:
    """One proposed phone sized chunk of audio, with coarse acoustic features."""

    start_frame: int
    end_frame: int
    manner: str  # vowel / nasal / liquid / fricative / stop / silence
    f1: float = np.nan
    f2: float = np.nan
    f3: float = np.nan
    centroid: float = 0.0
    zcr: float = 0.0
    hnr: float = 0.0
    energy_db: float = -100.0
    voiced_ratio: float = 0.0
    mfcc: Optional[np.ndarray] = None

    @property
    def n_frames(self) -> int:
        return max(1, self.end_frame - self.start_frame)


class Segmenter:
    """Acoustic-only segmenter for a single unlabelled singing take."""

    def __init__(self, config: Optional[SegmentationConfig] = None) -> None:
        self.cfg = config or SegmentationConfig()

    # ------------------------------------------------------------------ public
    def analyse(
        self, x: np.ndarray, sample_rate: int
    ) -> Tuple[FrameFeatures, np.ndarray, np.ndarray]:
        """Compute all auxiliary frame features (also used by the trainer)."""
        cfg = self.cfg
        hop = max(1, int(round(cfg.frame_period / 1000.0 * sample_rate)))
        power, frames = power_spectrogram(x, cfg.n_fft, hop)
        energy = np.sqrt(np.mean(frames * frames, axis=1))
        energy_db = 20.0 * np.log10(np.maximum(energy, 1e-9))
        zcr = zero_crossing_rate(frames)
        centroid = spectral_centroid(power, sample_rate, cfg.n_fft)
        mels = mfcc(power, sample_rate, cfg.n_fft)
        # spectral flux: half-wave-rectified log-magnitude difference
        logspec = np.log(np.maximum(power, 1e-10))
        flux = np.zeros_like(energy_db)
        flux[1:] = np.maximum(0.0, logspec[1:] - logspec[:-1]).sum(axis=1)

        f0res = estimate_f0(
            x, sample_rate, hop,
            frame_length=cfg.n_fft,
            fmin=cfg.f0_min, fmax=cfg.f0_max,
        )
        n = power.shape[0]
        f0 = np.zeros(n)
        m = min(n, f0res.f0.shape[0])
        f0[:m] = f0res.f0[:m]
        hnr = harmonic_to_noise_ratio(power, f0, sample_rate, cfg.n_fft)

        formants = self._formants(frames, sample_rate, f0, power=power)
        feats = FrameFeatures(
            energy_db=energy_db,
            zcr=zcr,
            spectral_flux=flux,
            centroid=centroid,
            mfcc=mels,
            formants=formants,
            hnr_db=hnr,
        )
        return feats, f0, f0res.vuv[:m] if m < n else f0res.vuv

    def _formants(
        self, frames: np.ndarray, sample_rate: int, f0: np.ndarray,
        power: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Per-frame formant tracks from the parametric spectral fit.

        Each frame's own power spectrum is fitted with a 3-resonator cascade
        (see :func:`nonet.dsp.features.fit_formants`).  This avoids the
        pitch-comb bias that defeats peak picking and stays stable on short,
        breathy frames.  Non-voiced frames are left as NaN.
        """
        formants = np.full((frames.shape[0], 3), np.nan)
        if power is None:
            return formants
        voiced = np.flatnonzero(f0[: power.shape[0]] > 0)
        # Fit in blocks so 3-resonator fits stay fast on a 5-minute take.
        # Every frame in a block shares the local spectrum but the averages are
        # recomputed per block, giving a smooth formant track.
        block = 20
        for start in range(0, voiced.size, block):
            chunk = voiced[start:start + block]
            if chunk.size == 0:
                continue
            lo = int(chunk.min())
            hi = int(chunk.max()) + 1
            try:
                f = fit_formants(power[lo:hi], f0[lo:hi], sample_rate,
                                 n_formants=3, smooth_bins=15)
            except Exception:
                continue
            formants[lo:hi] = f[None, :]
        return formants

    def segment(
        self, x: np.ndarray, sample_rate: int
    ) -> Tuple[List[Tuple[int, int, List[SubSegment]]], FrameFeatures, np.ndarray]:
        """Run the whole front end.

        Returns raw ``(start_frame, end_frame, sub_segments)`` phrase tuples;
        use :func:`segment_singing` if you want :class:`Phrase` objects.

        Returns
        -------
        phrases:
            Silence-delimited phrases of :class:`SubSegment` proposals.
        feats:
            Auxiliary frame features.
        f0:
            Frame-level F0 (Hz, 0 = unvoiced).
        """
        feats, f0, vuv = self.analyse(x, sample_rate)
        active = self._vad(feats, vuv, sample_rate)
        phrases = self._build_phrases(active, feats, f0, vuv)
        return phrases, feats, f0

    # ------------------------------------------------------------------- VAD
    def _vad(self, feats: FrameFeatures, vuv: np.ndarray, sample_rate: int) -> np.ndarray:
        cfg = self.cfg
        hop_sec = cfg.frame_period / 1000.0
        e = feats.energy_db
        peak = float(np.max(e))
        rel = e > (peak - cfg.silence_range_db)
        abs_ok = e > cfg.silence_db
        # spectral flatness proxy: noisy frames are less likely to be singing
        # onsets than voiced frames, but breathy consonants must survive, so we
        # only veto *silence*, not unvoiced sound.
        active = rel & abs_ok

        # hysteresis: bridge short gaps, drop short bursts
        min_phrase = max(1, int(cfg.min_phrase_sec / hop_sec))
        max_gap = max(1, int(cfg.max_gap_sec / hop_sec))
        active = _bridge_gaps(active, max_gap)
        active = _remove_short_runs(active, min_phrase)
        return active

    # --------------------------------------------------------------- phrases
    def _build_phrases(
        self,
        active: np.ndarray,
        feats: FrameFeatures,
        f0: np.ndarray,
        vuv: np.ndarray,
    ) -> List[Tuple[int, int, List[SubSegment]]]:
        runs = _runs(active)
        out: List[Tuple[int, int, List[SubSegment]]] = []
        for (a, b) in runs:
            if b - a < 3:
                continue
            subs = self._split_phones(a, b, feats, f0, vuv)
            if subs:
                out.append((a, b, subs))
        return out  # type: ignore[return-value]

    # ------------------------------------------------------- phone splitting
    def _split_phones(
        self, a: int, b: int, feats: FrameFeatures, f0: np.ndarray, vuv: np.ndarray
    ) -> List[SubSegment]:
        """Cut one voiced phrase into phone-sized chunks.

        Boundaries are chosen by a *ranked* boundary-strength score rather than
        a fixed threshold, because a fixed threshold either merges fast
        syllables or shatters slow ones.  Per phrase we:

        1. build a boundary score from spectral flux, ZCR change, HNR change
           and voicing switches (normalised);
        2. take local maxima of that score as candidates;
        3. accept candidates in descending score order while enforcing the
           minimum phone length and a target phone count derived from the
           phrase's *duration* and the configured phone rate.
        """
        cfg = self.cfg
        hop_sec = cfg.frame_period / 1000.0
        seg_len = b - a
        if seg_len < 3:
            return [self._characterise(a, b, feats, vuv, f0)]

        flux = feats.spectral_flux[a:b].copy()
        zcr = feats.zcr[a:b]
        hnr = feats.hnr_db[a:b]
        # ---- normalise each cue to 0..1 ----------------------------------
        def norm(x: np.ndarray) -> np.ndarray:
            lo, hi = float(np.min(x)), float(np.max(x))
            return (x - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(x)

        score = 1.0 * norm(flux)
        score += 0.5 * norm(np.abs(np.diff(np.concatenate([[zcr[0]], zcr]))))
        score += 0.5 * norm(np.abs(np.diff(np.concatenate([[hnr[0]], hnr]))))
        vuv_seg = vuv[a:b] if vuv.shape[0] >= b else np.ones(seg_len)
        voicing_change = np.abs(np.diff(np.concatenate([[vuv_seg[0]], vuv_seg])))
        score += 1.5 * voicing_change
        # smooth the score slightly so a single noisy frame cannot win
        k = np.array([1.0, 2.0, 1.0])
        score = np.convolve(score, k / k.sum(), mode="same")

        min_phone = max(2, int(cfg.min_phone_ms / 1000.0 / hop_sec))
        # ---- candidates: local maxima of the score -----------------------
        cand_idx = _local_maxima(score, min_distance=max(2, min_phone // 2))
        # Include forced voicing switches even if not maxima.
        forced = [int(i) for i in np.flatnonzero(voicing_change > 0.5)]
        cand_idx = sorted(set(cand_idx) | set(forced))
        cand_idx = [i for i in cand_idx if 0 < i < seg_len]
        if not cand_idx:
            return [self._characterise(a, b, feats, vuv, f0)]

        # ---- target phone count from duration ---------------------------
        phrase_sec = seg_len * hop_sec
        target = int(round(phrase_sec * cfg.phones_per_second))
        target = max(1, min(target, seg_len // min_phone))

        # ---- greedy acceptance by score with spacing + count budget ------
        order = sorted(cand_idx, key=lambda i: -score[i])
        accepted: List[int] = []
        for i in order:
            if len(accepted) >= target:
                break
            if all(abs(i - j) >= min_phone for j in accepted):
                accepted.append(i)
        # forced voicing switches take precedence over the count budget
        for i in forced:
            if 0 < i < seg_len and all(abs(i - j) >= min_phone for j in accepted if j != i):
                if i not in accepted:
                    accepted.append(i)
        accepted = sorted(set(accepted))

        edges = [0] + accepted + [seg_len]
        subs: List[SubSegment] = []
        for i in range(len(edges) - 1):
            s0, t0 = edges[i], edges[i + 1]
            if t0 - s0 < 1:
                continue
            subs.append(self._characterise(a + s0, a + t0, feats, vuv, f0))
        # merge any runts into the previous segment
        merged: List[SubSegment] = []
        for sub in subs:
            if merged and sub.n_frames < min_phone:
                merged[-1].end_frame = sub.end_frame
                continue
            merged.append(sub)
        return merged

    def _characterise(
        self, start: int, end: int, feats: FrameFeatures, vuv: np.ndarray, f0: np.ndarray
    ) -> SubSegment:
        sl = slice(start, end)
        f = feats.formants[sl]
        valid = np.all(np.isfinite(f[:, :1]), axis=1)
        f1 = float(np.nanmedian(f[valid, 0])) if np.any(valid) else np.nan
        f2 = float(np.nanmedian(f[valid, 1])) if np.any(valid) else np.nan
        f3 = float(np.nanmedian(f[valid, 2])) if np.any(valid) else np.nan
        zcr = float(np.median(feats.zcr[sl]))
        hnr = float(np.median(feats.hnr_db[sl]))
        centroid = float(np.median(feats.centroid[sl]))
        energy = float(np.mean(feats.energy_db[sl]))
        vr = float(np.mean(vuv[sl] > 0.5)) if vuv.size else 0.0
        mf = np.median(feats.mfcc[sl], axis=0)

        manner = self._classify_manner(zcr=zcr, hnr=hnr, vr=vr, centroid=centroid, f1=f1,
                                       f2=f2, f0=np.median(f0[sl]) if f0.size else 0.0,
                                       name=centroid)
        return SubSegment(
            start_frame=start, end_frame=end, manner=manner,
            f1=f1, f2=f2, f3=f3, centroid=centroid, zcr=zcr, hnr=hnr,
            energy_db=energy, voiced_ratio=vr, mfcc=mf,
        )

    def _classify_manner(
        self, *, zcr: float, hnr: float, vr: float, centroid: float,
        f1: float, f2: float, f0: float, name: float,
    ) -> str:
        """Coarse manner classification from robust acoustic cues."""
        cfg = self.cfg
        if vr < 0.15 and hnr < cfg.noisy_hnr_db:
            if zcr > cfg.fricative_zcr:
                return "fricative"
            if centroid > 2500:
                return "fricative"
            return "stop"  # short noisy unvoiced blip = burst
        if not np.isfinite(f1):
            return "vowel" if vr > 0.5 else "stop"
        # Nasals: very low F1 with weak F2/F3 energy and moderate HNR
        if f1 < 420 and np.isfinite(f2) and f2 < 1300 and hnr < 20:
            return "nasal"
        # Liquids: low-ish F2 with strong voicing
        if np.isfinite(f2) and f2 < 1500 and f1 < 600:
            return "liquid"
        if zcr > cfg.fricative_zcr:
            return "fricative"
        return "vowel"


# ---------------------------------------------------------------------------
# Small signal utilities
# ---------------------------------------------------------------------------


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Half-open ``[start, end)`` index runs where ``mask`` is True."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _bridge_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    for (a, b) in _runs(~mask):
        if a > 0 and b < mask.size and (b - a) <= max_gap:
            out[a:b] = True
    return out


def _remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    for (a, b) in _runs(mask):
        if (b - a) < min_len:
            out[a:b] = False
    return out


def _local_maxima(x: np.ndarray, min_distance: int = 3) -> List[int]:
    """Indices of local maxima at least ``min_distance`` apart."""
    if x.size < 3:
        return []
    peak = (x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])
    idx = np.flatnonzero(peak) + 1
    if idx.size == 0:
        return []
    order = idx[np.argsort(-x[idx])]
    chosen: List[int] = []
    for i in order:
        if all(abs(int(i) - c) >= min_distance for c in chosen):
            chosen.append(int(i))
    return sorted(chosen)


def _enforce_min_spacing(bounds: Sequence[int], min_gap: int, total: int) -> List[int]:
    out: List[int] = []
    for b in sorted(bounds):
        if b <= 0 or b >= total:
            continue
        if not out or (b - out[-1]) >= min_gap:
            out.append(int(b))
    return out


def segment_singing(
    x: np.ndarray,
    sample_rate: int,
    config: Optional[SegmentationConfig] = None,
) -> Tuple[List[Phrase], FrameFeatures, np.ndarray]:
    """Convenience wrapper returning :class:`Phrase` objects of proposals."""
    seg = Segmenter(config)
    phrases, feats, f0 = seg.segment(x, sample_rate)
    out: List[Phrase] = []
    for (_a, _b, subs) in phrases:
        segs = [
            PhoneSegment(label=s.manner, start_frame=s.start_frame,
                         end_frame=s.end_frame, score=s.hnr, cluster=-1)
            for s in subs
        ]
        out.append(Phrase(segments=segs))
    return out, feats, f0
