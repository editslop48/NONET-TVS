"""Frame-level auxiliary features for segmentation and phone discovery.

These are *not* part of the trained acoustic model (which uses MGC/F0/BAP);
they drive the acoustic-only front end:

* energy (dB) & spectral flux — syllable nuclei & phone boundary cues
* zero-crossing rate — fricative vs sonorant separation
* MFCCs — clustering input
* F1/F2/F3 via LPC root-solving — timbre-to-ARPAbet anchoring
* HNR — breathiness / voicing quality

All implemented with NumPy/SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.optimize import least_squares

__all__ = [
    "FrameFeatures",
    "mel_filterbank",
    "power_spectrogram",
    "mfcc",
    "lpc",
    "lpc_formants",
    "zero_crossing_rate",
    "spectral_centroid",
    "cepstral_formants",
    "fit_formants",
    "harmonic_envelope",
    "deripple_power",
]


@dataclass
class FrameFeatures:
    """Container for the auxiliary feature streams (all ``(n_frames, ...)``)."""

    energy_db: np.ndarray
    zcr: np.ndarray
    spectral_flux: np.ndarray
    centroid: np.ndarray
    mfcc: np.ndarray
    formants: np.ndarray  # (n_frames, 3) F1, F2, F3 (Hz); NaN where unreliable
    hnr_db: np.ndarray


def _frames(x: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    n = x.shape[0]
    n_frames = 1 + max(0, (n - 1) // hop)
    pad = np.concatenate([np.zeros(frame_length // 2), x,
                          np.zeros(frame_length // 2 + hop)])
    idx = np.arange(n_frames)[:, None] * hop + np.arange(frame_length)[None, :]
    return pad[idx]


def power_spectrogram(
    x: np.ndarray, n_fft: int, hop: int, window: str = "hann"
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(power, frames)``-shaped power spectrum and the raw frames."""
    x = np.asarray(x, dtype=np.float64).ravel()
    frames = _frames(x, n_fft, hop)
    if window == "hann":
        win = np.hanning(n_fft)
    elif window == "hamming":
        win = np.hamming(n_fft)
    elif window == "blackman":
        win = np.blackman(n_fft)
    else:
        win = np.ones(n_fft)
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    power = spec.real**2 + spec.imag**2
    return power, frames


def zero_crossing_rate(frames: np.ndarray) -> np.ndarray:
    """Mean absolute sign change per frame, normalised to 0..1."""
    s = np.signbit(frames)
    changes = np.abs(np.diff(s.astype(np.int8), axis=1)).mean(axis=1)
    return changes


def mel_filterbank(
    n_filters: int, n_fft: int, sample_rate: int, fmin: float = 40.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Triangular mel filterbank matrix ``(n_filters, n_fft//2+1)``."""
    fmax = fmax if fmax is not None else sample_rate / 2.0
    def mel(f: "np.ndarray | float") -> "np.ndarray | float":
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def imel(m: "np.ndarray | float") -> "np.ndarray | float":
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(mel(fmin), mel(fmax), n_filters + 2)
    hz = imel(mels)
    bins = np.clip(np.floor((n_fft + 1) * hz / sample_rate).astype(int),
                   0, n_fft // 2)
    fb = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        lo, ctr, hi = bins[m - 1], bins[m], bins[m + 1]
        if ctr == lo:
            ctr = lo + 1
        if hi == ctr:
            hi = ctr + 1
        for k in range(lo, min(ctr, fb.shape[1])):
            fb[m - 1, k] = (k - lo) / max(1, ctr - lo)
        for k in range(ctr, min(hi, fb.shape[1])):
            fb[m - 1, k] = (hi - k) / max(1, hi - ctr)
    return fb


def mfcc(
    power: np.ndarray, sample_rate: int, n_fft: int, n_mels: int = 40,
    n_cep: int = 20,
) -> np.ndarray:
    """MFCCs ``(n_frames, n_cep)`` from a power spectrogram."""
    fb = mel_filterbank(n_mels, n_fft, sample_rate)
    energies = np.maximum(power @ fb.T, 1e-12)
    logmel = np.log(energies)
    dct_mat = _dct_matrix(n_mels, n_cep)
    return logmel @ dct_mat.T


def _dct_matrix(n_in: int, n_out: int) -> np.ndarray:
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    mat = np.cos(np.pi * k * (2 * n + 1) / (2.0 * n_in))
    mat[0] *= 1.0 / np.sqrt(2.0)
    return mat * np.sqrt(2.0 / n_in)


def lpc(frames: np.ndarray, order: int = 18, preemph: float = 0.97) -> np.ndarray:
    """LPC coefficients ``(n_frames, order+1)`` via autocorrelation + Levinson.

    ``a[0] == 1``; the prediction filter is ``A(z) = 1 + sum a_k z^-k``.
    """
    x = np.empty_like(frames)
    x[:, 0] = frames[:, 0]
    x[:, 1:] = frames[:, 1:] - preemph * frames[:, :-1]
    x = x * np.hamming(frames.shape[1])[None, :]

    nfft = 1 << int(np.ceil(np.log2(2 * frames.shape[1])))
    spec = np.fft.rfft(x, n=nfft, axis=1)
    r = np.fft.irfft(spec.real**2 + spec.imag**2, n=nfft, axis=1)
    r = r[:, : order + 1]
    r[:, 0] *= 1.0 + 1e-9  # ridge to avoid singular Toeplitz
    out = np.zeros((frames.shape[0], order + 1))
    out[:, 0] = 1.0
    for i in range(frames.shape[0]):
        try:
            a = solve_toeplitz(r[i, :order], -r[i, 1: order + 1])
        except Exception:
            continue
        out[i, 1:] = a
    return out


def lpc_formants(
    lpc_coeffs: np.ndarray, sample_rate: int, max_formants: int = 3
) -> np.ndarray:
    """Root-solve LPC polynomials for F1/F2/F3 estimates.

    Returns ``(n_frames, max_formants)`` in Hz; ``NaN`` where a formant could not
    be resolved confidently (broad / missing roots).
    """
    n_frames, p1 = lpc_coeffs.shape
    out = np.full((n_frames, max_formants), np.nan)
    nyq = sample_rate / 2.0
    for i in range(n_frames):
        a = lpc_coeffs[i]
        if not np.all(np.isfinite(a)) or a[0] != 1.0:
            continue
        roots = np.roots(a)
        roots = roots[np.imag(roots) > 1e-6]
        if roots.size == 0:
            continue
        ang = np.angle(roots)
        freqs = ang * sample_rate / (2.0 * np.pi)
        # formant bandwidth via pole radius
        bw = -0.5 * (sample_rate / np.pi) * np.log(np.maximum(np.abs(roots), 1e-9))
        ok = (freqs > 90.0) & (freqs < nyq * 0.98) & (bw < 400.0)
        freqs = np.sort(freqs[ok])
        if freqs.size:
            out[i, : min(max_formants, freqs.size)] = freqs[:max_formants]
    return out


def _formant_filter_logmag(
    freqs: np.ndarray, params: np.ndarray, sample_rate: int
) -> np.ndarray:
    """Log-magnitude (dB) of a 3-resonator cascade plus tilt & gain."""
    f1, bw1, f2, bw2, f3, bw3, gain, tilt = params
    z = np.exp(-2j * np.pi * freqs / sample_rate)
    H = gain * np.ones_like(freqs, dtype=complex)
    for f, bw in ((f1, bw1), (f2, bw2), (f3, bw3)):
        r = np.exp(-np.pi * bw / sample_rate)
        th = 2.0 * np.pi * f / sample_rate
        H *= (1.0 - r) / (1.0 - 2.0 * r * np.cos(th) * z + r * r * z * z)
    H *= np.exp(-tilt * freqs / (sample_rate / 2.0))
    return 20.0 * np.log10(np.abs(H) + 1e-12)


def fit_formants(
    power: np.ndarray,
    f0: np.ndarray,
    sample_rate: int,
    n_formants: int = 3,
    smooth_bins: int = 21,
    max_frames: int = 400,
) -> np.ndarray:
    """Robust formant estimation by **parametric spectral fitting**.

    A cascade of ``n_formants`` two-pole resonators plus a tilt and gain is
    fitted (non-linear least squares) to the long-term average spectrum of the
    voiced frames.  Because the model is smooth by construction, the harmonic
    comb cannot bias individual peak picks: the fit explains the harmonics as
    the *envelope* that generates them.  This is markedly more accurate than
    band-limited peak picking when F1 and F2 sit a few harmonics apart, which
    is exactly the neighbourhood of central vowels.

    Returns ``(n_formants,)`` in Hz, plus NaN where nothing could be fitted.
    """
    power = np.asarray(power, dtype=np.float64)
    f0 = np.asarray(f0).ravel()
    n_frames, n_bins = power.shape
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    voiced = f0[:n_frames] > 0
    idx = np.flatnonzero(voiced)
    if idx.size == 0:
        idx = np.arange(n_frames)
    if idx.size > max_frames:
        idx = idx[np.linspace(0, idx.size - 1, max_frames).astype(int)]
    # median over frames is robust to level changes; smooth to kill comb
    avg = np.median(power[idx], axis=0) if idx.size > 3 else power[idx].mean(axis=0)
    logdb = 10.0 * np.log10(avg + 1e-14)
    if smooth_bins > 1:
        k = np.hanning(smooth_bins)
        k /= k.sum()
        logdb = np.convolve(logdb, k, mode="same")
    sel = (freqs > 180.0) & (freqs < min(4300.0, sample_rate / 2.0))
    x = freqs[sel]
    y = logdb[sel]

    # init from band-limited peak picks so the optimiser starts nearby
    bands = ((200.0, 1150.0), (700.0, 2800.0), (1300.0, 4200.0))
    init: List[float] = []
    for bi in range(n_formants):
        lo_hz, hi_hz = bands[bi] if bi < len(bands) else (150.0, 4200.0)
        m = (freqs >= lo_hz) & (freqs <= hi_hz)
        init.append(float(freqs[m][np.argmax(logdb[m])]) if np.any(m) else 500.0 * (bi + 1))
    init += [120.0] * n_formants
    p0 = init + [0.0, 0.0]
    [150.0] + [40.0] * n_formants + [0.0, -3.0]
    [0.0] * (n_formants + 1)
    # build interleaved bounds (f, bw, f, bw, ...)
    lb: List[float] = []
    ub: List[float] = []
    f_lows = (150.0, 600.0, 1200.0)
    f_highs = (1250.0, 3000.0, 4300.0)
    for bi in range(n_formants):
        lb += [f_lows[bi] if bi < len(f_lows) else 150.0, 40.0]
        ub += [f_highs[bi] if bi < len(f_highs) else 4300.0, 400.0]
    lb += [-40.0, -3.0]
    ub += [40.0, 3.0]
    try:
        res = least_squares(
            lambda p: _formant_filter_logmag(x, p, sample_rate) - y,
            p0, bounds=(lb, ub), max_nfev=180, xtol=1e-6,
        )
        params = res.x
    except Exception:  # pragma: no cover - numerical edge case
        return np.array(init[:n_formants], dtype=np.float64)
    return np.array([params[2 * i] for i in range(n_formants)], dtype=np.float64)


def spectral_centroid(power: np.ndarray, sample_rate: int, n_fft: int) -> np.ndarray:
    """Energy-weighted mean frequency per frame (Hz)."""
    freqs = np.linspace(0.0, sample_rate / 2.0, power.shape[1])
    tot = np.maximum(power.sum(axis=1), 1e-12)
    return (power @ freqs) / tot


def harmonic_envelope(
    power: np.ndarray,
    f0: np.ndarray,
    sample_rate: int,
    n_fft: int,
    smooth_bins: int = 61,
) -> np.ndarray:
    """Smooth spectral envelope from harmonic-peak heights (log domain).

    Steps per voiced frame:

    1. sample the log power at each harmonic frequency ``k * F0``;
    2. linearly interpolate those samples across the full band (this already
       removes the valley ripple, because only peak heights exist now);
    3. smooth with a wide Hann kernel (~300 Hz at 44.1 kHz) to melt the
       residual comb, leaving formant humps.

    The peak *positions* move from the 220 Hz harmonic grid onto the true
    formant frequencies, which is exactly what formant tracking needs.
    """
    power = np.asarray(power, dtype=np.float64)
    f0 = np.asarray(f0).ravel()
    n_frames, n_bins = power.shape
    if f0.shape[0] < n_frames:
        f0 = np.concatenate([f0, np.zeros(n_frames - f0.shape[0])])
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    bin_hz = sample_rate / float(n_fft)
    if smooth_bins % 2 == 0:
        smooth_bins += 1
    kernel = np.hanning(max(3, smooth_bins))
    kernel /= kernel.sum()
    out = np.zeros_like(power)
    for t in range(n_frames):
        logp = np.log(np.maximum(power[t], 1e-14))
        f0f = float(f0[t])
        if f0f <= 0:
            env = np.convolve(logp, kernel, mode="same")
        else:
            k = np.arange(1, int(np.floor((sample_rate / 2.0) / f0f)) + 1)
            hb = np.round(k * f0f / bin_hz).astype(np.int64)
            hb = hb[(hb >= 0) & (hb < n_bins)]
            hb = np.unique(hb)
            if hb.size < 3:
                env = np.convolve(logp, kernel, mode="same")
            else:
                env = np.interp(freqs, freqs[hb], logp[hb],
                                left=logp[hb[0]], right=logp[hb[-1]])
                env = np.convolve(env, kernel, mode="same")
        out[t] = env
    return out


def deripple_power(
    power: np.ndarray, f0: np.ndarray, sample_rate: int, n_fft: int,
    smooth_bins: int = 61,
) -> np.ndarray:
    """Power-domain wrapper around :func:`harmonic_envelope`."""
    return np.exp(harmonic_envelope(power, f0, sample_rate, n_fft, smooth_bins))


def cepstral_formants(
    power: np.ndarray,
    sample_rate: int,
    n_fft: int,
    n_formants: int = 3,
    lifter: int = 40,
    f0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate F1..F3 by *cepstral* envelope peak picking.

    LPC root solving is elegant but fragile on short, breathy or noisy
    segments: a single spurious pole with a wide bandwidth can mask F1
    entirely.  Liftering the real cepstrum to a low order gives a smooth,
    guaranteed-positive envelope; its lowest strong peaks above ~150 Hz are
    the formants.  This is the classic alternative and behaves much better on
    five-millisecond frames in a statistical-analysis context.
    """
    power = np.asarray(power, dtype=np.float64)
    if f0 is not None:
        power = deripple_power(power, f0, sample_rate, n_fft)
    n_frames, n_bins = power.shape
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    logspec = np.log(np.maximum(power, 1e-12))
    cep = np.fft.irfft(logspec, n=n_fft, axis=1)
    # keep the low quefrency (envelope), zero the rest
    keep = min(lifter, n_fft // 2 - 1)
    lifter_win = np.zeros(n_fft)
    lifter_win[0] = 1.0
    lifter_win[1:keep] = 1.0
    lifter_win[-keep:] = 1.0
    env = np.fft.rfft(cep * lifter_win[None, :], axis=1).real
    out = np.full((n_frames, n_formants), np.nan)
    lo = int(np.searchsorted(freqs, 150.0))
    hi = int(np.searchsorted(freqs, min(4000.0, sample_rate / 2.0 * 0.9)))
    for t in range(n_frames):
        seg = env[t, lo:hi]
        if seg.size < 3:
            continue
        peaks = []
        for i in range(1, seg.size - 1):
            if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]:
                peaks.append((seg[i], i + lo))
        if not peaks:
            continue
        # strongest peaks in frequency order, then pick the first `n_formants`
        # Formants live in restricted frequency bands; picking the strongest
        # peak in each band is far more reliable than global peak picking,
        # which happily returns three harmonics of the same formant.
        bands = ((200.0, 1100.0), (700.0, 2700.0), (1300.0, 4000.0))
        chosen: List[float] = []
        for bi in range(n_formants):
            lo_hz, hi_hz = bands[bi] if bi < len(bands) else (150.0, 4000.0)
            bi_lo = int(np.searchsorted(freqs, lo_hz))
            bi_hi = int(np.searchsorted(freqs, hi_hz))
            # respect the previous formant's frequency (monotone ordering)
            if chosen:
                bi_lo = max(bi_lo, int(np.searchsorted(freqs, chosen[-1] + 100.0)))
            if bi_hi <= bi_lo:
                continue
            seg_band = env[t, bi_lo:bi_hi]
            k = int(np.argmax(seg_band))
            chosen.append(float(freqs[bi_lo + k]))
            out[t, bi] = chosen[-1]
    return out
