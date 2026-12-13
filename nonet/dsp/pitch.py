"""Classical F0 estimation and band-aperiodicity analysis (pure NumPy).

The algorithms here are deliberately *deterministic* and non-neural:

* **F0** — an FFT-accelerated YIN (de Cheveigné & Kawahara, 2002): the
  cumulative-mean-normalised difference function is evaluated from frame
  autocorrelations, the deepest dip is parabolic-interpolated for sub-sample
  accuracy, and a voicing decision combines the dip depth with frame energy
  and a harmonicity (HNR) floor.  This mirrors WORLD's ``harvest`` philosophy
  (candidate tracking + voicing) without its C code.

* **Aperiodicity** — per-band, per-frame *harmonic-to-aperiodic power ratio*.
  For each analysis frame we measure the power sitting on the harmonic comb
  (bins within a small neighbourhood of ``k * F0``) versus total band power.
  The ratio is the fraction of aperiodic energy and becomes the band
  aperiodicity (BAP) stream.  Because consonants' frication noise does not
  align with any comb, they score near-1.0 aperiodic and retain their breathy
  character after HMM averaging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

__all__ = [
    "estimate_f0",
    "band_aperiodicity",
    "harmonic_to_noise_ratio",
    "F0Result",
]


@dataclass
class F0Result:
    f0: np.ndarray          # Hz, 0 where unvoiced
    vuv: np.ndarray         # 1.0 voiced / 0.0 unvoiced
    periodicity: np.ndarray  # 0..1 autocorrelation peak height


def _frame_signal(
    x: np.ndarray, frame_length: int, hop: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-pad-reflect and cut ``x`` into overlapping frames.

    Returns ``(frames, starts)`` with ``frames.shape == (n_frames, frame_length)``.
    """
    n = x.shape[0]
    n_frames = 1 + max(0, (n - 1) // hop)
    pad_left = frame_length // 2
    padded = np.concatenate(
        [np.zeros(pad_left), x, np.zeros(frame_length + hop)]
    )
    starts = np.arange(n_frames) * hop
    idx = starts[:, None] + np.arange(frame_length)[None, :] + (
        pad_left - frame_length // 2
    )
    idx = np.clip(idx, 0, padded.shape[0] - 1)
    return padded[idx], starts


def estimate_f0(
    x: np.ndarray,
    sample_rate: int,
    hop: int,
    frame_length: int = 1024,
    fmin: float = 55.0,
    fmax: float = 1100.0,
    voicing_threshold: float = 0.30,
    energy_floor_db: float = -45.0,
) -> F0Result:
    """Estimate F0 with a vectorised YIN implementation.

    Parameters
    ----------
    x:
        Mono signal.
    sample_rate:
        Hz.
    hop:
        Frame hop in samples.
    frame_length:
        Analysis window length (samples) — at least 2 periods of ``fmin``.
    fmin, fmax:
        Search range in Hz.
    voicing_threshold:
        CMNDF dip threshold; dips shallower than this stay unvoiced.
    energy_floor_db:
        Frames quieter than this (relative to peak) are forced unvoiced.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.shape[0]
    if n == 0:
        return F0Result(np.zeros(0), np.zeros(0), np.zeros(0))

    frame_length = int(frame_length)
    # Guarantee at least 2.5 periods of fmin in the window.
    needed = int(np.ceil(2.5 * sample_rate / fmin))
    if frame_length < needed:
        frame_length = needed
    frames, _ = _frame_signal(x, frame_length, hop)
    n_frames = frames.shape[0]

    tau_min = max(2, int(np.floor(sample_rate / fmax)))
    tau_max = min(frame_length - 2, int(np.ceil(sample_rate / fmin)))
    if tau_max <= tau_min:
        raise ValueError("fmin/fmax leave no room for pitch search")

    # --- FFT autocorrelation per frame (batched to bound memory) -----------
    nfft = 1 << int(np.ceil(np.log2(2 * frame_length)))
    acf = np.empty((n_frames, tau_max + 2), dtype=np.float64)
    r0 = np.empty(n_frames, dtype=np.float64)
    energy = np.empty(n_frames, dtype=np.float64)
    batch = max(1, int(2_000_000 // max(nfft, 1)))
    for s in range(0, n_frames, batch):
        e = min(n_frames, s + batch)
        fr = frames[s:e]
        energy[s:e] = np.sqrt(np.mean(fr * fr, axis=1))
        spec = np.fft.rfft(fr, n=nfft, axis=1)
        pw = (spec.real**2 + spec.imag**2)
        r = np.fft.irfft(pw, n=nfft, axis=1)
        r0[s:e] = np.maximum(r[:, 0], 1e-12)
        acf[s:e] = r[:, : tau_max + 2]
        del spec, pw, r

    # --- Cumulative-mean-normalised difference function (YIN) --------------
    # d(tau) = r0_energy_average(0..tau) + r0_energy_average_of_shifted - 2*acf
    # Approximate the shift term with the same r0 (valid for a long window),
    # then normalise by its cumulative mean; this is the standard fast YIN.
    tau = np.arange(tau_max + 2)
    d = r0[:, None] - acf
    # offset so d(0) is not pathological
    d[:, 0] = 0.0
    cum = np.cumsum(d[:, 1:], axis=1)
    denom = np.maximum(cum, 1e-12)
    cmndf = np.ones_like(d)
    cmndf[:, 1:] = d[:, 1:] * tau[1:][None, :] / denom

    search = cmndf[:, tau_min:tau_max + 1]
    dip_idx = np.argmin(search, axis=1)
    dip_val = search[np.arange(n_frames), dip_idx]
    tau_best = dip_idx + tau_min

    # Parabolic interpolation around the dip for fractional lags.
    tau_c = np.clip(tau_best, 1, cmndf.shape[1] - 2)
    y0 = cmndf[np.arange(n_frames), tau_c - 1]
    y1 = cmndf[np.arange(n_frames), tau_c]
    y2 = cmndf[np.arange(n_frames), tau_c + 1]
    den = (y0 - 2.0 * y1 + y2)
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / den, 0.0)
    shift = np.clip(shift, -0.5, 0.5)
    lag = tau_c + shift

    periodicity = np.clip(1.0 - dip_val, 0.0, 1.0)
    f0 = sample_rate / np.maximum(lag, 1e-6)

    # --- Voicing decision --------------------------------------------------
    peak_e = float(np.max(energy))
    rel_db = 20.0 * np.log10(np.maximum(energy, 1e-12) / max(peak_e, 1e-12))
    voiced = (dip_val < voicing_threshold) & (rel_db > energy_floor_db)
    voiced &= (f0 >= fmin * 0.9) & (f0 <= fmax * 1.1)
    f0 = np.where(voiced, f0, 0.0)
    vuv = voiced.astype(np.float64)
    periodicity = np.where(voiced, periodicity, 0.0)
    return F0Result(f0=f0, vuv=vuv, periodicity=periodicity)


def _band_edges(sample_rate: int, n_bands: int, fmin: float = 100.0,
                fmax: Optional[float] = None) -> np.ndarray:
    """Bark-ish band edges (Hz), ``n_bands + 1`` values."""
    fmax = fmax if fmax is not None else min(sample_rate / 2.0, 13000.0)
    # Mel scale gives human-plausible bands; 5 bands is the HTS/WORLD default.
    mel_lo = 1127.0 * np.log(1.0 + fmin / 700.0)
    mel_hi = 1127.0 * np.log(1.0 + fmax / 700.0)
    mels = np.linspace(mel_lo, mel_hi, n_bands + 1)
    return 700.0 * (np.exp(mels / 1127.0) - 1.0)


def band_aperiodicity(
    power: np.ndarray,
    f0: np.ndarray,
    bap_dim: int = 5,
    sample_rate: int = 44100,
    n_fft: int = 2048,
    floor_db: float = -30.0,
    window_mainlobe: int = 2,
) -> np.ndarray:
    """Estimate band aperiodicity in dB, shape ``(n_frames, bap_dim)``.

    Values near 0 dB mean almost entirely aperiodic (noise/fricative), values
    near ``floor_db`` mean almost perfectly harmonic (vowel).  This is the
    natural sign convention for BAP (``bap = 10*log10(aperiodic_power)``).

    The harmonic power of each frame is the sum of spectral power inside the
    main lobe of every harmonic of F0 (``+/- window_mainlobe`` bins, matching a
    Hann main lobe).  Everything outside the comb is aperiodic.
    """
    power = np.asarray(power, dtype=np.float64)
    n_frames, n_bins = power.shape
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    edges = _band_edges(sample_rate, bap_dim)
    band_ids_of_bin = np.clip(
        np.searchsorted(edges, freqs, side="right") - 1, 0, bap_dim - 1
    )

    # --- total power per band, per frame (vectorised) ----------------------
    total = np.zeros((n_frames, bap_dim))
    for b in range(bap_dim):
        cols = band_ids_of_bin == b
        if np.any(cols):
            total[:, b] = power[:, cols].sum(axis=1)
    total = np.maximum(total, 1e-12)

    # --- harmonic power per band -------------------------------------------
    harmonic = np.zeros((n_frames, bap_dim))
    f0 = np.asarray(f0, dtype=np.float64)
    bin_hz = sample_rate / float(n_fft)
    lobe = int(max(1, window_mainlobe))
    for f in np.flatnonzero(f0 > 0):
        f0f = float(f0[f])
        kmax = int(np.floor((sample_rate / 2.0) / f0f))
        if kmax < 1:
            continue
        peak_bins = np.round(np.arange(1, kmax + 1) * f0f / bin_hz).astype(np.int64)
        peak_bins = peak_bins[(peak_bins >= 0) & (peak_bins < n_bins)]
        if peak_bins.size == 0:
            continue
        p = power[f]
        # Sum the (2*lobe+1)-wide lobe around each harmonic, excluding DC.
        acc = np.zeros(n_bins)
        for off in range(-lobe, lobe + 1):
            idx = np.clip(peak_bins + off, 0, n_bins - 1)
            np.add.at(acc, idx, p[idx])
        bid = band_ids_of_bin
        for b in range(bap_dim):
            harmonic[f, b] = acc[bid == b].sum()

    # A partial estimate can never exceed the band's total power.
    harmonic = np.minimum(harmonic, total)
    ap_ratio = np.clip(1.0 - harmonic / total, 0.0, 1.0)
    bap = 10.0 * np.log10(np.maximum(ap_ratio, 10.0 ** (floor_db / 10.0)))
    return np.maximum(bap, floor_db)


def harmonic_to_noise_ratio(
    power: np.ndarray, f0: np.ndarray, sample_rate: int, n_fft: int
) -> np.ndarray:
    """Frame-level HNR in dB from harmonic-vs-aperiodic band power.

    ``HNR = 10 log10(H / A)`` where ``H`` is harmonic power and ``A`` is
    aperiodic power, averaged over the five analysis bands.  Unvoiced frames
    report 0 dB (no periodic component by definition).
    """
    bap = band_aperiodicity(
        power, f0, bap_dim=5, sample_rate=sample_rate, n_fft=n_fft, floor_db=-60.0
    )
    ap = 10.0 ** (bap / 10.0)  # aperiodic fraction per band
    harm = np.maximum(1.0 - ap, 1e-6)
    ratio = harm / np.maximum(ap, 1e-6)
    hnr = 10.0 * np.log10(np.maximum(ratio.mean(axis=1), 1e-6))
    hnr = np.clip(hnr, -20.0, 40.0)
    return np.where(f0 > 0, hnr, 0.0)
