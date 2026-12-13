"""WORLD + pysptk backend (optional, bit-exact HTS-style front end).

When ``pyworld`` and ``pysptk`` are installed this backend reproduces the
standard HTS analysis chain used by open-source singing synthesisers:

* ``pyworld.harvest`` — high-quality F0 with voiced/unvoiced decisions;
* ``pyworld.cheaptrick`` — spectral envelope;
* ``pysptk.mgcep`` — mel-generalised cepstrum (alpha-warped, order 60);
* ``pyworld.d4c`` — band aperiodicity, resampled to 5 Bark bands.

At synthesis time the reverse path uses ``pysptk.mgc2sp`` (minimum phase) and
``pyworld.synthesize``, which gives WORLD's own high-quality excitation.

The backend degrades gracefully: :attr:`available` is False when the optional
packages are missing, and :func:`nonet.trainer._make_vocoder` then falls back
to the built-in numpy vocoder.  Nothing in the rest of the codebase assumes
this backend exists.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = ["WorldVocoder", "world_available"]


def world_available() -> bool:
    try:
        import pysptk  # noqa: F401
        import pyworld  # noqa: F401

        return True
    except ImportError:
        return False


class WorldVocoder:
    """pyworld + pysptk analysis/synthesis wrapper."""

    name = "world"

    def __init__(
        self,
        sample_rate: int = 44100,
        frame_period: float = 5.0,
        order: int = 60,
        bap_dim: int = 5,
        alpha: float = 0.42,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_period = float(frame_period)
        self.order = int(order)
        self.bap_dim = int(bap_dim)
        self.alpha = float(alpha)
        self._pyworld = None
        self._pysptk = None
        self.available = False
        if world_available():
            import pysptk
            import pyworld

            self._pyworld = pyworld
            self._pysptk = pysptk
            self.available = True

    # ------------------------------------------------------------------ utils
    def _require(self) -> None:
        if not self.available:
            raise RuntimeError(
                "WORLD backend requested but pyworld/pysptk are not installed. "
                "Install with: pip install 'nonet-tvs[world]'"
            )

    # -------------------------------------------------------------- analysis
    def analyze(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._require()
        pw = self._pyworld
        sptk = self._pysptk
        x = np.ascontiguousarray(x, dtype=np.float64)
        sr = self.sample_rate

        f0, t = pw.harvest(x, sr, f0_floor=55.0, f0_ceil=1100.0,
                           frame_period=self.frame_period)
        sp = pw.cheaptrick(x, f0, t, sr)
        ap = pw.d4c(x, f0, t, sr)

        # ---- mel-generalised cepstrum from the spectral envelope ----------
        mgc = sptk.mgcep(sp, self.order, self.alpha, gamma=0.0, frame_length=sp.shape[0])
        # ---- band aperiodicity (5 Bark bands) ------------------------------
        bap = self._resample_aperiodicity(ap)
        vuv = (f0 > 0).astype(np.float64)
        return f0, vuv, np.atleast_2d(mgc), bap

    def _resample_aperiodicity(self, ap: np.ndarray) -> np.ndarray:
        """WORLD full-band aperiodicity -> ``bap_dim`` log-spaced bands (dB)."""
        n_frames, n_bins = ap.shape
        sr = self.sample_rate
        2 * (n_bins - 1)
        freqs = np.linspace(0.0, sr / 2.0, n_bins)
        # 5 bands up to 13 kHz (or Nyquist, whichever is lower)
        edges = np.geomspace(100.0, min(13000.0, sr / 2.0), self.bap_dim + 1)
        out = np.empty((n_frames, self.bap_dim))
        for b in range(self.bap_dim):
            sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if not np.any(sel):
                out[:, b] = -30.0
                continue
            band = np.maximum(ap[:, sel].mean(axis=1), 1e-6)
            out[:, b] = 10.0 * np.log10(band)
        return out

    # ------------------------------------------------------------- synthesis
    def synthesize(
        self, f0: np.ndarray, mgc: np.ndarray, bap: np.ndarray,
        length: Optional[int] = None,
    ) -> np.ndarray:
        self._require()
        pw = self._pyworld
        sptk = self._pysptk
        sr = self.sample_rate

        f0 = np.asarray(f0, dtype=np.float64).ravel()
        n_frames = f0.shape[0]
        fftlen = pw.get_cheaptrick_fft_size(sr)
        n_bins = fftlen // 2 + 1

        # MGC -> power spectrum
        sp = np.empty((n_frames, n_bins))
        for i in range(n_frames):
            sp[i] = sptk.mgc2sp(mgc[i], self.alpha, 0.0, fftlen).real ** 2
        # band BAP -> full-band aperiodicity
        ap = self._expand_bap(bap, n_bins, sr, fftlen)
        y = pw.synthesize(f0, sp, ap, sr, self.frame_period)
        if length is not None:
            y = y[:length]
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1e-9:
            y = y * (0.9 / peak)
        return y

    def _expand_bap(self, bap: np.ndarray, n_bins: int, sr: int, fftlen: int) -> np.ndarray:
        n_frames = bap.shape[0]
        freqs = np.linspace(0.0, sr / 2.0, n_bins)
        edges = np.geomspace(100.0, min(13000.0, sr / 2.0), bap.shape[1] + 1)
        ap = np.ones((n_frames, n_bins))
        for b in range(bap.shape[1]):
            sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if np.any(sel):
                ap[:, sel] = np.clip(10.0 ** (bap[:, b] / 10.0), 1e-6, 1.0)[:, None]
        return np.clip(ap, 1e-6, 1.0)
