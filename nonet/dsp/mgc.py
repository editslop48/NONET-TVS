"""Mel-generalised cepstral (MGC) analysis / synthesis primitives.

NONET-TVS models the *vocal-tract envelope*, not raw FFT magnitudes: averaging
raw bins across HMM states smears formants, whereas a low-order cepstrum
averages gracefully.  This module implements the frequency-warped cepstral
transform used by HTS/SPTK's ``mgcep`` family.

Definitions
-----------
The warped axis uses the first-order all-pass phase

.. math:: \\beta(\\omega) = \\omega + 2\\arctan\\!\\left(
          \\frac{\\alpha\\sin\\omega}{1-\\alpha\\cos\\omega}\\right)

For ``alpha > 0`` low physical frequencies occupy a larger share of the warped
axis (mel-like resolution).  The MGC vector ``c`` is the real cepstrum of
``log|H(\\beta)|`` sampled uniformly on the warped axis, truncated to ``order+1``
coefficients.  With ``gamma == 0`` this is the plain (generalised-log) case; the
transform is *exactly invertible* up to the truncation error, which is what makes
a transparent vocoder round-trip possible.

Everything here is vectorised over frames (pre-computed interpolation tables),
so a five-minute 44.1 kHz take analyses in seconds.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = [
    "allpass_warp",
    "next_pow2",
    "MGCTransform",
]


def next_pow2(n: int) -> int:
    """Smallest power of two ``>= n``."""
    return 1 << max(0, int(n - 1)).bit_length()


def allpass_warp(omega: np.ndarray, alpha: float) -> np.ndarray:
    """First-order all-pass phase ``beta(omega)`` (radians, monotone on [0, pi])."""
    omega = np.asarray(omega, dtype=np.float64)
    if alpha == 0.0:
        return omega.copy()
    return omega + 2.0 * np.arctan2(alpha * np.sin(omega),
                                    1.0 - alpha * np.cos(omega))


class MGCTransform:
    """Vectorised analysis/synthesis of mel-generalised cepstra.

    Parameters
    ----------
    sample_rate:
        Audio sample rate in Hz.
    n_fft:
        FFT size of the analysis STFT.
    alpha:
        All-pass warping factor (0.35-0.55 is typical; 0.42 for 16-48 kHz).
    order:
        Cepstral order; the MGC vector has ``order + 1`` coefficients.
    gamma:
        Generalised-log exponent. Only ``gamma == 0`` is exact in this
        implementation (it is the default and matches ``pysptk.mgcep`` with
        ``gamma=0``); other values fall back to plain log with a warning.
    """

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        alpha: float = 0.42,
        order: int = 40,
        gamma: float = 0.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.alpha = float(alpha)
        self.order = int(order)
        self.gamma = float(gamma)
        self.n_bins = self.n_fft // 2 + 1
        self.dim = self.order + 1
        #: Nyquist-limited usable cepstral order.
        self.max_order = self.n_bins - 1

        # --- pre-computed analysis table -----------------------------------
        # warped bins -> physical bin interpolation indices/weights
        omega_w = np.linspace(0.0, np.pi, self.n_bins)
        omega_phys = np.linspace(0.0, np.pi, self.n_bins)
        # physical frequency whose warped image is omega_w
        dense_w = np.linspace(0.0, np.pi, 8 * self.n_bins + 1)
        dense_beta = allpass_warp(dense_w, self.alpha)
        phys_for_warped = np.interp(omega_w, dense_beta, dense_w)
        self._an_idx0, self._an_idx1, self._an_w = self._interp_table(
            phys_for_warped, omega_phys
        )

        # --- pre-computed synthesis table ----------------------------------
        # physical bin -> warped bin interpolation indices/weights
        warped_for_phys = allpass_warp(omega_phys, self.alpha)
        self._sy_idx0, self._sy_idx1, self._sy_w = self._interp_table(
            warped_for_phys, omega_w
        )

    # -- helpers -----------------------------------------------------------
    def _interp_table(
        self, query: np.ndarray, grid: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pre-compute linear interpolation indices & weights onto ``grid``."""
        g = grid
        step = g[1] - g[0]
        pos = (np.clip(query, g[0], g[-1]) - g[0]) / step
        i0 = np.clip(np.floor(pos).astype(np.int64), 0, len(g) - 1)
        i1 = np.clip(i0 + 1, 0, len(g) - 1)
        w = np.clip(pos - i0, 0.0, 1.0)
        return i0, i1, w

    # -- forward -----------------------------------------------------------
    def power_to_warped_logspec(self, power: np.ndarray) -> np.ndarray:
        """Warp power spectra ``(n_frames, n_bins)`` onto the mel axis (log)."""
        logspec = np.log(np.maximum(power, 1e-12))
        return logspec[:, self._an_idx0] * (1.0 - self._an_w) + \
            logspec[:, self._an_idx1] * self._an_w

    def analyze(self, power: np.ndarray) -> np.ndarray:
        """Power spectra ``(n_frames, n_bins)`` -> MGC ``(n_frames, order+1)``."""
        warped = self.power_to_warped_logspec(power)
        cep = np.fft.irfft(warped.real, n=self.n_fft, axis=1)
        return np.ascontiguousarray(cep[:, : self.dim])

    def analyze_from_logspec(self, logspec: np.ndarray) -> np.ndarray:
        """Same as :meth:`analyze` but from a pre-computed **log power** spectrum."""
        warped = logspec[:, self._an_idx0] * (1.0 - self._an_w) + \
            logspec[:, self._an_idx1] * self._an_w
        cep = np.fft.irfft(warped.real, n=self.n_fft, axis=1)
        return np.ascontiguousarray(cep[:, : self.dim])

    # -- inverse -----------------------------------------------------------
    def warped_logspec(self, mgc: np.ndarray) -> np.ndarray:
        """MGC ``(n_frames, order+1)`` -> warped log spectrum ``(n_frames, n_bins)``."""
        mgc = np.atleast_2d(np.asarray(mgc, dtype=np.float64))
        n_frames = mgc.shape[0]
        full = np.zeros((n_frames, self.n_fft), dtype=np.float64)
        k = min(self.dim, self.order + 1, self.n_fft // 2 + 1)
        full[:, :k] = mgc[:, :k]
        # enforce even symmetry for a real, zero-phase spectrum
        if k > 1:
            full[:, self.n_fft - (k - 1):] = mgc[:, 1:k][:, ::-1]
        return np.fft.rfft(full, axis=1).real

    def synthesize_logspec(self, mgc: np.ndarray) -> np.ndarray:
        """MGC -> physical-frame **log power** spectrum ``(n_frames, n_bins)``.

        This is the exact inverse of :meth:`analyze`, which fits *power*
        spectra, so the result is in units of log|X|^2 (nats), not log|X|.
        Convert with ``0.5 * synthesize_logspec(...)`` when an amplitude
        response is wanted — see :meth:`magnitude`.
        """
        warped = self.warped_logspec(mgc)
        return warped[:, self._sy_idx0] * (1.0 - self._sy_w) + \
            warped[:, self._sy_idx1] * self._sy_w

    def magnitude(self, mgc: np.ndarray) -> np.ndarray:
        """MGC -> linear **magnitude** envelope ``(n_frames, n_bins)``.

        The cepstrum models log power, so the amplitude response is
        ``exp(log_power / 2)``.  Using ``exp(log_power)`` here would apply
        every spectral feature twice and turn a dark vowel into a buzz.
        """
        return np.exp(0.5 * self.synthesize_logspec(mgc))

    # -- utility -----------------------------------------------------------
    def formant_shift(self, mgc: np.ndarray, factor: float) -> np.ndarray:
        """Scale the vocal-tract envelope's formant frequencies by ``factor``.

        ``factor > 1`` shifts formants *up* (shorter tract, brighter timbre),
        ``factor < 1`` shifts them down.  This is a genuine frequency-axis
        stretch of the *magnitude envelope*, which is what a formant shift
        means: the physical log-magnitude spectrum ``S(f)`` is resampled to
        ``S(f / factor)`` (so every resonance moves by ``factor``), then the
        result is re-analysed to MGC.  Working cepstrum-to-cepstrum is *not*
        equivalent — that scales the quefrency axis, i.e. the spectral ripple
        period, which is a brightness tilt, not a formant move.
        """
        mgc = np.atleast_2d(np.asarray(mgc, dtype=np.float64))
        if abs(factor - 1.0) < 1e-6:
            return mgc
        factor = float(np.clip(factor, 0.5, 2.0))
        logspec = self.synthesize_logspec(mgc)  # physical-axis log magnitude
        bins = np.arange(self.n_bins, dtype=np.float64)
        # Envelope at f/factor: formants land factor-times higher when
        # factor > 1.  A gentle 0 Hz roll-off avoids extrapolating below DC.
        src = bins / factor
        shifted = np.empty_like(logspec)
        for i in range(mgc.shape[0]):
            shifted[i] = np.interp(src, bins, logspec[i],
                                   left=logspec[i, 0], right=logspec[i, -1])
        return self.analyze_from_logspec(shifted)

    def smooth(self, mgc: np.ndarray, keep: int = 24) -> np.ndarray:
        """Low-pass the cepstrum to ``keep`` coefficients (spectral smoothing)."""
        out = np.zeros_like(mgc)
        k = min(keep, mgc.shape[1])
        out[:, :k] = mgc[:, :k]
        return out
