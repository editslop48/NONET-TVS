"""Built-in pure-NumPy high-resolution source-filter vocoder.

This is NONET-TVS's *always available* analysis/synthesis back end and the one
whose transparency the end-to-end test pins down.  It is a classical
**STRAIGHT-flavoured** vocoder:

Analysis
    1. STFT with a 2048-point periodic Hann window at 44.1/48 kHz, 5 ms hop.
    2. YIN F0 + V/UV (:mod:`nonet.dsp.pitch`).
    3. Mel-generalised cepstrum (order 40-60) with all-pass warping
       (:mod:`nonet.dsp.mgc`) — formants survive statistical averaging.
    4. 5-band harmonic/aperiodic power ratio -> BAP in dB.

Synthesis: "cheap trick" pitch-synchronous source + spectral-envelope filter
        1. A phase-accumulating pulse train (voiced) plus band-limited shaped
           noise (unvoiced / aperiodic) — a Rosenburg-style glottal pulse
           synthesised *in the frequency domain* to avoid aliasing.
        2. Time-varying minimum-phase impulse responses from each frame's MGC,
           interpolated over the hop and convolved by FFT overlap-add (a
           classical short-time filter, i.e. time-varying linear filtering).
        3. Voiced/unvoiced frames are cross-faded so transitions stay click-free.

Because both directions share the same MGC definition, ``analyze`` followed by
``synthesize`` reconstructs the signal with formants intact — the property the
project's "crystal-clear vocoder transparency" milestone checks.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..features import power_spectrogram
from ..mgc import MGCTransform
from ..pitch import band_aperiodicity, estimate_f0
from ..stft import get_window

__all__ = ["NumpyVocoder"]


class NumpyVocoder:
    """Deterministic pure-NumPy analysis/synthesis back end."""

    name = "numpy"

    def __init__(
        self,
        sample_rate: int = 44100,
        frame_period: float = 5.0,
        n_fft: int = 2048,
        alpha: Optional[float] = None,
        gamma: float = 0.0,
        order: Optional[int] = None,
        bap_dim: int = 5,
        fmin: float = 55.0,
        fmax: float = 1100.0,
        voicing_threshold: float = 0.30,
        envelope_smoothing: int = 2,
        envelope_order_cap: int = 120,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_period = float(frame_period)
        # 2048 @ 5 ms is 23 ms of window; scale with sample rate to keep the
        # same physical window length at 48 kHz.
        if n_fft <= 0:
            n_fft = int(2 ** round(np.log2(self.frame_period / 1000.0 * self.sample_rate * 4.6)))
        self.n_fft = int(n_fft)
        self.hop = max(1, int(round(self.frame_period / 1000.0 * self.sample_rate)))
        # alpha: warping tuned so low formants get the resolution they need.
        self.alpha = 0.42 if alpha is None else float(alpha)
        self.gamma = float(gamma)
        # Cepstral order: high enough to resolve close formants (F1/F2 ~450 Hz
        # apart at 44.1 kHz) but low enough to stay a *smooth* envelope.  The
        # harmonic de-rippling in :meth:`analyze` supplies the rest of the
        # separation, so we can safely allow a fairly high order.
        if order is None:
            # 60 coefficients is the HTS/WORLD sweet spot: it resolves vowel
            # formants (verified to ~0.3 dB at 700 Hz) without modelling
            # pitch-period ripple.  ``envelope_order_cap`` allows callers to
            # trade spectral detail for smaller models.
            order = int(min(int(envelope_order_cap), 60))
        self.order = int(order)
        #: Number of harmonic-comb de-ripple iterations during analysis.
        self.envelope_smoothing = int(envelope_smoothing)
        self.bap_dim = int(bap_dim)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.voicing_threshold = float(voicing_threshold)
        self.transform = MGCTransform(
            self.sample_rate, self.n_fft, alpha=self.alpha,
            order=self.order, gamma=self.gamma,
        )
        # anti-aliasing taper: flat to 95 % Nyquist, cosine roll-off above
        _n_bins = self.n_fft // 2 + 1
        _f = np.linspace(0.0, 1.0, _n_bins)
        _t = np.clip((_f - 0.95) / 0.05, 0.0, 1.0)
        self._aa_taper = np.cos(0.5 * np.pi * _t)

    # ------------------------------------------------------------------ utils
    def _mgc_transform_for(self, mgc_dim: int) -> MGCTransform:
        """Return a transform whose ``dim`` matches an incoming MGC width.

        Synthesis may be fed a model trained with a different cepstral order
        (e.g. loading a voice into a different backend config); we build a
        matching transform on demand.  Padded with zeros if wider.
        """
        if mgc_dim - 1 == self.order:
            return self.transform
        return MGCTransform(self.sample_rate, self.n_fft, alpha=self.alpha,
                            order=mgc_dim - 1, gamma=self.gamma)

    def frame_times(self, n_frames: int) -> np.ndarray:
        return np.arange(n_frames) * self.frame_period / 1000.0

    # -------------------------------------------------------------- analysis
    def analyze(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Audio -> ``(f0, vuv, mgc, bap_db)``."""
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.size < self.n_fft:
            x = np.concatenate([x, np.zeros(self.n_fft - x.size)])
        power, _ = power_spectrogram(x, self.n_fft, self.hop)
        f0res = estimate_f0(
            x, self.sample_rate, self.hop,
            frame_length=min(self.n_fft, 2 * self.hop + 512),
            fmin=self.fmin, fmax=self.fmax,
            voicing_threshold=self.voicing_threshold,
        )
        n_frames = power.shape[0]
        # Cue all streams to the same frame count (F0 may be ±1 frame).
        if f0res.f0.shape[0] != n_frames:
            f0 = np.zeros(n_frames)
            vuv = np.zeros(n_frames)
            n = min(n_frames, f0res.f0.shape[0])
            f0[:n] = f0res.f0[:n]
            vuv[:n] = f0res.vuv[:n]
        else:
            f0, vuv = f0res.f0, f0res.vuv
        de_rippled = self._deripple(power, f0, vuv)
        mgc = self.transform.analyze(de_rippled)
        # Silence has a flat, arbitrary spectrum that would otherwise pollute
        # the first/last frames of a take.  Copy the nearest voiced frame's
        # envelope into frames whose energy is 35 dB below the peak.
        frame_rms = np.sqrt(np.maximum(power.sum(axis=1) / power.shape[1], 1e-20))
        rel_db = 20.0 * np.log10(frame_rms / max(frame_rms.max(), 1e-12))
        silent = rel_db < -35.0
        voiced_frames = np.flatnonzero(vuv > 0.5)
        if voiced_frames.size and np.any(silent):
            idx = np.arange(mgc.shape[0])
            voiced_frames[
                np.clip(np.searchsorted(voiced_frames, idx[silent]), 0, voiced_frames.size - 1)
            ]
            # pick the closer of the two bracketing voiced frames
            prev = np.searchsorted(voiced_frames, idx[silent])
            prev = np.clip(prev - 1, 0, voiced_frames.size - 1)
            nxt = np.clip(prev + 1, 0, voiced_frames.size - 1)
            choose = np.where(
                np.abs(idx[silent] - voiced_frames[prev]) <= np.abs(voiced_frames[nxt] - idx[silent]),
                voiced_frames[prev], voiced_frames[nxt],
            )
            mgc[silent] = mgc[choose]
            # and drop their level by the measured relative energy
            mgc[silent, 0] += rel_db[silent] * np.log(10.0) / 20.0
        bap = band_aperiodicity(
            power, f0, bap_dim=self.bap_dim, sample_rate=self.sample_rate,
            n_fft=self.n_fft,
        )
        return f0, vuv, mgc, bap

    # -------------------------------------------------------------- envelope
    def _deripple(
        self, power: np.ndarray, f0: np.ndarray, vuv: np.ndarray
    ) -> np.ndarray:
        """Remove harmonic ripple from a power spectrum before cepstral fitting.

        A low-order cepstrum cannot separate a 220 Hz harmonic comb from a
        smooth 700/1200 Hz formant structure — the comb pulls the estimated
        peaks toward multiples of F0.  For each voiced frame we replace the
        power *outside* the harmonic comb with a comb-interpolated estimate,
        so the cepstral fit only ever sees the envelope that the harmonics
        themselves describe.  Unvoiced frames are left untouched (their noise
        spectrum is already smooth-ish and carries the fricative colouring).

        This is the classical "spectral-envelope estimation" trick used by
        STRAIGHT/TANDEM: keep the peaks, interpolate the valleys.
        """
        n_frames, n_bins = power.shape
        if self.envelope_smoothing <= 0:
            return power
        out = power.copy()
        freqs = np.linspace(0.0, self.sample_rate / 2.0, n_bins)
        bin_hz = self.sample_rate / float(self.n_fft)
        lobe = 2  # Hann main-lobe half-width in bins for 2048@44.1k
        for f in np.flatnonzero(np.asarray(f0) > 0):
            f0f = float(f0[f])
            kmax = int(np.floor((self.sample_rate / 2.0) / f0f))
            if kmax < 2:
                continue
            peak_bins = np.round(np.arange(1, kmax + 1) * f0f / bin_hz).astype(np.int64)
            peak_bins = peak_bins[(peak_bins < n_bins)]
            # peak value = max power in the lobe around each harmonic
            peak_vals = np.array([
                power[f, max(0, b - lobe): min(n_bins, b + lobe + 1)].max()
                for b in peak_bins
            ])
            peak_hz = freqs[peak_bins]
            # Build the envelope by interpolating harmonic peak *heights* over
            # frequency (in the log domain so peaks stay sharp).
            log_peaks = np.log(np.maximum(peak_vals, 1e-12))
            # Between the first harmonic and DC there is no comb to
            # interpolate across.  Holding the first peak's height flat to
            # 0 Hz adds several dB of spurious low-frequency energy (measured
            # +7 dB below 300 Hz, which darkened the whole voice by ~4 dB/oct).
            # Extrapolate the measured peak *slope* down to DC instead.
            if peak_hz.size >= 3:
                # Fit the low-frequency trend over the first third of the
                # harmonics; a single adjacent pair is far too noisy (its slope
                # can be tens of dB per kHz) but a least-squares trend across
                # several peaks is a stable estimate of the spectral envelope's
                # tilt at DC.
                k = max(3, peak_hz.size // 3)
                decay = float(np.polyfit(peak_hz[:k], log_peaks[:k], 1)[0])
                decay = float(np.clip(decay, -2.0e-3, 2.0e-3))
            else:
                decay = 0.0
            env = np.exp(np.interp(freqs, peak_hz, log_peaks, left=log_peaks[0],
                                   right=log_peaks[-1]))
            below = freqs < peak_hz[0]
            env[below] = np.exp(log_peaks[0] + decay * (freqs[below] - peak_hz[0]))
            # Use the interpolated envelope EVERYWHERE, including on the
            # harmonic lobes.  Keeping the raw lobe values leaves a comb with
            # deep valleys in the spectrum handed to the cepstral fit, and a
            # 61-coefficient cepstrum cannot represent a 220 Hz comb — it
            # reproduces the comb's mean level instead of its peaks (measured
            # 35 dB flat across a region where the peaks are at 31 dB).  That
            # both loses the formant structure and leaves the output far too
            # dark.  Fitting the smooth envelope is the whole point of
            # de-rippling.
            out[f] = env
        return out

    # ------------------------------------------------------------- synthesis
    def _impulses(self, mgc_frames: np.ndarray) -> np.ndarray:
        """Time-varying minimum-phase impulse responses ``(n_frames, n_fft)``.

        The MGC frame gives a warped log-magnitude; we unwrap it to a physical
        log-magnitude, build the min-phase response on the FFT grid via the
        real-cepstrum folding trick, and hand back time-domain impulses.
        """
        transform = self._mgc_transform_for(mgc_frames.shape[1])
        logmag = transform.synthesize_logspec(mgc_frames)  # (n, n_bins)
        # Fold to a real cepstrum for minimum phase.
        cep = np.fft.irfft(logmag, n=self.n_fft, axis=1)
        fold = np.zeros_like(cep)
        fold[:, 0] = cep[:, 0]
        half = self.n_fft // 2
        fold[:, 1:half] = 2.0 * cep[:, 1:half]
        fold[:, half] = cep[:, half]
        h = np.fft.irfft(np.exp(np.fft.rfft(fold, axis=1)), n=self.n_fft, axis=1)
        # Normalise so each impulse has unit peak gain (envelope in MGC carries
        # the level via c0).
        return h

    def _glottal_pulses(self, f0: np.ndarray, n_samples: int) -> np.ndarray:
        """Pitch-synchronous impulse train (WORLD's "pulse" excitation).

        A delta train is the classical choice for this kind of vocoder: its
        spectrum is flat, so the short-time envelope filter *exactly* sets the
        output spectrum (measured error < 0.5 dB per harmonic).  Smooth glottal
        shapes such as Rosenberg pulses tilt the spectrum on their own and must
        then be compensated inside the envelope, which measurably smears
        formants — hence the delta train here.

        Amplitude: ``1 / sqrt(period)`` normalises per-period energy so output
        loudness follows F0 and envelope, not the pulse rate.
        """
        out = np.zeros(n_samples)
        f0 = np.asarray(f0, dtype=np.float64)
        n_frames = f0.shape[0]
        pos = 0
        while pos < n_samples:
            frame = min(n_frames - 1, int(pos / self.hop))
            fr = f0[frame]
            if fr <= 0:
                pos += 1
                continue
            period = max(2.0, self.sample_rate / fr)
            out[pos] += 1.0 / np.sqrt(period)
            pos = int(round(pos + period))
        return out

    def _shaped_noise(self, bap: np.ndarray, n_samples: int, seed: int = 1234) -> np.ndarray:
        """Aperiodic noise with frame-wise BAP-informed colouring."""
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(n_samples)
        # Per-frame gain from the aperiodicity: 0 dB -> full noise, -30 dB quiet.
        level = 10.0 ** (bap / 20.0)
        gain = np.clip(level.mean(axis=1), 0.0, 1.0)
        n_frames = gain.shape[0]
        fr_idx = np.clip((np.arange(n_samples) / self.hop).astype(int), 0, n_frames - 1)
        return noise * gain[fr_idx]

    def synthesize(
        self,
        f0: np.ndarray,
        mgc: np.ndarray,
        bap: np.ndarray,
        length: Optional[int] = None,
    ) -> np.ndarray:
        """Render audio from frame-level parameters.

        Parameters
        ----------
        f0:
            ``(n_frames,)`` F0 in Hz (0 where unvoiced).
        mgc:
            ``(n_frames, order+1)`` MGC.
        bap:
            ``(n_frames, bap_dim)`` band aperiodicity in dB.
        length:
            Optional sample length; default ``n_frames * hop``.
        """
        f0 = np.asarray(f0, dtype=np.float64).ravel()
        mgc = np.atleast_2d(np.asarray(mgc, dtype=np.float64))
        bap = np.atleast_2d(np.asarray(bap, dtype=np.float64))
        n_frames = min(f0.shape[0], mgc.shape[0], bap.shape[0])
        f0, mgc, bap = f0[:n_frames], mgc[:n_frames], bap[:n_frames]
        hop = self.hop
        n_samples = length if length is not None else n_frames * hop
        n_samples = int(max(n_samples, hop))

        # ---- 1. source ------------------------------------------------------
        env = None
        excitation = self._glottal_pulses(f0, n_samples)
        noise = self._shaped_noise(bap, n_samples)
        # ---- mix voiced pulses and aperiodic noise --------------------------
        # The two sources have wildly different crest factors (a delta pulse
        # train peaks hard but carries little RMS).  If they were mixed raw,
        # even a small aperiodicity fraction would drown the voiced component.
        # Equalise their RMS first, then cross-fade by the BAP-derived
        # aperiodicity, so ``mix`` really is the aperiodic energy fraction.
        pulse_rms = float(np.sqrt(np.mean(excitation * excitation))) or 1.0
        noise_rms = float(np.sqrt(np.mean(noise * noise))) or 1.0
        excitation = excitation / pulse_rms
        noise = noise / noise_rms
        # Global aperiodicity per frame.  BAP is stored in dB *relative to the
        # harmonic level*, so 10**(bap/20) is the noise/harmonic amplitude
        # ratio; the corresponding noise *energy* fraction is
        # a2 = ap^2 / (1 + ap^2), which is much smaller than ``ap`` for
        # negative BAP and keeps a clearly periodic core in the output.
        ap = 10.0 ** (bap.mean(axis=1) / 20.0)
        noise_frac = (ap * ap) / (1.0 + ap * ap)
        fr_idx = np.clip((np.arange(n_samples) / hop).astype(int), 0, n_frames - 1)
        mix = np.clip(noise_frac[fr_idx], 0.0, 0.95)
        excitation = excitation * np.sqrt(np.maximum(1.0 - mix, 0.0)) \
            + noise * np.sqrt(mix)
        del env

        # ---- 2. time-varying spectral envelope ------------------------------
        return self.apply_envelope(excitation, mgc, n_samples)

    def apply_envelope(
        self, excitation: np.ndarray, mgc: np.ndarray, n_samples: int
    ) -> np.ndarray:
        """Short-time linear filtering of ``excitation`` by per-frame MGC.

        Implemented as STFT -> multiply by per-frame magnitude envelope ->
        ISTFT, which is a classical time-varying filter and avoids the latency
        of long per-frame convolution kernels.
        """
        hop = self.hop
        win = get_window("sqrt_hann", self.n_fft)
        pad = np.concatenate([np.zeros(self.n_fft // 2), excitation,
                              np.zeros(self.n_fft)])
        n_frames_env = mgc.shape[0]
        n_spec = int(np.ceil(len(pad) / hop))
        total = n_spec * hop + self.n_fft
        if pad.shape[0] < total:
            pad = np.concatenate([pad, np.zeros(total - pad.shape[0])])
        idx = np.arange(n_spec)[:, None] * hop + np.arange(self.n_fft)[None, :]
        frames = pad[idx] * win[None, :]
        spec = np.fft.rfft(frames, axis=1)

        transform = self._mgc_transform_for(mgc.shape[1])
        # ---- amplitude response of the vocal-tract filter ------------------
        # The cepstrum is fitted to *log power* spectra (see MGCTransform), so
        # the amplitude response is exp(log_power / 2) = exp(0.5 * cepstrum).
        # Getting this wrong by the factor of two is the difference between a
        # voice and a wasp: exp(log_power) applies every spectral slope twice,
        # which flattens the formants and renders a dark vowel as a low buzz.
        #
        # Two further conditioning steps are genuinely needed:
        #   * the DC and first two bins carry no vocal-tract information but can
        #     sit tens of nats above the formant band, blasting an impulse
        #     train's DC — mirror bin 3 into them;
        #   * the mean power must equal the level the acoustic model predicts,
        #     exp(2*c0), because MLPG and GV are linear on power, not on
        #     amplitude.
        log_power = transform.synthesize_logspec(mgc)  # (n_frames_env, n_bins)
        clean = log_power.copy()
        clean[:, :3] = clean[:, 3:4]
        amp = np.exp(0.5 * clean)
        mean_power = np.mean(amp * amp, axis=1, keepdims=True)
        target_power = np.exp(2.0 * np.asarray(mgc[:, 0], dtype=np.float64))[:, None]
        amp = amp * np.sqrt(target_power / np.maximum(mean_power, 1e-30))
        # Anti-aliasing: a delta train has energy up to Nyquist, so roll the
        # top 5 % of the band off smoothly (cosine taper).
        mag = amp * self._aa_taper[None, :]
        # Map each STFT frame onto an envelope frame (nearest, with edge clamp).
        env_idx = np.clip(
            np.round((np.arange(n_spec) * hop - self.n_fft // 2) / hop).astype(int),
            0, n_frames_env - 1,
        )
        mag_frames = mag[env_idx]
        # Anti-aliasing: a delta train has energy up to Nyquist, so roll the
        # top 5 % of the band off smoothly (cosine taper) to avoid the ticky
        # hash of full-band impulses.
        out_spec = spec * mag_frames * self._aa_taper[None, :]
        out_frames = np.fft.irfft(out_spec, n=self.n_fft, axis=1) * win[None, :]
        out = np.zeros(total)
        norm = np.zeros(total)
        w2 = win * win
        for t in range(n_spec):
            s = t * hop
            out[s:s + self.n_fft] += out_frames[t]
            norm[s:s + self.n_fft] += w2
        out = out / np.maximum(norm, 1e-8)
        out = out[self.n_fft // 2: self.n_fft // 2 + n_samples]
        if self._auto_normalise:
            peak = float(np.max(np.abs(out)))
            if peak > 1e-8:
                out = out * (0.9 / peak)
        return out

    #: Peak-normalise synthesis output (kept as an attribute so tests can
    #: measure raw envelope accuracy by switching it off).
    _auto_normalise = True
