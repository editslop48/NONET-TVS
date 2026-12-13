"""Short-time Fourier analysis / synthesis (overlap-add) helpers.

Shared by the built-in vocoder backend and by the synthesis pipeline.  The
implementation uses a periodic Hann window with ``hop = n_fft // 4`` by default
and normalises the overlap-add by the accumulated squared window, which is
exactly invertible for any window/hop pair (no COLA assumptions).
"""

from __future__ import annotations

import numpy as np

__all__ = ["stft", "istft", "num_frames", "get_window"]


def get_window(name: str, length: int) -> np.ndarray:
    if name in ("hann", "hanning"):
        return np.hanning(length + 1)[:-1]  # periodic
    if name == "hamming":
        return np.hamming(length + 1)[:-1]
    if name == "blackman":
        return np.blackman(length + 1)[:-1]
    if name == "sqrt_hann":
        return np.sqrt(np.hanning(length + 1)[:-1])
    return np.ones(length)


def num_frames(n_samples: int, hop: int) -> int:
    return int(np.ceil(max(n_samples, 1) / hop))


def stft(
    x: np.ndarray,
    n_fft: int,
    hop: int,
    window: str = "hann",
    pad: bool = True,
) -> np.ndarray:
    """Complex STFT ``(n_frames, n_fft//2+1)``.

    With ``pad=True`` the signal is zero-padded by ``n_fft//2`` on both sides so
    that frame ``t`` is centred on sample ``t*hop`` (matching the analysis
    frames produced by :func:`nonet.dsp.features.power_spectrogram`).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    win = get_window(window, n_fft)
    half = n_fft // 2
    if pad:
        padded = np.concatenate([np.zeros(half), x, np.zeros(half + hop)])
    else:
        padded = x
    n = num_frames(x.shape[0], hop) if pad else max(
        1, 1 + (padded.shape[0] - n_fft) // hop
    )
    total = n * hop + n_fft
    if padded.shape[0] < total:
        padded = np.concatenate([padded, np.zeros(total - padded.shape[0])])
    idx = np.arange(n)[:, None] * hop + np.arange(n_fft)[None, :]
    frames = padded[idx] * win[None, :]
    return np.fft.rfft(frames, axis=1)


def istft(
    spec: np.ndarray,
    n_fft: int,
    hop: int,
    window: str = "hann",
    length: int | None = None,
    pad: bool = True,
) -> np.ndarray:
    """Inverse STFT via weighted overlap-add. ``spec`` is ``(n_frames, n_bins)``."""
    spec = np.asarray(spec)
    win = get_window(window, n_fft)
    frames = np.fft.irfft(spec, n=n_fft, axis=1) * win[None, :]
    n = frames.shape[0]
    total = n * hop + n_fft
    out = np.zeros(total)
    norm = np.zeros(total)
    w2 = win * win
    for t in range(n):
        s = t * hop
        out[s:s + n_fft] += frames[t]
        norm[s:s + n_fft] += w2
    out = out / np.maximum(norm, 1e-8)
    half = n_fft // 2
    if pad:
        out = out[half:]
        if length is not None:
            out = out[:length]
        else:
            # trim the trailing hop padding added during analysis
            out = out[: max(1, (n - 1) * hop)]
    elif length is not None:
        out = out[:length]
    return out
