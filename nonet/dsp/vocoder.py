"""Vocoder front door: analysis and synthesis of the acoustic feature streams.

The statistical model never talks to a specific DSP implementation: it asks this
module for a *backend*, which is any object implementing
:class:`nonet.dsp.backends.base.VocoderBackend`.  Two backends ship with NONET:

``"numpy"`` (default)
    Pure NumPy source-filter vocoder (:mod:`nonet.dsp.backends.numpy_backend`).
    Always available, fully deterministic, no native extensions.  Analysis is a
    de-rippled FFT envelope expressed as a warped mel-generalised cepstrum;
    synthesis is a delta-pulse glottal source, cross-faded with BAP-derived
    aperiodic noise, filtered by a time-varying minimum-phase envelope.

``"world"``
    WORLD (``pyworld``) plus ``pysptk`` for a bit-exact HTS-style front end,
    used automatically when those packages are installed.

Both backends return the envelope as MGC and the aperiodicity as per-band BAP
in dB, so a ``.nonet`` voice is portable between them.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from nonet.dsp.backends.base import VocoderBackend

__all__ = [
    "VocoderBackend",
    "available_backends",
    "create_vocoder",
    "analyze",
    "synthesize",
]

_SUPPORTED = ("numpy", "world")


def available_backends() -> Tuple[str, ...]:
    """Return the vocoder backends importable in this environment.

    ``"numpy"`` is always present; ``"world"`` only when ``pyworld`` and
    ``pysptk`` are installed.
    """
    found = ["numpy"]
    try:  # pragma: no cover - depends on optional native packages
        import pysptk  # noqa: F401
        import pyworld  # noqa: F401

        found.append("world")
    except Exception:  # pragma: no cover
        pass
    return tuple(found)


def create_vocoder(
    backend: str = "numpy",
    sample_rate: int = 44100,
    frame_period: float = 5.0,
    mgc_order: int = 60,
    alpha: float = 0.42,
    bap_dim: int = 5,
) -> VocoderBackend:
    """Build a vocoder backend by name.

    Parameters
    ----------
    backend:
        ``"numpy"`` (default) or ``"world"``.  ``"auto"`` picks WORLD when it is
        installed and falls back to NumPy otherwise.
    sample_rate:
        Sampling rate in Hz (44100 and 48000 are both fine).
    frame_period:
        Analysis hop in milliseconds (5 ms is the project default).
    mgc_order:
        Cepstral order; the MGC vector has ``mgc_order + 1`` dimensions.
    alpha:
        All-pass frequency warping factor.
    bap_dim:
        Number of aperiodicity bands.

    Raises
    ------
    nonet.types.VocoderError
        If an unknown backend name is requested or it is not installed.
    """
    from nonet.types import VocoderError

    name = (backend or "numpy").lower()
    if name == "auto":
        name = "world" if "world" in available_backends() else "numpy"
    if name not in _SUPPORTED:
        raise VocoderError(
            f"unknown vocoder backend {backend!r}; choose one of {_SUPPORTED}"
        )
    if name == "world":
        if "world" not in available_backends():
            raise VocoderError(
                "the 'world' backend needs pyworld and pysptk; "
                "install them with: pip install 'nonet-tvs[world]'"
            )
        from nonet.dsp.backends.world_backend import WorldVocoder

        return WorldVocoder(  # type: ignore[return-value]
            sample_rate=sample_rate,
            frame_period=frame_period,
            order=mgc_order,
            bap_dim=bap_dim,
            alpha=alpha,
        )

    from nonet.dsp.backends.numpy_backend import NumpyVocoder

    return NumpyVocoder(
        sample_rate=sample_rate,
        frame_period=frame_period,
        order=mgc_order,
        alpha=alpha,
        bap_dim=bap_dim,
    )  # type: ignore[return-value]


def analyze(
    audio: np.ndarray,
    sample_rate: int = 44100,
    *,
    backend: str = "numpy",
    frame_period: float = 5.0,
    mgc_order: int = 60,
    alpha: float = 0.42,
    bap_dim: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analyse mono ``audio`` into ``(f0_hz, vuv, mgc, bap_db)``."""
    vocoder = create_vocoder(
        backend=backend,
        sample_rate=sample_rate,
        frame_period=frame_period,
        mgc_order=mgc_order,
        alpha=alpha,
        bap_dim=bap_dim,
    )
    return vocoder.analyze(np.asarray(audio, dtype=np.float64).ravel())


def synthesize(
    f0: np.ndarray,
    mgc: np.ndarray,
    bap: np.ndarray,
    sample_rate: int = 44100,
    *,
    backend: str = "numpy",
    frame_period: float = 5.0,
    alpha: float = 0.42,
    length: Optional[int] = None,
) -> np.ndarray:
    """Render audio from frame-level parameters via the chosen backend."""
    vocoder = create_vocoder(
        backend=backend,
        sample_rate=sample_rate,
        frame_period=frame_period,
        mgc_order=max(int(np.atleast_2d(mgc).shape[1]) - 1, 0),
        alpha=alpha,
        bap_dim=int(np.atleast_2d(bap).shape[1]),
    )
    return vocoder.synthesize(f0, mgc, bap, length=length)
