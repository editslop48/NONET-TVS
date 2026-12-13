"""Vocoder backend protocol.

A backend converts audio <-> (F0, V/UV, MGC-ish envelope, band aperiodicity).
NONET ships two:

* :mod:`nonet.dsp.backends.numpy_backend` — pure NumPy source-filter, always
  available, deterministic, and the default so the engine works on any machine.
* :mod:`nonet.dsp.backends.world_backend` — WORLD + pysptk (if installed) for
  bit-exact HTS-style front ends.

Both expose the same tiny surface so the rest of the pipeline is backend
agnostic.  Whatever the backend, the envelope is *always* returned as a
mel-generalised cepstrum so the statistical model code never changes.
"""

from __future__ import annotations

from typing import Optional, Protocol, Tuple

import numpy as np

__all__ = ["VocoderBackend"]


class VocoderBackend(Protocol):
    """Structural protocol every vocoder backend implements."""

    name: str

    def analyze(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(f0_hz, vuv, mgc, bap_db)`` for a mono signal."""
        ...

    def synthesize(
        self,
        f0: np.ndarray,
        mgc: np.ndarray,
        bap: np.ndarray,
        length: Optional[int] = None,
    ) -> np.ndarray:
        """Render audio from frame-level F0 / MGC / BAP.

        ``length`` optionally truncates/pads the output in samples.
        """
        ...
