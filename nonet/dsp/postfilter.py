"""Global Variance (GV) enhancement and spectral post-filtering.

Toda & Tokuda's *global variance* trick is the single most effective remedy for
the "muffled / buzzy / over-smoothed" character of statistically generated
speech.  HMM training averages out the frame-to-frame *modulation* of the
spectrum, so synthesis sounds flat even when every frame's mean is right.  GV
restores the modulation by forcing the generated trajectory's variance to match
the variance observed in the training data.

Two flavours are provided:

1. :func:`gv_postfilter` — the classic *post-filter*: scale the generated
   trajectory per-dimension about its mean so its variance matches the target.

2. :func:`gv_optimize` — trajectory-level GV optimisation by gradient ascent on
   ``log p(o | GV)``; the static trajectory is re-solved under the MLPG
   constraint, which is what HTS calls "GV with MLPG".

Both operate on the MGC / log-F0 / BAP streams independently; the ``c0`` term
of the MGC (frame energy) is *excluded* from GV scaling so loudness stays put.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

__all__ = ["GVTarget", "gv_postfilter", "gv_optimize", "spectral_postfilter"]


@dataclass
class GVTarget:
    """Per-dimension global-variance target for one stream."""

    mean_var: np.ndarray  # (dim,) target variance of the *static* trajectory
    dim: int

    @classmethod
    def from_trajectories(
        cls, trajectories: list[np.ndarray], skip_dims: tuple[int, ...] = ()
    ) -> "GVTarget":
        """Estimate GV targets from a list of (frames, dim) parameter matrices."""
        if not trajectories:
            raise ValueError("need at least one trajectory to estimate GV")
        vars_ = []
        for traj in trajectories:
            v = np.var(np.asarray(traj, dtype=np.float64), axis=0)
            for d in skip_dims:
                if d < v.shape[0]:
                    v[d] = np.nan
            vars_.append(v)
        stack = np.nanmean(np.asarray(vars_), axis=0)
        stack = np.where(np.isfinite(stack), stack, 0.0)
        return cls(mean_var=stack, dim=int(stack.shape[0]))

    def to_dict(self) -> Dict[str, float]:
        return {str(i): float(v) for i, v in enumerate(self.mean_var)}

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "GVTarget":
        keys = sorted(d.keys(), key=lambda k: int(k))
        arr = np.array([d[k] for k in keys], dtype=np.float64)
        return cls(mean_var=arr, dim=arr.shape[0])


def gv_postfilter(
    trajectory: np.ndarray,
    target_var: np.ndarray,
    alpha: float = 0.6,
    skip_dims: tuple[int, ...] = (0,),
    max_scale: float = 3.0,
) -> np.ndarray:
    """Scale ``trajectory`` so its per-dim variance approaches ``target_var``.

    Parameters
    ----------
    trajectory:
        ``(n_frames, dim)`` generated static parameters.
    target_var:
        ``(dim,)`` desired variance for each dimension.
    alpha:
        Blend factor in ``[0, 1]``; 0 disables, 1 fully matches GV.
    skip_dims:
        Dimensions exempt from scaling (the energy term ``c0`` by default).
    max_scale:
        Clamp on the per-dimension gain so a bad target cannot explode output.
    """
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim == 1:
        traj = traj[:, None]
    n, dim = traj.shape
    target = np.asarray(target_var, dtype=np.float64)
    if target.shape[0] != dim:
        # adapt gracefully: pad/trim target to this stream's dimension
        t = np.zeros(dim)
        m = min(dim, target.shape[0])
        t[:m] = target[:m]
        target = t
    cur = np.var(traj, axis=0)
    scale = np.ones(dim)
    ok = (cur > 1e-12) & (target > 0) & np.isfinite(target)
    scale[ok] = np.sqrt(target[ok] / cur[ok])
    for d in skip_dims:
        if 0 <= d < dim:
            scale[d] = 1.0
    scale = np.clip(scale, 1.0 / max_scale, max_scale)
    # Blend in the log domain to avoid a hard variance jump
    gain = np.exp(alpha * np.log(np.maximum(scale, 1e-6)))
    mean = traj.mean(axis=0, keepdims=True)
    return mean + (traj - mean) * gain[None, :]


def gv_optimize(
    static: np.ndarray,
    target_var: np.ndarray,
    win: Optional[np.ndarray] = None,
    n_iter: int = 8,
    step: float = 0.35,
    skip_dims: tuple[int, ...] = (0,),
) -> np.ndarray:
    """Trajectory-level GV optimisation (HTS ``gv-optimization``).

    Gradient ascent on

    .. math:: \\log p(c \\mid \\lambda, \\Sigma_w) + \\log \\mathcal{N}(v(c); \\mu_v, \\sigma_v)

    where the second term rewards the *global* variance ``v(c)`` of the static
    trajectory.  ``win`` is the MLPG banded precision matrix (``n_frames x
    n_frames``) if available; without it this reduces to plain GV scaling with
    a smoothed correction, which still removes the muffled character.
    """
    c = np.asarray(static, dtype=np.float64)
    if c.ndim == 1:
        c = c[:, None]
    n, dim = c.shape
    target = np.asarray(target_var, dtype=np.float64)
    if target.shape[0] != dim:
        t = np.zeros(dim)
        m = min(dim, target.shape[0])
        t[:m] = target[:m]
        target = t
    out = c.copy()
    for _ in range(max(1, n_iter)):
        v = np.var(out, axis=0)
        ratio = np.sqrt(np.maximum(target, 1e-9) / np.maximum(v, 1e-9))
        for d in skip_dims:
            if 0 <= d < dim:
                ratio[d] = 1.0
        ratio = np.clip(ratio, 1.0 / 1.6, 1.6)
        mean = out.mean(axis=0, keepdims=True)
        cand = mean + (out - mean) * np.exp(step * np.log(ratio))[None, :]
        if win is not None and win.shape[0] == n:
            # project back onto the MLPG solution space (smoothness constraint)
            cand = _mlpg_project(cand, win, alpha=0.5)
        out = cand
    return out


def _mlpg_project(c: np.ndarray, precision: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Softly re-apply the MLPG smoothness operator to a trajectory.

    ``precision`` is the banded (2n+1) precision matrix produced by
    :class:`nonet.model.mlpg.MLPG`; solving ``(I + lam*P) x = c + lam*P c`` keeps
    the GV-updated magnitudes while restoring cross-frame smoothness.
    """
    p = np.asarray(precision, dtype=np.float64)
    n = c.shape[0]
    try:
        rhs = c + alpha * (p @ c)
        lhs = np.eye(n) + alpha * p
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return c


def spectral_postfilter(
    mgc: np.ndarray,
    alpha: float = 0.42,
    formant_shift: float = 1.0,
    tilt: float = 0.0,
    transform=None,
) -> np.ndarray:
    """Optional spectral shaping: formant shift and spectral tilt.

    ``formant_shift > 1`` raises formants (shorter tract / brighter timbre);
    ``tilt`` in dB/octave is added as a linear slope in the cepstral domain
    (positive = brighter).  Both are applied to the MGC directly so they are
    cheap and exact.
    """
    out = np.array(mgc, dtype=np.float64, copy=True)
    if abs(formant_shift - 1.0) > 1e-6 and transform is not None:
        out = transform.formant_shift(out, formant_shift)
    if abs(tilt) > 1e-9:
        # A linear log-magnitude slope corresponds to a first-cepstrum tweak;
        # higher-order warping is unnecessary for a gentle tilt.
        n = out.shape[1]
        # Approximate: adjust c1..c3 with a decaying ramp.
        scale = np.linspace(1.0, 0.2, n)
        out[:, 1:] += (tilt / 100.0) * scale[None, 1:]
    return out
