"""Maximum Likelihood Parameter Generation (MLPG).

Given a sequence of HMM states with Gaussian means/variances on
``[static, delta, delta-delta]`` features, MLPG finds the *static* trajectory
``c`` maximising ``p(W c | q, lambda)`` where ``W`` maps a static trajectory to
the stacked observation vector:

.. math::

    W = \\begin{bmatrix} I \\\\ \\Delta \\\\ \\Delta^2 \\end{bmatrix},
    \\quad \\Delta = \\begin{bmatrix}
     0 & 1 & -1 & & \\\\ & 0 & 1 & -1 & \\\\ & & \\ddots & \\ddots & \\ddots
    \\end{bmatrix}

The solution is the banded normal-equation solve

.. math:: \\left(W^\\top \\Sigma^{-1} W\\right) c = W^\\top \\Sigma^{-1} \\hat{o}

Because ``Sigma`` is diagonal, the banded system is symmetric positive-definite
with bandwidth ``6`` (three delta orders).  This module builds it with plain
NumPy and solves it with a **Cholesky banded elimination** that runs in
``O(n)`` — critical for multi-minute songs where a dense ``n x n`` solve would
be hopeless (and, at 5 ms frames over four minutes, ``n`` is 48 000).

Never output the raw piecewise-constant state means: that is exactly what makes
plain HMM synthesis sound choppy.  MLPG enforces the delta constraints globally,
so state boundaries get smooth formant and pitch transitions for free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["MLPG", "mlpg_solve", "delta_matrix", "build_delta_windows"]

#: Delta window used here is the HTS 1-frame difference
#: ``[0, 1, -1]`` for delta and ``[0, 1, -2, 1]`` for delta-delta.
DELTA_DELTA_WINDOW: Tuple[float, ...] = (0.0, 1.0, -2.0, 1.0)


def delta_matrix(n_frames: int, order: int) -> np.ndarray:
    """Dense delta operator ``(n, n)`` of the given order (1 or 2).

    Provided for tests and for small problems; the production solver works
    banded and never materialises this.
    """
    if order == 1:
        d = np.zeros((n_frames, n_frames))
        for i in range(n_frames):
            if i + 1 < n_frames:
                d[i, i + 1] = 1.0
                d[i, i] = -1.0
            elif i > 0:
                d[i, i] = -1.0
                d[i, i - 1] = 1.0
        return d
    d1 = delta_matrix(n_frames, 1)
    return d1 @ d1


def build_delta_windows() -> Tuple[Tuple[int, Tuple[float, ...]], ...]:
    """Return ``((offset, coeffs), ...)`` for static/delta/delta-delta."""
    return (
        (0, (1.0,)),
        (1, (0.0, 1.0, -1.0)),               # applied as c[t+1]-c[t]
        (2, DELTA_DELTA_WINDOW),              # c[t+2]-2c[t+1]+c[t]
    )


@dataclass
class MLPG:
    """Banded maximum-likelihood parameter generator.

    Parameters
    ----------
    static_dim:
        Number of static coefficients per frame (e.g. 61 for MGC).
    delta_orders:
        Which dynamic orders are modelled.  Default 2 (static, Δ, Δ²).
    variance_floor:
        Minimum variance to keep the banded system well-conditioned.  HMM
        state variances frequently collapse to ~0 on rare contexts, which would
        otherwise make the system singular.
    """

    static_dim: int
    delta_orders: int = 2
    variance_floor: float = 1e-6

    # ------------------------------------------------------------------ public
    def generate(
        self,
        means: np.ndarray,
        variances: np.ndarray,
        lengths: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Generate a smooth parameter trajectory.

        Parameters
        ----------
        means:
            ``(n_states, static_dim * (delta_orders + 1))`` state means in
            ``[static, Δ, Δ²]`` layout.
        variances:
            Same shape as ``means`` — diagonal variances.
        lengths:
            Frames spent in each state.  Defaults to one frame per state.

        Returns
        -------
        np.ndarray
            ``(total_frames, static_dim)`` smooth static trajectory.
        """
        means = np.atleast_2d(np.asarray(means, dtype=np.float64))
        variances = np.atleast_2d(np.asarray(variances, dtype=np.float64))
        n_states = means.shape[0]
        if lengths is None:
            lengths = [1] * n_states
        lengths = [max(1, int(n)) for n in lengths]
        total = int(sum(lengths))
        if total == 0:
            return np.zeros((0, self.static_dim))

        # expand state params to frames
        mu = np.repeat(means, lengths, axis=0)
        var = np.repeat(variances, lengths, axis=0)
        return self.generate_frames(mu, var)

    def generate_frames(self, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
        """MLPG for per-frame ``mu``/``var`` (already expanded to frames)."""
        mu = np.atleast_2d(np.asarray(mu, dtype=np.float64))
        var = np.atleast_2d(np.asarray(var, dtype=np.float64))
        n_frames = mu.shape[0]
        d = self.static_dim
        orders = self.delta_orders + 1
        if mu.shape[1] < d * orders:
            raise ValueError(
                f"expected {d * orders} feature dims, got {mu.shape[1]}"
            )
        var = np.maximum(var[:, : d * orders], self.variance_floor)

        # Accumulate the banded normal equations per dimension, then solve.
        out = np.zeros((n_frames, d))
        band = 2 * self.delta_orders  # half-bandwidth in frames
        # coefficient layout: (2*band+1, n_frames)
        for dim in range(d):
            m = mu[:, dim::d]  # (n_frames, orders) static/delta/ddelta
            v = var[:, dim::d]
            out[:, dim] = self._solve_dim(m, v, band)
        return out

    # ------------------------------------------------------------------ solver
    def _solve_dim(self, m: np.ndarray, v: np.ndarray, band: int) -> np.ndarray:
        """Solve one dimension's banded SPD normal equations."""
        n = m.shape[0]
        A = np.zeros((band + 1, n))
        b = np.zeros(n)
        for t in range(n):
            for order in range(self.delta_orders + 1):
                row = _delta_row(order, t, n)
                inv_var = 1.0 / v[t, order]
                for ci, wi in row:
                    b[ci] += wi * m[t, order] * inv_var
                for ci, wi in row:
                    # Row ``ci`` of w w^T has ``wi * wj`` in columns cj; store
                    # only the upper half A[i, i+k], i.e. columns cj >= ci.
                    for cj, wj in row:
                        if cj >= ci and (cj - ci) <= band:
                            A[cj - ci, ci] += wi * wj * inv_var
        return _banded_cholesky_solve(A, b, band, n)


def _delta_row(order: int, t: int, n: int) -> List[Tuple[int, float]]:
    """Sparse ``(index, coefficient)`` terms of the delta row for frame ``t``.

    Each delta row is a rank-1 contribution ``w w^T / var`` to the normal
    equations, so the assembled matrix is symmetric positive-definite as long as
    the stacked delta matrix ``W`` has full column rank.  Boundary handling is
    therefore chosen for rank, not for symmetry of the difference stencil:

    * delta rows at the edges are **reflected** (``c[t] - c[t-1]`` becomes
      ``c[1] - c[0]``) rather than one-sided-extrapolated, which would create
      mirror-stencil rows that lose rank on short utterances;
    * delta-delta rows that would run off the end are dropped — confinement of
      at most two frames, inaudible on any musical note.
    """
    if order == 0:
        return [(t, 1.0)]
    if order == 1:
        if t + 1 < n:
            return [(t, -1.0), (t + 1, 1.0)]
        if t > 0:
            return [(t - 1, -1.0), (t, 1.0)]
        return [(t, 0.0)]
    if t + 2 < n:
        return [(t, 1.0), (t + 1, -2.0), (t + 2, 1.0)]
    # reflected second difference near the tail
    if t > 0 and t + 1 < n:
        return [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]
    return []


def _banded_cholesky_solve(
    A: np.ndarray, b: np.ndarray, nb: int, n: int
) -> np.ndarray:
    """Solve a symmetric positive-definite banded system ``A x = b``.

    ``A[k, i]`` stores element ``A_{i, i+k}`` (upper-band form, ``k = 0`` is the
    main diagonal).  The routine performs a banded Cholesky factorisation
    ``A = L L^T`` and two triangular solves.

    Complexity is ``O(n * nb^2)``; for a 4-minute song at 5 ms frames
    (``n = 48 000``, ``nb = 4``) this takes milliseconds per parameter
    dimension, where a dense ``n x n`` solve would take many minutes.

    Storage: ``diag[i] = L[i, i]`` and ``lower[k-1, i] = L[i+k, i]``.
    """
    diag = np.zeros(n)
    lower = np.zeros((nb, n))
    # --- factorisation -----------------------------------------------------
    for i in range(n):
        # L[i,i] = sqrt(A[i,i] - sum_{m} L[i,i-m]^2)
        acc = A[0, i]
        for m in range(1, min(i, nb) + 1):
            acc -= lower[m - 1, i - m] ** 2
        diag[i] = np.sqrt(acc) if acc > 1e-18 else 1e-9
        inv = 1.0 / diag[i]
        # L[i+k,i] = (A[i,i+k] - sum_m L[i,i-m] L[i+k,i-m]) / L[i,i]
        for k in range(1, nb + 1):
            j = i + k
            if j >= n:
                break
            s = A[k, i]
            for m in range(1, min(i, nb) + 1):
                km = k + m
                if km <= nb:
                    s -= lower[m - 1, i - m] * lower[km - 1, i - m]
            lower[k - 1, i] = s * inv
    # --- forward solve L y = b --------------------------------------------
    y = b.copy()
    for i in range(n):
        acc = y[i]
        for m in range(1, min(i, nb) + 1):
            acc -= lower[m - 1, i - m] * y[i - m]
        y[i] = acc / diag[i]
    # --- back solve L^T x = y ---------------------------------------------
    x = y
    for i in range(n - 1, -1, -1):
        for k in range(1, nb + 1):
            j = i + k
            if j >= n:
                break
            x[i] -= lower[k - 1, i] * x[j]
        x[i] /= diag[i]
    return x


def mlpg_solve(
    means: np.ndarray,
    variances: np.ndarray,
    static_dim: int,
    delta_orders: int = 2,
    lengths: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Convenience wrapper around :class:`MLPG`."""
    return MLPG(static_dim, delta_orders).generate(means, variances, lengths)
