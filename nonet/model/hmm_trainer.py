"""Multi-stream HMM parameter estimation (HTS-style, classical EM).

The acoustic model of NONET-TVS is a set of **context-dependent, 5-state
left-to-right HMMs**.  Each state carries diagonal Gaussians for:

* MGC (static + Δ + Δ²)
* log-F0 (static + Δ + Δ²), plus a scalar V/UV probability
* BAP (static + Δ + Δ²)

and each phone carries a 5-state Gaussian *duration* model.  Training proceeds
in the classic two-layer HTS fashion:

1. :class:`MonophoneHMMTrainer` — per-phone EM (Baum-Welch) on the automatically
   discovered phone boundaries.  Because the boundaries come from unsupervised
   clustering, the first iterations of EM are what actually refine them.
2. :class:`ContextHMMTrainer` — re-estimate the model with full quinphone
   labels attached, producing the statistics that the MDL decision tree then
   clusters into tied states.

Nothing here is neural: forward-backward is plain scaled recursion over a
5-state left-to-right chain, and parameter updates are closed-form Gaussian
sufficient statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..types import (
    STREAM_BAP,
    STREAM_LF0,
    STREAM_MGC,
    GaussianStats,
    StateDurationModel,
)

__all__ = [
    "HMMSegment",
    "TrainedPhoneStats",
    "MonophoneHMMTrainer",
    "ContextHMMTrainer",
    "num_states_default",
]

#: Default HMM topology: 5 states, left-to-right, no skips (HTS standard).
num_states_default = 5


@dataclass
class HMMSegment:
    """Acoustic observation spans for one phone instance, one stream at a time.

    ``frames`` holds the already-dynamicised features ``(n_frames, dim*3)`` for
    that stream.
    """

    label: str
    frames: Dict[str, np.ndarray] = field(default_factory=dict)
    n_frames: int = 0


@dataclass
class TrainedPhoneStats:
    label: str
    states: List[GaussianStats]
    durations: List[StateDurationModel]
    counts: np.ndarray  # per-state frame counts
    vuv: List[float] = field(default_factory=list)  # per-state P(voiced)


# ---------------------------------------------------------------------------
# Dynamic feature construction (static, Δ, Δ²)
# ---------------------------------------------------------------------------


def compute_deltas(feats: np.ndarray, order: int = 2) -> np.ndarray:
    """Stack ``[static, Δ, Δ²]`` along the feature axis, HTS window convention."""
    feats = np.atleast_2d(np.asarray(feats, dtype=np.float64))
    n = feats.shape[0]
    parts = [feats]
    if order >= 1:
        d = np.zeros_like(feats)
        if n > 1:
            d[:-1] = feats[1:] - feats[:-1]
            d[-1] = d[-2] if n > 1 else 0.0
        parts.append(d)
    if order >= 2:
        dd = np.zeros_like(feats)
        if n > 2:
            dd[:-2] = feats[2:] - 2.0 * feats[1:-1] + feats[:-2]
            dd[-2] = dd[-3]
            dd[-1] = dd[-3]
        parts.append(dd)
    return np.concatenate(parts, axis=1)


def _forward_backward_left_right(
    log_obs: np.ndarray,
    self_prob: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Scaled forward-backward for a left-to-right chain with no skips.

    Parameters
    ----------
    log_obs:
        ``(n_frames, n_states)`` log emission likelihoods.
    self_prob:
        Probability of staying in the same state; ``(1 - self_prob)`` of moving
        to the next state (uniform among the allowed moves).

    Returns
    -------
    gamma:
        ``(n_frames, n_states)`` posterior state occupancy.
    xi:
        ``(n_frames, n_states)`` posterior of transitions out of each state
        aggregated over destinations (the self/next split is re-derived from
        ``self_prob``).
    loglik:
        Total log-likelihood of the segment.
    """
    n, s = log_obs.shape
    if n == 0:
        return np.zeros((0, s)), np.zeros((0, s)), -np.inf
    stay = max(min(self_prob, 1.0 - 1e-9), 1e-9)
    move = 1.0 - stay
    log_stay = np.log(stay)
    log_move = np.log(max(move, 1e-12))

    alpha = np.zeros((n, s))
    # log-domain forward, then rescale for stability
    lalpha = np.full(s, -np.inf)
    lalpha[0] = 0.0
    scales = np.zeros(n)
    for t in range(n):
        if t > 0:
            new = np.full(s, -np.inf)
            new += -np.inf  # placeholder to keep shapes explicit
            # stay in place
            new[0] = lalpha[0] + log_stay
            new[1:] = np.logaddexp(lalpha[1:] + log_stay, lalpha[:-1] + log_move)
            lalpha = new
        lalpha = lalpha + log_obs[t]
        m = np.max(lalpha)
        lalpha = lalpha - m
        scales[t] = m
        alpha[t] = np.exp(lalpha)
    loglik = float(np.sum(scales)) + m

    beta = np.zeros((n, s))
    lbeta = np.zeros(s)
    for t in range(n - 2, -1, -1):
        new = np.full(s, -np.inf)
        new[:-1] = log_stay + log_obs[t + 1, :-1] + lbeta[:-1]
        new[:-1] = np.logaddexp(new[:-1], log_move + log_obs[t + 1, 1:] + lbeta[1:])
        new[-1] = log_stay + log_obs[t + 1, -1] + lbeta[-1]
        m = np.max(new)
        if np.isfinite(m):
            new = new - m
        lbeta = new
        beta[t] = np.exp(lbeta)

    gamma = alpha * beta
    denom = gamma.sum(axis=1, keepdims=True)
    gamma = gamma / np.maximum(denom, 1e-300)
    return gamma, gamma, loglik


def _emission_loglik(
    obs: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> np.ndarray:
    """Diagonal-Gaussian log densities ``(n_frames, n_states)``."""
    var = np.maximum(variances, 1e-6)
    diff = obs[:, None, :] - means[None, :, :]
    return -0.5 * (
        np.sum(diff * diff / var[None, :, :], axis=2)
        + np.sum(np.log(2.0 * np.pi * var), axis=1)[None, :]
    )


def _split_frames(n_frames: int, n_states: int, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Split ``n_frames`` into ``n_states`` contiguous chunks (min 1 each)."""
    if weights is None:
        weights = duration_priors_for(n_states)
    n_states = min(n_states, max(1, n_frames))
    if n_frames <= n_states:
        sizes = np.ones(n_states, dtype=int)
        sizes[:n_frames] += 1
        return np.cumsum(sizes) - sizes
    alloc = np.maximum(1, np.round(weights[:n_states] / weights[:n_states].sum() * n_frames).astype(int))
    # fix rounding drift
    while alloc.sum() > n_frames:
        alloc[np.argmax(alloc)] -= 1
    while alloc.sum() < n_frames:
        alloc[np.argmin(alloc)] += 1
    return np.cumsum(alloc) - alloc


def duration_priors_for(n_states: int) -> np.ndarray:
    """Elongated first/last states, shorter middles (HTS duration priors)."""
    if n_states == 5:
        return np.array([2.0, 1.0, 1.0, 1.0, 2.0])
    w = np.ones(n_states)
    w[0] = w[-1] = 1.6
    return w


class MonophoneHMMTrainer:
    """Train per-phone 5-state HMMs with EM on discovered boundaries."""

    def __init__(
        self,
        n_states: int = num_states_default,
        n_iter: int = 6,
        variance_floor: float = 1e-3,
        stream_weights: Optional[Dict[str, float]] = None,
        seed: int = 0,
    ) -> None:
        self.n_states = int(n_states)
        self.n_iter = int(n_iter)
        self.variance_floor = float(variance_floor)
        self.stream_weights = stream_weights or {STREAM_MGC: 1.0, STREAM_LF0: 1.0, STREAM_BAP: 0.3}
        self.seed = seed

    # ------------------------------------------------------------------ public
    def train(
        self,
        segments: Sequence[HMMSegment],
        global_stats: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Dict[str, TrainedPhoneStats]:
        """Group segments by label and estimate one HMM per phone."""
        by_label: Dict[str, List[HMMSegment]] = {}
        for seg in segments:
            by_label.setdefault(seg.label, []).append(seg)

        out: Dict[str, TrainedPhoneStats] = {}
        for label, segs in by_label.items():
            out[label] = self._train_phone(label, segs, global_stats)
        return out

    # ----------------------------------------------------------------- private
    def _train_phone(
        self,
        label: str,
        segs: List[HMMSegment],
        global_stats: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    ) -> TrainedPhoneStats:
        streams = list(self.stream_weights.keys())
        dims = {}
        for s in streams:
            for seg in segs:
                if s in seg.frames and seg.frames[s].size:
                    dims[s] = seg.frames[s].shape[1]
                    break
        streams = [s for s in streams if s in dims]

        # ---- initialisation from segmented means ---------------------------
        means: Dict[str, np.ndarray] = {}
        variances: Dict[str, np.ndarray] = {}
        for s in streams:
            d = dims[s]
            m = np.zeros((self.n_states, d))
            v = np.ones((self.n_states, d))
            counts = np.zeros(self.n_states)
            for seg in segs:
                f = seg.frames.get(s)
                if f is None or f.shape[0] == 0:
                    continue
                starts = _split_frames(f.shape[0], self.n_states)
                sizes = _split_frames_sizes(f.shape[0], self.n_states)
                for st in range(min(self.n_states, len(starts))):
                    blk = f[starts[st]: starts[st] + sizes[st]]
                    if blk.shape[0] == 0:
                        continue
                    m[st] += blk.sum(axis=0)
                    v[st] += (blk * blk).sum(axis=0)
                    counts[st] += blk.shape[0]
            counts = np.maximum(counts, 1.0)
            m = m / counts[:, None]
            v = np.maximum(v / counts[:, None] - m * m, self.variance_floor)
            means[s], variances[s] = m, v
            if s == STREAM_LF0 and "vuv" in segs[0].frames:
                pass
        # V/UV per state from whichever stream carried it
        vuv_counts = np.ones(self.n_states)
        vuv_tot = np.full(self.n_states, 2.0)
        for seg in segs:
            if "vuv" not in seg.frames:
                continue
            u = seg.frames["vuv"].ravel()
            starts = _split_frames(u.shape[0], self.n_states)
            sizes = _split_frames_sizes(u.shape[0], self.n_states)
            for st in range(min(self.n_states, len(starts))):
                blk = u[starts[st]: starts[st] + sizes[st]]
                vuv_counts[st] += blk.sum()
                vuv_tot[st] += blk.shape[0]
        vuv_prob = np.clip(vuv_counts / vuv_tot, 0.01, 0.99)

        # ---- EM re-estimation ---------------------------------------------
        for _ in range(self.n_iter):
            suff_m = {s: np.zeros_like(means[s]) for s in streams}
            suff_v = {s: np.zeros_like(variances[s]) for s in streams}
            suff_w = np.zeros(self.n_states)
            vuv_num = np.zeros(self.n_states)
            vuv_den = np.zeros(self.n_states)
            dur_samples: List[List[int]] = [[] for _ in range(self.n_states)]
            for seg in segs:
                if seg.n_frames < 1:
                    continue
                n = seg.n_frames
                log_obs = np.zeros((n, self.n_states))
                for s in streams:
                    f = seg.frames.get(s)
                    if f is None or f.shape[0] < n:
                        continue
                    f = f[:n]
                    w = self.stream_weights[s]
                    log_obs += w * _emission_loglik(f, means[s], variances[s])
                # V/UV emission term
                if "vuv" in seg.frames:
                    u = np.asarray(seg.frames["vuv"]).ravel()[:n]
                    p = np.clip(vuv_prob, 1e-6, 1 - 1e-6)
                    log_obs += 0.5 * (
                        u[:, None] * np.log(p)[None, :]
                        + (1.0 - u[:, None]) * np.log(1.0 - p)[None, :]
                    )
                gamma, _, _ = _forward_backward_left_right(log_obs, self_prob=0.7)
                if gamma.shape[0] != n:
                    continue
                suff_w += gamma.sum(axis=0)
                for s in streams:
                    f = seg.frames.get(s)
                    if f is None or f.shape[0] < n:
                        continue
                    f = f[:n]
                    w = self.stream_weights[s]
                    suff_m[s] += (gamma * w).T @ f
                    suff_v[s] += (gamma * w).T @ (f * f)
                if "vuv" in seg.frames:
                    u = np.asarray(seg.frames["vuv"]).ravel()[:n]
                    vuv_num += (gamma * u[:, None]).sum(axis=0)
                    vuv_den += gamma.sum(axis=0)
                occ = np.argmax(gamma, axis=1)
                for st in range(self.n_states):
                    cnt = int(np.sum(occ == st))
                    if cnt > 0:
                        dur_samples[st].append(cnt)
            wsum = np.maximum(suff_w, 1e-6)
            for s in streams:
                means[s] = suff_m[s] / wsum[:, None]
                variances[s] = np.maximum(
                    suff_v[s] / wsum[:, None] - means[s] * means[s],
                    self.variance_floor,
                )
            if vuv_den.sum() > 0:
                vuv_prob = np.clip(
                    np.where(vuv_den > 0, vuv_num / np.maximum(vuv_den, 1e-9), vuv_prob),
                    0.01, 0.99,
                )

        # ---- share statistics with unseen/rare phones (decision-tree-ish) --
        if global_stats is not None:
            for s in streams:
                if s not in global_stats:
                    continue
                gm, gv = global_stats[s]
                if s in means:
                    ok = suf_width_ok(gm, means[s])
                    if ok:
                        means[s] = means[s] * 0.85 + gm[None, :] * 0.15
                        variances[s] = np.maximum(
                            variances[s] * 0.85 + gv[None, :] * 0.15, self.variance_floor
                        )

        states = [
            GaussianStats(
                means={s: means[s][st].copy() for s in streams},
                variances={s: variances[s][st].copy() for s in streams},
            )
            for st in range(self.n_states)
        ]
        durations: List[StateDurationModel] = []
        for st in range(self.n_states):
            samples = np.array(dur_samples[st], dtype=np.float64) if dur_samples[st] else np.array([1.0])
            durations.append(
                StateDurationModel(
                    mean=float(max(samples.mean(), 1.0)),
                    var=float(max(samples.var(), 0.25)),
                )
            )
        return TrainedPhoneStats(
            label=label, states=states, durations=durations,
            counts=suff_w, vuv=[float(v) for v in vuv_prob],
        )


def _split_frames_sizes(n_frames: int, n_states: int) -> np.ndarray:
    starts = _split_frames(n_frames, n_states)
    sizes = np.diff(np.append(starts, n_frames))
    sizes = np.where(sizes <= 0, 0, sizes)
    return sizes


def suf_width_ok(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape[-1] == b.shape[-1] and a.shape[0] == b.shape[1]


class ContextHMMTrainer:
    """Re-estimate state statistics with full quinphone context attached.

    Rather than training one HMM per quinphone (hopelessly sparse from a single
    take), we keep the monophone state assignment and simply *record* which
    quinphone context each frame came from.  The MDL decision tree then decides
    how much context to believe (see :mod:`nonet.model.decision_tree`).  This is
    exactly HTS's "monophone training -> tree-based tying" strategy.
    """

    def __init__(self, n_states: int = num_states_default) -> None:
        self.n_states = int(n_states)

    def collect_context_frames(
        self,
        labels: Sequence[str],
        frame_streams: Sequence[Dict[str, np.ndarray]],
        contexts: Sequence[Dict[str, object]],
    ) -> Dict[str, List[Dict[str, object]]]:
        """Group per-phone frame blocks together with their context dicts.

        Returns ``{label: [{"frames": {stream: arr}, "context": {...}}, ...]}``,
        ready for :meth:`nonet.model.decision_tree.MDLDecisionTree.build`.
        """
        out: Dict[str, List[Dict[str, object]]] = {}
        for lab, frames, ctx in zip(labels, frame_streams, contexts):
            out.setdefault(lab, []).append({"frames": frames, "context": ctx})
        return out
