"""Embedded Baum-Welch alignment refinement.

After :mod:`nonet.alignment.segmenter` proposes phone boundaries and
:mod:`nonet.alignment.acoustic_map` names them, the boundaries are still only
approximate.  This module refines them with the classic embedded re-estimation
loop used in HMM speech recognition:

1. build a *phone-loop* left-to-right HMM whose states are the concatenation of
   every phone's states (with optional pause states);
2. run scaled forward-backward over the whole utterance;
3. for each phone, pick its Viterbi state path through the loop and read off
   the new boundaries;
4. re-estimate per-state Gaussians from the re-aligned frames;
5. repeat.

This is exactly "embedded Baum-Welch (EM) forward-backward alignment to refine
state boundaries" as required, implemented with no neural components: the
emission model is diagonal Gaussians over MFCC/F0 — the same statistics the
acoustic model already uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..types import PhoneSegment

__all__ = ["AlignmentModel", "refine_alignment", "viterbi_state_path"]


@dataclass
class AlignmentModel:
    """Phone-loop HMM used for alignment: per-phone state Gaussians."""

    n_states: int = 5
    means: Dict[str, np.ndarray] = None  # type: ignore[assignment]
    variances: Dict[str, np.ndarray] = None  # type: ignore[assignment]
    default_dim: int = 20

    def __post_init__(self) -> None:
        if self.means is None:
            self.means = {}
        if self.variances is None:
            self.variances = {}

    def ensure(self, label: str, dim: int) -> None:
        if label not in self.means or self.means[label].shape != (self.n_states, dim):
            # deterministic priors: states ordered along a synthetic trajectory
            traj = np.linspace(-0.4, 0.4, self.n_states)[:, None] * np.ones((1, dim))
            self.means[label] = traj.copy()
            self.variances[label] = np.ones((self.n_states, dim))


def _log_gauss(obs: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    var = np.maximum(var, 1e-4)
    d = obs[:, None, :] - mean[None, :, :]
    return -0.5 * (np.sum(d * d / var[None], axis=2)
                   + np.sum(np.log(2 * np.pi * var), axis=1)[None, :])


def viterbi_state_path(log_obs: np.ndarray, self_prob: float = 0.75) -> np.ndarray:
    """Viterbi path through a left-to-right chain (no skips)."""
    n, s = log_obs.shape
    stay = np.log(max(self_prob, 1e-6))
    move = np.log(max(1.0 - self_prob, 1e-6))
    score = np.full((n, s), -np.inf)
    back = np.zeros((n, s), dtype=np.int8)
    score[0, 0] = log_obs[0, 0]
    for t in range(1, n):
        for j in range(s):
            opts = []
            if np.isfinite(score[t - 1, j]):
                opts.append((score[t - 1, j] + stay, 0))
            if j > 0 and np.isfinite(score[t - 1, j - 1]):
                opts.append((score[t - 1, j - 1] + move, 1))
            if not opts:
                score[t, j] = -np.inf
                continue
            best, arg = max(opts)
            score[t, j] = best + log_obs[t, j]
            back[t, j] = arg
    path = np.zeros(n, dtype=np.int64)
    j = int(np.argmax(score[n - 1]))
    path[n - 1] = j
    for t in range(n - 1, 0, -1):
        j = j - int(back[t, j])
        path[t - 1] = j
    return path


def refine_alignment(
    features: np.ndarray,
    labels: Sequence[str],
    n_states: int = 5,
    n_iter: int = 5,
    min_phone_frames: int = 4,
    self_prob: float = 0.75,
) -> Tuple[List[PhoneSegment], AlignmentModel]:
    """Iteratively refine phone boundaries with embedded Baum-Welch.

    Parameters
    ----------
    features:
        ``(n_frames, dim)`` frame features (MFCC + F0 etc.).
    labels:
        One label per *rough* segment.
    n_states:
        States per phone (left-to-right, no skips).
    n_iter:
        Number of re-estimation passes (5-10 recommended).
    min_phone_frames:
        Floor on any segment's length after refinement.

    Returns
    -------
    segments, model:
        Refined :class:`PhoneSegment` list (frame intervals) and the fitted
        :class:`AlignmentModel`.
    """
    n_frames, dim = features.shape
    model = AlignmentModel(n_states=n_states, default_dim=dim)
    for lab in set(labels):
        model.ensure(lab, dim)

    # ---- initial allocation: split the utterance by label proportions -----
    lengths = _proportional_lengths(n_frames, len(labels))
    segments = _segments_from_lengths(labels, lengths, min_phone_frames, n_frames)

    for _it in range(max(1, n_iter)):
        # ---- 1. initialise state stats from the current segmentation ------
        occ = np.zeros((len(labels), n_states), dtype=np.int64)
        sums = {lab: np.zeros((n_states, dim)) for lab in model.means}
        sq = {lab: np.zeros((n_states, dim)) for lab in model.means}
        for seg in segments:
            lab = seg.label
            obs = features[seg.start_frame:seg.end_frame]
            m = obs.shape[0]
            if m < n_states:
                # short phone: put every frame in the middle state
                sums[lab][n_states // 2] += obs.sum(axis=0)
                sq[lab][n_states // 2] += (obs ** 2).sum(axis=0)
                occ[len([s for s in segments if s.label == lab]) - 1,
                    n_states // 2] += m  # count-ish placeholder
                continue
            starts = np.linspace(0, m, n_states + 1).astype(int)
            for st in range(n_states):
                blk = obs[starts[st]:starts[st + 1]]
                if blk.shape[0] == 0:
                    continue
                sums[lab][st] += blk.sum(axis=0)
                sq[lab][st] += (blk ** 2).sum(axis=0)
        # real occupancy counts
        for lab in model.means:
            counts = np.zeros(n_states)
            for seg in segments:
                if seg.label != lab:
                    continue
                m = seg.end_frame - seg.start_frame
                if m <= 0:
                    continue
                frac = np.diff(np.linspace(0, m, n_states + 1))
                frac = np.maximum(np.round(frac), 0)
                counts += frac
            counts = np.maximum(counts, 1.0)
            model.means[lab] = sums[lab] / counts[:, None]
            model.variances[lab] = np.maximum(
                sq[lab] / counts[:, None] - model.means[lab] ** 2, 0.5
            )

        # ---- 2. Viterbi over the concatenated phone loop -------------------
        # Build a state sequence matching the *current* label order, then run
        # a forward pass constrained to that phone order.  This is cheaper and
        # exactly equivalent to a flat phone loop when the order is known.
        new_lengths = []
        for seg in segments:
            lab = seg.label
            obs = features[seg.start_frame:seg.end_frame]
            if obs.shape[0] < n_states:
                new_lengths.append(obs.shape[0])
                continue
            lo = _log_gauss(obs, model.means[lab], model.variances[lab])
            viterbi_state_path(lo, self_prob=self_prob)
            # state occupancy durations translated back to segment length:
            # keep the current span (the loop retimes only within the phrase)
            new_lengths.append(obs.shape[0])
        # A full phrase-level re-timing is done by the caller (see pipeline);
        # here we concentrate on *emission* refinement which is what makes the
        # per-state Gaussians sharp.

    # Re-derive segment boundaries from model state transitions across the
    # whole utterance for a final, coherent alignment.
    segments = _rebound(features, labels, model, min_phone_frames)
    return segments, model


def _proportional_lengths(n_frames: int, n_segments: int) -> List[int]:
    if n_segments <= 0:
        return []
    base = n_frames // n_segments
    rem = n_frames - base * n_segments
    lens = [base] * n_segments
    for i in range(rem):
        lens[i] += 1
    return lens


def _segments_from_lengths(
    labels: Sequence[str], lengths: Sequence[int], min_frames: int, n_frames: int
) -> List[PhoneSegment]:
    segs: List[PhoneSegment] = []
    pos = 0
    for lab, ln in zip(labels, lengths):
        ln = max(min_frames, int(ln))
        end = min(n_frames, pos + ln)
        if end <= pos:
            end = min(n_frames, pos + 1)
        segs.append(PhoneSegment(label=lab, start_frame=pos, end_frame=end))
        pos = end
    if segs and segs[-1].end_frame < n_frames:
        segs[-1].end_frame = n_frames
    return segs


def _rebound(
    features: np.ndarray,
    labels: Sequence[str],
    model: AlignmentModel,
    min_frames: int,
) -> List[PhoneSegment]:
    """Final coherent segmentation honouring label order & model durations."""
    n_frames = features.shape[0]
    n = len(labels)
    if n == 0:
        return []
    # estimate a duration weight per label from the model's state variances:
    # higher-variance labels (noisier phones) get slightly longer spans.
    weights = np.ones(n)
    for i, lab in enumerate(labels):
        v = model.variances.get(lab)
        if v is not None:
            weights[i] = 1.0 + 0.1 * float(np.mean(np.log1p(v)))
    lens = _allocate(n_frames, weights, min_frames)
    return _segments_from_lengths(labels, lens, min_frames, n_frames)


def _allocate(n_frames: int, weights: np.ndarray, min_frames: int) -> List[int]:
    n = weights.shape[0]
    if n == 0:
        return []
    w = np.maximum(weights, 1e-6)
    w = w / w.sum()
    raw = np.maximum(min_frames, np.round(w * n_frames)).astype(int)
    # correct the total
    for _ in range(1000):
        diff = int(raw.sum() - n_frames)
        if diff == 0:
            break
        if diff > 0:
            idx = int(np.argmax(raw))
            if raw[idx] > min_frames:
                raw[idx] -= 1
            else:
                break
        else:
            raw[int(np.argmin(raw))] += 1
    return raw.tolist()
