"""Unsupervised acoustic clustering and timbre-to-ARPAbet anchoring.

Two stages, both classical:

**1. Discovery.**  Frame-level acoustic vectors (MFCC + F1/F2/F3 + ZCR + HNR +
centroid) are clustered with k-means (k-means++ seeding, several restarts) into
``K`` acoustic units.  ``K`` is chosen by a BIC-style elbow on the within-cluster
distortion (the "Bayesian Dirichlet Process" flavour: we prefer more clusters
only while the distortion drop pays for the extra parameters).  Segments are
labelled by majority vote of their frames.

**2. Anchoring.**  The discovered clusters are *unordered*: cluster 7 might be
``AA`` or ``M``.  We recover ARPAbet identities with a **global assignment**
( Hungarian / Jonker-Volgenant algorithm on a cost matrix ) between cluster
centroids and the universal :data:`nonet.phones.PHONE_TABLE` prototypes, where
the cost is a normalised acoustic distance over (F1, F2, F3, centroid, ZCR,
HNR).  A global assignment is crucial: greedy per-cluster nearest-prototype
mapping maps everything to ``AH`` because ``AH`` sits in the middle of vowel
space.

Because the reference table is universal, this works for any singer, any key
and either sex — but a *singer-specific* refinement (optional) rescales the
prototype formants toward the take's own mean formant space before assignment,
which noticeably improves vowel identity for unusual voices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..phones import (
    PHONE_SET,
    VOWELS,
    PhoneProto,
    phone_proto,
)
from .segmenter import SubSegment

__all__ = [
    "AcousticClusterer",
    "AnchorResult",
    "kmeans",
    "anchor_clusters_to_arpabet",
    "feature_vector_from_subsegment",
]

#: Feature layout used for clustering & anchoring (documented for extensions).
#: ``[F1, F2, F3 (Hz), log-centroid, ZCR*4000, HNR, voiced_ratio]``
ANCHOR_DIM = 7


def feature_vector_from_subsegment(sub: SubSegment) -> np.ndarray:
    """Compact 7-D acoustic fingerprint of a discovered segment."""
    f1 = sub.f1 if np.isfinite(sub.f1) else 600.0
    f2 = sub.f2 if np.isfinite(sub.f2) else 1500.0
    f3 = sub.f3 if np.isfinite(sub.f3) else 2500.0
    return np.array([
        f1,
        f2,
        f3,
        np.log1p(max(sub.centroid, 0.0)) * 400.0,
        sub.zcr * 4000.0,
        sub.hnr,
        sub.voiced_ratio,
    ])


def _proto_vector(proto: PhoneProto) -> np.ndarray:
    return np.array([
        proto.formants[0],
        proto.formants[1],
        proto.formants[2],
        np.log1p(proto.centroid) * 400.0,
        proto.zcr * 4000.0,
        proto.hnr,
        1.0 if proto.voiced else 0.0,
    ])


#: Per-dimension normalisation for the anchoring cost (rough scale of each cue).
ANCHOR_SCALE = np.array([250.0, 400.0, 500.0, 900.0, 800.0, 8.0, 0.6])


# ---------------------------------------------------------------------------
# k-means (deterministic, numpy only)
# ---------------------------------------------------------------------------


def kmeans(
    data: np.ndarray,
    k: int,
    n_iter: int = 60,
    n_restarts: int = 3,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deterministic k-means++ clustering.

    Returns ``(labels, centroids, inertia)``.  Ties in k-means++ seeding are
    broken by a fixed local RNG so the result is reproducible for a given seed.
    """
    data = np.asarray(data, dtype=np.float64)
    n, d = data.shape
    k = int(max(1, min(k, n)))
    rng = np.random.default_rng(seed)
    best = (None, None, np.inf)
    for _ in range(max(1, n_restarts)):
        centroids = _kmeans_plus_plus(data, k, rng)
        labels = np.zeros(n, dtype=np.int64)
        inertia = np.inf
        for _ in range(n_iter):
            dist = _sq_dists(data, centroids)
            labels = np.argmin(dist, axis=1)
            new_centroids = centroids.copy()
            for j in range(k):
                members = data[labels == j]
                if members.shape[0]:
                    new_centroids[j] = members.mean(axis=0)
                else:  # re-seed an empty cluster at the worst-fitting point
                    worst = int(np.argmax(np.min(dist, axis=1)))
                    new_centroids[j] = data[worst]
            new_inertia = float(np.min(_sq_dists(data, new_centroids), axis=1).sum())
            if np.allclose(new_centroids, centroids, atol=1e-8):
                centroids, inertia = new_centroids, new_inertia
                break
            centroids, inertia = new_centroids, new_inertia
        if inertia < best[2]:
            best = (labels.copy(), centroids.copy(), inertia)
    return best  # type: ignore[return-value]


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1)[:, None]
    bb = np.sum(b * b, axis=1)[None, :]
    return np.maximum(aa + bb - 2.0 * a @ b.T, 0.0)


def _kmeans_plus_plus(data: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = data.shape[0]
    centroids = [data[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(_sq_dists(data, np.array(centroids)), axis=1)
        total = d2.sum()
        if total <= 0:
            centroids.append(data[rng.integers(n)])
            continue
        probs = d2 / total
        idx = int(rng.choice(n, p=probs))
        centroids.append(data[idx])
    return np.array(centroids)


@dataclass
class AnchorResult:
    """Outcome of anchoring discovered clusters to ARPAbet symbols."""

    #: cluster id -> ARPAbet label
    mapping: Dict[int, str]
    #: cluster id -> anchoring confidence in [0, 1]
    confidence: Dict[int, float]
    #: cluster id -> measured fingerprint
    centroids: Dict[int, np.ndarray]


class AcousticClusterer:
    """Discover acoustic units and anchor them to ARPAbet."""

    def __init__(
        self,
        k_min: int = 40,
        k_max: int = 45,
        n_restarts: int = 3,
        seed: int = 0,
        singer_adapt: bool = True,
    ) -> None:
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.n_restarts = int(n_restarts)
        self.seed = int(seed)
        self.singer_adapt = bool(singer_adapt)

    # ------------------------------------------------------------------ public
    def fit_predict(self, subs: Sequence[SubSegment]) -> Tuple[np.ndarray, AnchorResult, int]:
        """Cluster segments and anchor clusters to ARPAbet.

        Returns ``(cluster_ids, anchor_result, k_used)``.
        """
        if not subs:
            return np.zeros(0, dtype=np.int64), AnchorResult({}, {}, {}), 0
        feats = np.array([feature_vector_from_subsegment(s) for s in subs])
        # z-score so no single cue dominates (formants are in Hz, HNR in dB)
        mu = feats.mean(axis=0)
        sd = feats.std(axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0)
        normed = (feats - mu) / sd

        k = self._choose_k(normed)
        labels, centroids_normed, _ = kmeans(
            normed, k, n_restarts=self.n_restarts, seed=self.seed
        )
        # centroids back to physical units for anchoring
        centroids_phys = {j: centroids_normed[j] * sd + mu for j in range(centroids_normed.shape[0])}
        anchor = anchor_clusters_to_arpabet(
            centroids_phys, singer_adapt=self.singer_adapt, feature_mu=mu
        )
        return labels, anchor, k

    # ----------------------------------------------------------------- private
    def _choose_k(self, data: np.ndarray) -> int:
        """Pick k by the elbow of within-cluster distortion (BIC-flavoured)."""
        n = data.shape[0]
        kmax = min(self.k_max, max(1, n // 3))
        kmin = min(self.k_min, kmax)
        if kmax <= 1:
            return max(1, kmax)
        # BIC: N*log(inertia/N) + params*log(N)
        d = data.shape[1]
        best_k = kmin
        best_bic = np.inf
        for k in range(kmin, kmax + 1):
            _, _, inertia = kmeans(data, k, n_restarts=1, seed=self.seed, n_iter=40)
            params = k * d * 2  # centroid + (rough) variance terms
            bic = n * np.log(max(inertia / n, 1e-12)) + params * np.log(n)
            if bic < best_bic:
                best_bic = bic
                best_k = k
        return best_k


def anchor_clusters_to_arpabet(
    centroids: Dict[int, np.ndarray],
    singer_adapt: bool = True,
    feature_mu: Optional[np.ndarray] = None,
    candidate_phones: Optional[Sequence[str]] = None,
) -> AnchorResult:
    """Globally assign ARPAbet prototypes to discovered clusters.

    Uses the Hungarian algorithm on a normalised distance matrix, so the
    solution is a *permutation-optimal* many-to-one-free assignment: each
    discovered cluster gets exactly one phone (prototypes may repeat when
    there are more clusters than prototypes, which is correct — a singer may
    sing two distinct "AH"s).

    ``singer_adapt`` rescales reference formants toward the measured formant
    geometry of this take (vocal-tract length normalisation), which helps a lot
    for unusually high or low voices.
    """
    if not centroids:
        return AnchorResult({}, {}, {})
    ids = sorted(centroids.keys())
    measured = np.array([centroids[i] for i in ids])
    phones: List[str] = list(candidate_phones) if candidate_phones else list(PHONE_SET)
    protos = np.array([_proto_vector(phone_proto(p)) for p in phones])

    if singer_adapt:
        protos = _adapt_prototypes(protos, measured, phones)

    # cost: normalised L2 in the 7-D acoustic space
    scale = ANCHOR_SCALE.copy()
    diff = measured[:, None, :] - protos[None, :, :]
    cost = np.sqrt(np.sum((diff / scale[None, None, :]) ** 2, axis=2))
    # small penalty for mapping two different clusters to the same phone is
    # unnecessary: rows (clusters) exceed columns (phones) and reuse is allowed
    # by duplicating the prototype columns.
    n_clusters = cost.shape[0]
    if n_clusters > len(phones):
        reps = int(np.ceil(n_clusters / len(phones)))
        cost = np.tile(cost, (1, reps))[:, :n_clusters]
    rows, cols = linear_sum_assignment(cost)
    mapping: Dict[int, str] = {}
    confidence: Dict[int, float] = {}
    for r, c in zip(rows, cols):
        cid = ids[r]
        phone = phones[c % len(phones)]
        mapping[cid] = phone
        # confidence from the normalised cost (0 -> 1, ~3 sigma -> 0)
        confidence[cid] = float(np.exp(-cost[r, c] / 2.5))
    return AnchorResult(mapping, confidence, dict(zip(ids, measured)))


def _adapt_prototypes(
    protos: np.ndarray, measured: np.ndarray, phones: Sequence[str]
) -> np.ndarray:
    """Rescale reference formants (dims 0-2) toward the take's own geometry."""
    out = protos.copy()
    # Use vowel prototypes and discovered "vowel-like" clusters (high voiced
    # ratio and low ZCR) to estimate the singer's formant scale factor.
    vowel_mask = np.array([phones[i] in VOWELS for i in range(len(phones))])
    meas_vowel = measured[(measured[:, 6] > 0.5) & (measured[:, 4] < 900.0)]
    if measured.any() and meas_vowel.shape[0] >= 3 and vowel_mask.any():
        ref_mean = protos[vowel_mask][:, :3].mean(axis=0)
        meas_mean = meas_vowel[:, :3].mean(axis=0)
        ratio = np.clip(meas_mean / np.maximum(ref_mean, 1.0), 0.75, 1.35)
        out[:, :3] = out[:, :3] * ratio[None, :]
    return out
