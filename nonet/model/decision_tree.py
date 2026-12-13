"""MDL-based context clustering (HTS ``tree`` algorithm).

Quinphone context explodes combinatorially: with ~40 phones and musical
features a full context has millions of possible values, while a single
training take supplies a few thousand phone instances.  HTS solves this by
growing a binary tree over *linguistic questions* ("Is the current phone a
vowel?", "Is the previous phone nasal?", "Is the note interval upward?") and
splitting a node only when the split pays for itself under the **Minimum
Description Length** criterion:

.. math::

    \\Delta = \\underbrace{\\frac{n\\,\\log|\\Sigma_{parent}| -
              n_L\\log|\\Sigma_L| - n_R\\log|\\Sigma_R|}{2}}_{\\text{likelihood gain}}
            + \\underbrace{\\lambda\\,(K_{L} + K_{R})\\log(n)}_{\\text{model cost}}

A split is accepted when ``Delta > 0``.  ``lambda`` is the MDL scale factor
(HTS's ``-mdlscale``, typically around 1000 for full-size corpora; because our
corpora are one take, the default here is lower so the tree can actually grow).

Both state *distributions* (MGC/F0/BAP) and state *durations* are clustered this
way.  The result is a compact set of tied states plus a question set that maps
any unseen context onto the nearest believable state — which is what lets the
engine synthesise phones the singer never actually sang.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..phones import (
    AFFRICATES,
    BACK_CONSONANTS,
    CONSONANTS,
    DIPHTHONGS,
    FRICATIVES,
    FRONT_CONSONANTS,
    GLIDES,
    LIQUIDS,
    MONOPHTHONGS,
    NASALS,
    PAUSES,
    ROUND_VOWELS,
    STOPS,
    UNVOICED_CONSONANTS,
    VOICED_CONSONANTS,
    VOWEL_BACKNESS,
    VOWEL_HEIGHT,
    VOWELS,
)
from ..types import DecisionTree

__all__ = [
    "Question",
    "QuestionSet",
    "build_default_questions",
    "MDLDecisionTree",
    "GaussianNode",
]

ContextDict = Dict[str, object]
_MISSING = object()


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    """A binary context question over a labelled phone.

    ``feature`` names the context field (e.g. ``"prev1_class"``); ``values`` is
    the set of values for which the answer is True.  ``describe`` is a
    human-readable label used by ``nonet inspect``.
    """

    feature: str
    values: frozenset
    describe: str

    def ask(self, ctx: ContextDict) -> bool:
        """True when the context satisfies this question.

        A context may carry **multiple values per attribute**: the lexical
        identity is stored under ``"cur_class"`` as an explicit *class name* in
        the default question set, but composers may also supply raw phone lists
        (``"cur_class": {"AA", "IY"}``) so an overlap test is used throughout.
        A missing feature answers ``False`` (never matches), which is the safe
        default for quinphone contexts at utterance boundaries.
        """
        value = ctx.get(self.feature, _MISSING)
        if value is _MISSING:
            return False
        if isinstance(value, (set, frozenset, list, tuple)):
            return not self.values.isdisjoint(value)
        return value in self.values


def _q(feature: str, values: Sequence, describe: str) -> Question:
    return Question(feature=feature, values=frozenset(values), describe=describe)


#: Position names in the quinphone window.
POSITIONS: Tuple[str, ...] = ("prev2", "prev1", "cur", "next1", "next2")


def build_default_questions() -> List[Question]:
    """Build the universal phonetic + musical question set.

    For every position in the quinphone window we ask the same broad class
    questions (vowel/consonant/nasal/stop/...), which is exactly how HTS
    ``questions.hed`` files are structured.  Musical questions ask about the
    pitch interval, note length, stress and note position.
    """
    qs: List[Question] = []
    classes = {
        "vowel": VOWELS,
        "diphthong": DIPHTHONGS,
        "monophthong": MONOPHTHONGS,
        "consonant": CONSONANTS,
        "voiced_consonant": VOICED_CONSONANTS,
        "unvoiced_consonant": UNVOICED_CONSONANTS,
        "stop": STOPS,
        "affricate": AFFRICATES,
        "fricative": FRICATIVES,
        "nasal": NASALS,
        "liquid": LIQUIDS,
        "glide": GLIDES,
        "sonorant": tuple(VOWELS) + NASALS + LIQUIDS + GLIDES,
        "obstruent": STOPS + AFFRICATES + FRICATIVES,
        "pause": PAUSES,
        "front": FRONT_CONSONANTS + VOWEL_BACKNESS["front"],
        "back": BACK_CONSONANTS + VOWEL_BACKNESS["back"],
        "rounded": ROUND_VOWELS,
        "high_vowel": VOWEL_HEIGHT["high"],
        "low_vowel": VOWEL_HEIGHT["low"],
        "labial": ("P", "B", "M", "F", "V", "W"),
        "coronal": ("T", "D", "S", "Z", "N", "L", "TH", "DH"),
        "dorsal": ("K", "G", "NG", "Y"),
    }
    for pos in POSITIONS:
        for cname, phones in classes.items():
            qs.append(_q(f"{pos}_class", phones, f"{pos} is {cname.replace('_', ' ')}"))
        # explicit per-phone questions (HTS includes these for frequent phones)
        for phone in ("AA", "IY", "AH", "N", "S", "T", "L", "R", "M", "sil", "pau"):
            qs.append(_q(f"{pos}_phone", (phone,), f"{pos} is {phone}"))

    # ---------------- musical questions -----------------------------------
    qs.extend([
        _q("pitch_class", ("low",), "note is low in the singer's range"),
        _q("pitch_class", ("mid",), "note is mid-range"),
        _q("pitch_class", ("high",), "note is high in the singer's range"),
        _q("interval_class", ("up",), "note attacks upward from the previous note"),
        _q("interval_class", ("down",), "note attacks downward"),
        _q("interval_class", ("same",), "note repeats the previous pitch"),
        _q("interval_class", ("leap_up",), "upward leap of a 4th or more"),
        _q("interval_class", ("leap_down",), "downward leap of a 4th or more"),
        _q("note_position", ("initial",), "phone is note-initial"),
        _q("note_position", ("final",), "phone is at the end of a note"),
        _q("note_length", ("short",), "note is shorter than 200 ms"),
        _q("note_length", ("long",), "note is longer than 600 ms"),
        _q("stress", (1, 2), "syllable is stressed"),
        _q("stress", (0,), "syllable is unstressed"),
        _q("legato", (True,), "phone is inside a slur/tie"),
        _q("phrase_pos", ("start",), "phone is at the start of a phrase"),
        _q("phrase_pos", ("end",), "phone is at the end of a phrase"),
    ])
    return qs


class QuestionSet:
    """Wrapper providing fast index-based question access."""

    def __init__(self, questions: Optional[Sequence[Question]] = None) -> None:
        self.questions: List[Question] = list(questions or build_default_questions())

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int) -> Question:
        return self.questions[idx]

    def answers(self, ctx: ContextDict) -> np.ndarray:
        """Boolean vector of every question's answer for one context."""
        return np.array([q.ask(ctx) for q in self.questions], dtype=bool)

    def to_dicts(self) -> List[Dict[str, object]]:
        return [
            {"feature": q.feature, "values": sorted(map(str, q.values)), "describe": q.describe}
            for q in self.questions
        ]

    @classmethod
    def from_dicts(cls, rows: Sequence[Dict[str, object]]) -> "QuestionSet":
        qs = [
            Question(
                feature=str(r["feature"]),
                values=frozenset(r["values"]),  # type: ignore[arg-type]
                describe=str(r["describe"]),
            )
            for r in rows
        ]
        return cls(qs)


# ---------------------------------------------------------------------------
# Tree nodes
# ---------------------------------------------------------------------------


@dataclass
class GaussianNode:
    """Sufficient statistics of a cluster node (diagonal Gaussian)."""

    mean: np.ndarray
    var: np.ndarray
    count: float
    indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def log_det(self, floor: float = 1e-6) -> float:
        return float(np.sum(np.log(np.maximum(self.var, floor))))

    def split_cost(self, left: "GaussianNode", right: "GaussianNode", mdl_scale: float) -> float:
        """MDL objective for splitting this node into ``left``/``right``.

        Higher is better; the split is accepted when the value is positive::

            Delta = 0.5 * ( n*log|S| - nL*log|SL| - nR*log|SR| )      (gain)
                  - mdl_scale * 0.5 * (K_L + K_R) * log(n)            (cost)

        ``K = 2*dim`` free parameters per child (mean + variance).
        """
        n = max(self.count, 1e-9)
        nl = max(left.count, 1e-9)
        nr = max(right.count, 1e-9)
        dim = self.mean.shape[0]
        gain = 0.5 * (
            n * self.log_det() - nl * left.log_det() - nr * right.log_det()
        )
        n_params = 2 * dim
        cost = 0.5 * mdl_scale * n_params * np.log(max(n, 2.0))
        return float(gain - cost)

    @classmethod
    def from_frames(cls, frames: np.ndarray, indices: Optional[np.ndarray] = None) -> "GaussianNode":
        frames = np.atleast_2d(frames)
        if frames.shape[0] == 0:
            d = frames.shape[1] if frames.ndim == 2 else 1
            return cls(np.zeros(d), np.ones(d), 0.0,
                       np.zeros(0, dtype=np.int64) if indices is None else indices)
        m = frames.mean(axis=0)
        v = np.maximum(frames.var(axis=0), 1e-4)
        idx = np.arange(frames.shape[0]) if indices is None else indices
        return cls(m, v, float(frames.shape[0]), idx)


# ---------------------------------------------------------------------------
# The tree
# ---------------------------------------------------------------------------


@dataclass
class MDLDecisionTree:
    """Binary MDL question tree over context, producing diagonal Gaussians."""

    question_set: QuestionSet
    max_depth: int = 12
    min_leaf_count: int = 12
    mdl_scale: float = 1.0

    def build(
        self, frames: np.ndarray, answers: np.ndarray
    ) -> DecisionTree:
        """Grow the tree.

        Parameters
        ----------
        frames:
            ``(n_samples, dim)`` parameter vectors (one row per training frame).
        answers:
            ``(n_samples, n_questions)`` boolean matrix — precomputed
            :meth:`QuestionSet.answers` for each frame's context.
        """
        frames = np.atleast_2d(np.asarray(frames, dtype=np.float64))
        answers = np.asarray(answers, dtype=bool)
        if answers.ndim == 1:
            answers = answers[:, None]
        tree = DecisionTree()
        root_idx = np.arange(frames.shape[0], dtype=np.int64)

        def node_stats(idx: np.ndarray) -> GaussianNode:
            return GaussianNode.from_frames(frames[idx], idx)

        # create root leaf
        root = node_stats(root_idx)
        node_means: Dict[int, np.ndarray] = {}
        node_vars: Dict[int, np.ndarray] = {}

        def make_leaf(node: GaussianNode) -> int:
            i = tree.add_leaf(node.mean, node.var)
            node_means[i] = node.mean
            node_vars[i] = node.var
            return i

        root_node = make_leaf(root)
        # queue of (tree_node_index, sample_indices, depth)
        queue: List[Tuple[int, np.ndarray, int]] = [(root_node, root_idx, 0)]
        tree.n_leaves = 1
        while queue:
            tid, idx, depth = queue.pop(0)
            if depth >= self.max_depth or idx.size < 2 * self.min_leaf_count:
                continue
            parent = node_stats(idx)
            best_gain = 0.0
            best_q = -1
            best_split: Optional[Tuple[np.ndarray, np.ndarray]] = None
            sub = answers[idx]
            for qi in range(sub.shape[1]):
                mask = sub[:, qi]
                nl = int(mask.sum())
                if nl < self.min_leaf_count or (idx.size - nl) < self.min_leaf_count:
                    continue
                left_idx, right_idx = idx[mask], idx[~mask]
                ln = node_stats(left_idx)
                rn = node_stats(right_idx)
                gain = parent.split_cost(ln, rn, self.mdl_scale)
                if gain > best_gain:
                    best_gain = gain
                    best_q = qi
                    best_split = (left_idx, right_idx)
            if best_split is None:
                continue
            # turn this leaf into an internal node and add two leaves
            left_i = make_leaf(node_stats(best_split[0]))
            right_i = make_leaf(node_stats(best_split[1]))
            tree.question_ids[tid] = best_q
            tree.children[tid] = (left_i, right_i)
            tree.n_leaves += 1
            queue.append((left_i, best_split[0], depth + 1))
            queue.append((right_i, best_split[1], depth + 1))
        return tree

    # ------------------------------------------------------------------ apply
    def traverse(self, tree: DecisionTree, ctx: ContextDict) -> int:
        """Walk the tree for one context, returning the leaf index."""
        node = 0
        guard = 0
        while tree.question_ids[node] >= 0:
            qid = tree.question_ids[node]
            q = self.question_set[qid]
            go_right = 0 if q.ask(ctx) else 1
            node = tree.children[node][go_right]
            guard += 1
            if guard > len(tree.question_ids) + 2:
                break
        return node

    def traverse_batch(self, tree: DecisionTree, answers: np.ndarray) -> np.ndarray:
        """Vectorised traversal: ``answers`` is ``(n, n_questions)`` bool."""
        answers = np.atleast_2d(answers)
        n = answers.shape[0]
        qids_arr = np.asarray(tree.question_ids, dtype=np.int64)
        left_arr = np.array([c[0] for c in tree.children], dtype=np.int64)
        right_arr = np.array([c[1] for c in tree.children], dtype=np.int64)
        node = np.zeros(n, dtype=np.int64)
        guard = 0
        limit = len(qids_arr) + 2
        while guard < limit:
            q = qids_arr[node]
            active = q >= 0
            if not np.any(active):
                break
            rows = np.flatnonzero(active)
            ans = answers[rows, q[rows]]
            node[rows] = np.where(ans, left_arr[node[rows]], right_arr[node[rows]])
            guard += 1
        return node


def tree_to_state_params(tree: DecisionTree, ctx: ContextDict, question_set: QuestionSet) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(mean, var)`` of the leaf reached by ``ctx``."""
    builder = MDLDecisionTree(question_set)
    leaf = builder.traverse(tree, ctx)
    return tree.means[leaf], tree.variances[leaf]
