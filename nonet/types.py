"""Shared dataclasses and type aliases used across NONET-TVS.

Keeping the core containers in one place makes the HMM / vocoder / autopitch
modules easy to reason about and keeps the serialiser honest (one place defines
everything that ends up inside a ``.nonet`` archive).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
FloatArray = np.ndarray  # float64
IntArray = np.ndarray  # int64


class NonetError(Exception):
    """Base exception for all NONET-TVS errors."""


class VocoderError(NonetError):
    """Raised when analysis/synthesis fails or a backend is unavailable."""


class ScoreError(NonetError):
    """Raised for malformed MusicXML / score problems."""


class ModelFormatError(NonetError):
    """Raised when a ``.nonet`` file cannot be parsed."""


class AlignmentError(NonetError):
    """Raised when phoneme discovery cannot produce a usable labelling."""


# ---------------------------------------------------------------------------
# Acoustic analysis
# ---------------------------------------------------------------------------


@dataclass
class AcousticFeatures:
    """Frame-level acoustic features extracted from a training utterance.

    All arrays are time-aligned on ``frame_period`` (default 5 ms).

    Attributes
    ----------
    f0:
        Fundamental frequency in Hz, 0.0 on unvoiced frames.
    vuv:
        1.0 voiced / 0.0 unvoiced mask (per frame).
    mgc:
        Mel-generalised cepstrum, shape ``(n_frames, mgc_order + 1)``.
    bap:
        Band aperiodicity in dB, shape ``(n_frames, n_bands)``.
    sample_rate, frame_period, hop_length:
        Analysis configuration.
    """

    f0: FloatArray
    vuv: FloatArray
    mgc: FloatArray
    bap: FloatArray
    sample_rate: int
    frame_period: float = 5.0
    ff_order: int = 60
    alpha: float = 0.42
    gamma: float = 0.0
    backend: str = "numpy"

    @property
    def n_frames(self) -> int:
        return int(self.f0.shape[0])

    @property
    def mgc_order(self) -> int:
        return int(self.mgc.shape[1] - 1)

    @property
    def n_bap(self) -> int:
        return int(self.bap.shape[1])

    @property
    def log_f0(self) -> FloatArray:
        """Continuous log-F0 with unvoiced frames interpolated from voiced ones."""
        return interpolate_f0(np.log(np.maximum(self.f0, 1e-8)), self.vuv)


def interpolate_f0(log_f0: FloatArray, vuv: FloatArray) -> FloatArray:
    """Linearly interpolate unvoiced (and leading/trailing) frames of log-F0.

    Statistical models need a continuous F0 track even across unvoiced spans;
    the binary V/UV mask is modelled separately.  If *no* frame is voiced we
    return zeros (fully unvoiced utterance).
    """
    log_f0 = np.asarray(log_f0, dtype=np.float64)
    voiced = np.asarray(vuv) > 0.5
    if not np.any(voiced):
        return np.zeros_like(log_f0)
    idx = np.arange(log_f0.shape[0])
    out = log_f0.copy()
    out[~voiced] = np.interp(idx[~voiced], idx[voiced], log_f0[voiced])
    return out


# ---------------------------------------------------------------------------
# Labelling: discovered / assigned phone segments
# ---------------------------------------------------------------------------


@dataclass
class PhoneSegment:
    """One phoneme instance placed on the frame timeline.

    Attributes
    ----------
    label:
        ARPAbet symbol (``"pau"`` for silence/pause).
    start_frame, end_frame:
        Half-open frame interval ``[start, end)``.
    score:
        Confidence of the acoustic-to-ARPAbet anchoring (0..1).
    cluster:
        The discovered acoustic cluster id this segment came from (optional).
    """

    label: str
    start_frame: int
    end_frame: int
    score: float = 1.0
    cluster: int = -1

    @property
    def n_frames(self) -> int:
        return max(0, self.end_frame - self.start_frame)


@dataclass
class Phrase:
    """A silence-delimited phrase of phone segments (a training/synth unit)."""

    segments: List[PhoneSegment]

    @property
    def start_frame(self) -> int:
        return self.segments[0].start_frame if self.segments else 0

    @property
    def end_frame(self) -> int:
        return self.segments[-1].end_frame if self.segments else 0


# ---------------------------------------------------------------------------
# Musical context (used for quinphone labelling on both train & synth sides)
# ---------------------------------------------------------------------------


@dataclass
class MusicalContext:
    """Musical attributes attached to a phone for context labelling.

    Per HTS conventions the linguistic feature stream encodes, for each phone,
    a +/- 2 phone window (quinphone) plus musical properties.  ``MusicalNote``
    describes the note the phone belongs to.
    """

    #: MIDI note number of the note this phone sits in (float to allow microtonal).
    midi_pitch: float = 60.0
    #: Previous / next note pitch (for interval questions); None at boundaries.
    prev_midi: Optional[float] = None
    next_midi: Optional[float] = None
    #: Onset frame of the enclosing note (frames).
    note_onset: int = 0
    #: Duration of the enclosing note in frames.
    note_length: int = 10
    #: Which portion of the note the phone occupies (0..1 onset time normalised).
    position_in_note: float = 0.0
    #: 1 if the phone is note-initial (attack), 0 otherwise.
    is_attack: bool = False
    #: 1 if within a slur/tie (legato), 0 otherwise.
    is_legato: bool = False
    #: Phrase-level normalised position (0 at phrase start, 1 at phrase end).
    phrase_position: float = 0.0
    #: Syllable stress 0/1/2 (from lyric/CMUdict stress or default 1).
    stress: int = 1


@dataclass
class LabeledPhone:
    """A phone with full quinphone context — the unit the decision tree splits."""

    label: str
    prev2: str = "pau"
    prev1: str = "pau"
    next1: str = "pau"
    next2: str = "pau"
    context: MusicalContext = field(default_factory=MusicalContext)
    start_frame: int = 0
    end_frame: int = 0
    #: Index into the owning phrase (needed to fetch per-segment data).
    phrase_index: int = 0
    segment_index: int = 0

    @property
    def n_frames(self) -> int:
        return max(1, self.end_frame - self.start_frame)


# ---------------------------------------------------------------------------
# Trained model containers
# ---------------------------------------------------------------------------

#: Stream keys used throughout the model. Each state has mean/var per stream.
STREAM_MGC = "mgc"
STREAM_LF0 = "lf0"
STREAM_BAP = "bap"
STREAMS: Tuple[str, ...] = (STREAM_MGC, STREAM_LF0, STREAM_BAP)


@dataclass
class GaussianStats:
    """Diagonal-Gaussian parameters for one HMM state (all streams)."""

    means: Dict[str, FloatArray] = field(default_factory=dict)
    variances: Dict[str, FloatArray] = field(default_factory=dict)

    def dim(self, stream: str) -> int:
        return int(self.means[stream].shape[0])


@dataclass
class StateDurationModel:
    """Gaussian duration stats for one HMM state (frames)."""

    mean: float = 5.0
    var: float = 4.0


@dataclass
class GVStats:
    """Global-variance statistics per stream (for GV post-filtering)."""

    means: Dict[str, float] = field(default_factory=dict)
    variances: Dict[str, float] = field(default_factory=dict)


@dataclass
class DecisionTree:
    """Binary MDL decision tree over context questions for one state-stream.

    Leaf node parameters are diagonal Gaussians.  Internal nodes hold a
    question id; ``children[i] = -1`` marks a leaf.
    """

    question_ids: List[int] = field(default_factory=list)
    children: List[Tuple[int, int]] = field(default_factory=list)
    means: List[FloatArray] = field(default_factory=list)
    variances: List[FloatArray] = field(default_factory=list)
    n_leaves: int = 1

    def add_leaf(self, mean: FloatArray, var: FloatArray) -> int:
        idx = len(self.means)
        self.means.append(np.asarray(mean, dtype=np.float64))
        self.variances.append(np.asarray(var, dtype=np.float64))
        self.question_ids.append(-1)
        self.children.append((-1, -1))
        return idx

    def is_leaf(self, node: int) -> bool:
        return self.children[node] == (-1, -1)


@dataclass
class VoiceModel:
    """Everything that gets serialised into a ``.nonet`` archive."""

    sample_rate: int = 44100
    frame_period: float = 5.0
    ff_order: int = 60
    alpha: float = 0.42
    gamma: float = 0.0
    mgc_dim: int = 61
    bap_dim: int = 5
    n_states: int = 5
    backend: str = "numpy"
    metadata: Dict[str, object] = field(default_factory=dict)
    #: Per-phone HMM state models (fallback when trees are absent).
    phone_states: Dict[str, List[GaussianStats]] = field(default_factory=dict)
    phone_durations: Dict[str, List[StateDurationModel]] = field(default_factory=dict)
    #: MDL decision trees, keyed by stream name; durations under "dur".
    trees: Dict[str, List[DecisionTree]] = field(default_factory=dict)
    gv: GVStats = field(default_factory=GVStats)
    #: Singer autopitch profile dict (see autopitch.analyzer).
    autopitch: Dict[str, object] = field(default_factory=dict)
    #: Universal reference prototypes are rebuilt from code, not stored.


@dataclass
class NoteEvent:
    """A parsed musical note with resolved ARPAbet phones and timing."""

    midi_pitch: float
    duration_beats: float
    start_beat: float
    lyric: str = ""
    phones: List[str] = field(default_factory=list)
    stress: List[int] = field(default_factory=list)
    is_tie_start: bool = False
    is_tie_continuation: bool = False
    is_rest: bool = False
    velocity: float = 1.0
    #: Filled during synthesis: start frame & total length in frames.
    start_frame: int = 0
    length_frames: int = 0
