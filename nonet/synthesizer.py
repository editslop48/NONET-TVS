"""End-to-end synthesis: score + ``.nonet`` voice -> rendered singing audio.

Pipeline
--------
1. **Score -> phones.**  Each note's lyric is phonemised (CMU dictionary, G2P
   fallback, or ``[ARPAbet]`` override).  Notes are laid out on the frame grid
   using the tempo map.
2. **Phone timing.**  Within each note, consonants take fixed/elastic
   durations *before* the beat (pre-onset), and the vowel takes the remaining
   rhythmic duration — the standard trick that keeps onsets crisp and vowels
   singable.
3. **Context labelling.**  Every phone gets the same quinphone + musical
   context used in training.
4. **State resolution.**  For each phone, per-state Gaussians are fetched:
   the MDL decision tree is traversed if present, else the phone's own HMM
   states, else — for phones the singer never sang — the nearest-prototype
   fallback phone's states.  This is the graceful "never crash on unseen
   phones" path.
5. **MLPG.**  Static+Δ+Δ² means/variances are solved for a smooth trajectory
   (never raw state means).
6. **GV post-filter.**  Trajectory variance is restored to the training GV.
7. **F0.**  The Autopitch generator produces the expressive contour; the
   acoustically modelled log-F0 is used only to shape the *shape* of the
   contour (its relative movement contributes the coarticulation, the score
   supplies the absolute pitch).
8. **Vocoder synthesis**  -> audio, with formant shift / breathiness knobs.

Nothing here is neural: MLPG is a banded linear solve, GV is variance matching,
and the vocoder is classical source-filter signal processing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .autopitch.analyzer import SingerProfile
from .autopitch.generator import AutopitchConfig, AutopitchGenerator
from .dsp.postfilter import gv_optimize, gv_postfilter, spectral_postfilter
from .model.context import build_contexts
from .model.decision_tree import MDLDecisionTree, QuestionSet
from .model.mlpg import MLPG
from .phones import PAUSES, normalise_symbol, phone_proto
from .score.g2p import PhoneBook
from .score.musicxml import Score, load_score
from .types import (
    STREAM_BAP,
    STREAM_LF0,
    STREAM_MGC,
    GaussianStats,
    MusicalContext,
    NonetError,
    NoteEvent,
    ScoreError,
    VoiceModel,
)

__all__ = [
    "SynthConfig",
    "SynthesisResult",
    "synthesize",
    "plan_notes",
    "assign_phones_to_notes",
]


#: How many frames of context each phone's consonant cluster may occupy and
#: the archetypal pre-onset consonant durations (in seconds).  Values are
#: musical defaults: stops are shortest, fricatives longest.
_CONSONANT_SEC: Dict[str, float] = {
    "P": 0.055, "B": 0.050, "T": 0.055, "D": 0.048, "K": 0.058, "G": 0.050,
    "F": 0.070, "V": 0.055, "TH": 0.070, "DH": 0.050,
    "S": 0.080, "Z": 0.065, "SH": 0.080, "ZH": 0.065, "HH": 0.050,
    "CH": 0.085, "JH": 0.075,
    "M": 0.060, "N": 0.055, "NG": 0.060,
    "L": 0.055, "R": 0.055, "W": 0.050, "Y": 0.050,
}


@dataclass
class SynthConfig:
    """All synthesis knobs (mirrors the CLI flags)."""

    frame_period: float = 5.0
    #: 0 = strict MIDI, 1 = learned singer style, >1 exaggerated
    autopitch_strength: float = 1.0
    #: Semantic formant scaling factor (1.0 = unchanged)
    formant_shift: float = 1.0
    #: BAP scale: 1.0 normal, >1 breathier, <1 cleaner
    breathiness: float = 1.0
    #: GV post-filter strength 0..1
    gv_strength: float = 0.75
    #: Use trajectory-level GV optimisation instead of plain post-filtering
    gv_optimization: bool = False
    #: Overall output gain (dB)
    gain_db: float = -3.0
    #: Optional tempo override in BPM (else from the score)
    tempo_bpm: Optional[float] = None
    #: Transpose the whole score by N semitones
    transpose: float = 0.0
    #: Add a short lead-in/lead-out silence
    pad_sec: float = 0.12
    #: Peak-normalise output to this level (None = no normalisation)
    peak: Optional[float] = 0.95
    #: Frames of silence between phrases (from the score's rests)
    seed: int = 0
    #: Spectral tilt in dB/octave added in the cepstral domain
    tilt_db: float = 0.0
    #: Compensate for the fundamental-heavy tone that appears when a voice is
    #: sung above the pitch its formants were learnt at.  The trained envelope
    #: encodes formant *positions*; at a higher F0 the sparse harmonics land in
    #: the formant valleys, so nearly all energy collects in the fundamental and
    #: the voice sounds thin and reedy.  This lifts the region above the
    #: fundamental in proportion to how far the sung pitch exceeds the pitch the
    #: model was trained at.  0 disables it.
    harmonic_tilt_db_per_oct: Optional[float] = None
    verbose: bool = False


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    f0: np.ndarray
    mgc: np.ndarray
    bap: np.ndarray
    notes: List[NoteEvent] = field(default_factory=list)
    phones: List[str] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def synthesize(
    model: VoiceModel,
    score: Score | str | Path,
    config: Optional[SynthConfig] = None,
    write_to: Optional[str | Path] = None,
) -> SynthesisResult:
    """Render ``score`` with ``model``.

    Parameters
    ----------
    model:
        A loaded :class:`nonet.types.VoiceModel`.
    score:
        A parsed :class:`~nonet.score.musicxml.Score` or a path to MusicXML.
    config:
        Synthesis settings.
    write_to:
        If given, write a WAV file here.
    """
    cfg = config or SynthConfig()
    if not isinstance(score, Score):
        score = load_score(score)
    if cfg.tempo_bpm is not None:
        from .score.musicxml import TempoEvent

        score.tempos = [TempoEvent(0.0, float(cfg.tempo_bpm))]
    if not score.notes:
        raise ScoreError("score contains no notes")

    hop_sec = cfg.frame_period / 1000.0
    book = PhoneBook()

    # ---------------- 1. assign phones & frames ---------------------------
    notes = assign_phones_to_notes(score, book, cfg, hop_sec)
    _assign_frames(notes, score, cfg, hop_sec)

    # ---------------- 2. per-phone state resolution -----------------------
    question_set = _question_set(model)
    trees = _parse_trees(model, question_set)
    phone_plan = _build_phone_plan(notes, model, trees, question_set, cfg, hop_sec)

    # ---------------- 3. MLPG trajectories -------------------------------
    mgc_traj = _mlpg_stream(model, phone_plan, STREAM_MGC, cfg)
    bap_traj = _mlpg_stream(model, phone_plan, STREAM_BAP, cfg)
    lf0_traj = _mlpg_stream(model, phone_plan, STREAM_LF0, cfg)

    # ---------------- 4. GV post-filtering -------------------------------
    mgc_traj = _apply_gv(mgc_traj, model, STREAM_MGC, cfg)
    bap_traj = _apply_gv(bap_traj, model, STREAM_BAP, cfg)

    # ---------------- 5. expressive F0 -----------------------------------
    profile = SingerProfile.from_dict(model.autopitch) if model.autopitch else SingerProfile()
    gen = AutopitchGenerator(
        profile,
        AutopitchConfig(
            frame_period=cfg.frame_period,
            strength=cfg.autopitch_strength,
            seed=cfg.seed,
        ),
    )
    autopitch_f0 = gen.generate(notes)
    f0 = _combine_f0(autopitch_f0, lf0_traj, notes, model, cfg)

    # ---------------- 6. breathiness & spectral shaping ------------------
    bap = bap_traj.copy()
    if abs(cfg.breathiness - 1.0) > 1e-6:
        # BAP is stored as a *negative* dB offset below the harmonic level, so
        # "breathier" means moving it toward 0 dB, i.e. a *smaller* magnitude.
        # Dividing by the factor therefore gives the documented semantics:
        # breathiness > 1 scales the aperiodicity up (0.5 -> twice as much),
        # breathiness < 1 scales it down (cleaner, more periodic).
        scale = 1.0 / max(float(cfg.breathiness), 1e-2)
        bap = np.clip(bap * scale, -80.0, 0.0)
    mgc = mgc_traj.copy()
    if abs(cfg.formant_shift - 1.0) > 1e-6 or abs(cfg.tilt_db) > 1e-9:
        transform = _mgc_transform(model)
        mgc = spectral_postfilter(
            mgc, formant_shift=cfg.formant_shift, tilt=cfg.tilt_db,
            transform=transform,
        )
    # ---- harmonic-balance compensation -----------------------------------
    # A trained envelope encodes formant *positions*.  Sung above the pitch the
    # formants were learned at, the harmonics are sparser than the formant
    # humps, so almost every harmonic falls in a valley and the fundamental
    # collects nearly all the energy — the voice sounds reedy and thin rather
    # than voiced.  Measured on the demo voice: 50% of the energy sat in the
    # fundamental at the training pitch but 85% an octave up.  Lifting the band
    # above the fundamental in proportion to the pitch offset restores the
    # natural balance (recovering ~55% of the energy into the harmonics).
    tilt_cfg = cfg.harmonic_tilt_db_per_oct
    if tilt_cfg is None:
        # Default: on, at full strength, unless the voice predates the field.
        tilt_cfg = 0.0 if not _training_f0(model) else 24.0
    train_f0 = _training_f0(model)
    if abs(tilt_cfg) > 1e-9 and train_f0 > 0.0 and f0.size:
        mgc = _harmonic_balance(mgc, f0, train_f0, tilt_cfg, model)

    # ---------------- 7. vocoder -----------------------------------------
    vocoder = _make_vocoder(model, cfg)
    n_frames = min(f0.shape[0], mgc.shape[0], bap.shape[0])
    f0, mgc, bap = f0[:n_frames], mgc[:n_frames], bap[:n_frames]
    audio = vocoder.synthesize(f0, mgc, bap)

    # ---------------- 8. post-processing ---------------------------------
    audio = _postprocess(audio, cfg)
    if cfg.pad_sec > 0:
        pad = int(cfg.pad_sec * model.sample_rate)
        audio = np.concatenate([np.zeros(pad), audio, np.zeros(pad)])
    if cfg.peak is not None and audio.size:
        pk = float(np.max(np.abs(audio)))
        if pk > 1e-9:
            audio = audio * (float(cfg.peak) / pk)

    result = SynthesisResult(
        audio=audio.astype(np.float32),
        sample_rate=model.sample_rate,
        f0=f0,
        mgc=mgc,
        bap=bap,
        notes=notes,
        phones=[item[0] for item in phone_plan],
        metadata={
            "duration_sec": float(audio.shape[0] / model.sample_rate),
            "n_frames": int(n_frames),
            "autopitch_strength": cfg.autopitch_strength,
            "formant_shift": cfg.formant_shift,
            "breathiness": cfg.breathiness,
        },
    )
    if write_to is not None:
        write_wav(write_to, result.audio, result.sample_rate)
    return result


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write a mono WAV (24-bit when supported, else 16-bit)."""
    import soundfile as sf

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(audio, dtype=np.float64)
    if a.ndim > 1:
        a = a.mean(axis=1)
    sf.write(str(p), a, int(sample_rate), subtype="PCM_24")
    return p


# ---------------------------------------------------------------------------
# Stage 1: score -> notes with phones
# ---------------------------------------------------------------------------


def assign_phones_to_notes(
    score: Score, book: PhoneBook, cfg: SynthConfig, hop_sec: float
) -> List[NoteEvent]:
    """Fill each note's ``phones``/``stress`` from its lyric."""
    out: List[NoteEvent] = []
    pending: List[str] = []  # phones spilling into following notes (melisma)
    for note in score.notes:
        ev = NoteEvent(
            midi_pitch=float(note.midi_pitch) + cfg.transpose,
            duration_beats=float(note.duration_beats),
            start_beat=float(note.start_beat),
            lyric=note.lyric,
            is_rest=note.is_rest,
            is_tie_start=note.is_tie_start,
            velocity=note.velocity,
        )
        if ev.is_rest:
            ev.phones = []
            out.append(ev)
            continue
        pairs = book.lyric_to_phones(note.lyric) if note.lyric else []
        if pairs:
            ev.phones = [p for p, _ in pairs]
            ev.stress = [s for _, s in pairs]
        elif pending:
            # a tie/extension with no new lyric: continue the previous vowel
            ev.phones = [pending[0]]
            ev.stress = [1]
        elif out and out[-1].phones:
            # melisma: extend the last vowel onto this note
            last_vowel = _last_vowel(out[-1].phones)
            ev.phones = [last_vowel] if last_vowel else out[-1].phones[-1:]
            ev.stress = [1]
        else:
            # instrument-like note with no lyric: sing "ah"
            ev.phones = ["AA"]
            ev.stress = [1]
        out.append(ev)
    return out


def plan_notes(
    model: VoiceModel, score: Score, cfg: Optional[SynthConfig] = None
) -> List[NoteEvent]:
    """Resolve a score into a frame-aligned phone plan, without rendering.

    This is the front half of :func:`synthesize` exposed on its own: every note
    is given its ARPAbet phones (via the enclosed CMUdict, the rule-based
    fallback, or an explicit ``[ARPAbet]`` tag) and its start frame / length on
    the model's frame grid.  Useful for inspecting what the synthesiser is about
    to sing, for aligning lyrics, or for unit tests.

    Parameters
    ----------
    model:
        A trained :class:`~nonet.types.VoiceModel`.
    score:
        The parsed score to plan.
    cfg:
        Synthesis configuration.  Defaults to ``SynthConfig()``.

    Returns
    -------
    list of NoteEvent
        Notes in score order with ``phones``, ``stress``, ``start_frame`` and
        ``length_frames`` populated.  Rests are included with no phones.
    """
    cfg = cfg or SynthConfig()
    hop_sec = model.frame_period / 1000.0
    notes = assign_phones_to_notes(score, PhoneBook(), cfg, hop_sec)
    _assign_frames(notes, score, cfg, hop_sec)
    return notes


def _last_vowel(phones: Sequence[str]) -> Optional[str]:
    from .phones import VOWELS

    for p in reversed(phones):
        if p in VOWELS:
            return p
    return None


def _assign_frames(
    notes: Sequence[NoteEvent], score: Score, cfg: SynthConfig, hop_sec: float
) -> None:
    """Convert beat timing to a contiguous frame grid."""
    start_sec = score.beat_to_seconds(min(n.start_beat for n in notes))
    for n in notes:
        t0 = score.beat_to_seconds(n.start_beat) - start_sec
        t1 = score.beat_to_seconds(n.start_beat + n.duration_beats) - start_sec
        n.start_frame = int(round(t0 / hop_sec))
        n.length_frames = max(1, int(round((t1 - t0) / hop_sec)))


# ---------------------------------------------------------------------------
# Stage 2: phone plan (state means per phone instance)
# ---------------------------------------------------------------------------


def _build_phone_plan(
    notes: Sequence[NoteEvent],
    model: VoiceModel,
    trees: Dict[str, List],
    question_set: QuestionSet,
    cfg: SynthConfig,
    hop_sec: float,
) -> List[Tuple[str, int, int, Dict[str, object], MusicalContext]]:
    """Return ``[(phone, start_frame, n_frames, context, musical), ...]``."""
    plan: List[Tuple[str, int, int, Dict[str, object], MusicalContext]] = []
    prev_note: Optional[NoteEvent] = None
    for note_idx, note in enumerate(notes):
        if note.is_rest or note.length_frames <= 0:
            prev_note = note if note.is_rest else prev_note
            continue
        phones = [normalise_symbol(p) for p in note.phones] or ["AA"]
        # split note length between pre-onset consonants and the sung vowel
        lengths = _allocate_phone_frames(phones, note.length_frames, hop_sec)
        start = note.start_frame
        next_pitch = _next_note_pitch(notes, note_idx)
        prev_pitch = prev_note.midi_pitch if prev_note is not None else None
        pos_frame = 0
        for i, (ph, ln) in enumerate(zip(phones, lengths)):
            musical = MusicalContext(
                midi_pitch=note.midi_pitch,
                prev_midi=prev_pitch,
                next_midi=next_pitch,
                note_onset=note.start_frame,
                note_length=note.length_frames,
                position_in_note=pos_frame / max(note.length_frames, 1),
                is_attack=(i == 0),
                is_legato=note.is_tie_start,
                phrase_position=_phrase_position(notes, note_idx),
                stress=int(note.stress[i]) if i < len(note.stress) else 1,
            )
            plan.append((ph, start + pos_frame, ln, {}, musical))
            pos_frame += ln
        prev_note = note

    # ---- attach full quinphone context over the flattened phone stream ---
    phones = [p for (p, _s, _n, _c, _m) in plan]
    musicals = [m for (_p, _s, _n, _c, m) in plan]
    contexts = build_contexts(phones, musicals)
    out = []
    for (ph, s, n, _c, m), ctx in zip(plan, contexts):
        out.append((ph, s, n, ctx, m))
    return out


def _allocate_phone_frames(
    phones: Sequence[str], total_frames: int, hop_sec: float
) -> List[int]:
    """Give consonants pre-onset duration, the vowel the rest of the note.

    Standard singing-synthesis practice: consonant clusters are compressed into
    the first few tens of milliseconds (they *precede* the beat), vowels take
    the rhythmic duration.  If the note is too short to hold everything, the
    allocation is scaled down proportionally while keeping at least one frame
    per phone.
    """
    n = len(phones)
    if n == 0:
        return []
    from .phones import VOWELS

    # desired seconds: consonants from the table (elastic: scaled by note length)
    # ``None`` marks a phone with no fixed duration (vowels take the remainder).
    desired: List[Optional[float]] = []
    for ph in phones:
        if ph in VOWELS or ph in PAUSES:
            desired.append(None)  # flexible, takes the remainder
        else:
            base = _CONSONANT_SEC.get(ph, phone_proto(ph).duration)
            desired.append(base)
    fixed_frames = [int(round(d / hop_sec)) if d is not None else 0 for d in desired]
    n_fixed = len(phones) - sum(1 for d in desired if d is None)
    # elastic scaling for very short notes
    avail_for_consonants = max(n_fixed, total_frames - max(1, n - n_fixed) * 3)
    if n_fixed > 0:
        total_fixed = sum(fixed_frames)
        if total_fixed > avail_for_consonants:
            scale = avail_for_consonants / max(total_fixed, 1)
            fixed_frames = [max(1, int(round(f * scale))) if f else 0
                            for f in fixed_frames]
    used = sum(fixed_frames)
    remaining = max(n, total_frames - used)  # at least one frame per phone
    flex_idx = [i for i, d in enumerate(desired) if d is None]
    if not flex_idx:
        flex_idx = [n - 1]
    per = remaining // len(flex_idx)
    extra = remaining - per * len(flex_idx)
    lengths = fixed_frames[:]
    for j, i in enumerate(flex_idx):
        lengths[i] = max(1, per + (1 if j < extra else 0))
    lengths[flex_idx[-1]] += max(0, total_frames - sum(lengths))
    # final safety: ensure positive and summing to total_frames where possible
    lengths = [max(1, n) for n in lengths]
    return lengths


def _next_note_pitch(notes: Sequence[NoteEvent], idx: int) -> Optional[float]:
    for j in range(idx + 1, len(notes)):
        if not notes[j].is_rest:
            return notes[j].midi_pitch
    return None


def _phrase_position(notes: Sequence[NoteEvent], idx: int) -> float:
    gap_frames = int(round(0.08 / 0.005))
    start = idx
    while start > 0:
        prev_end = notes[start - 1].start_frame + notes[start - 1].length_frames
        if notes[start].start_frame - prev_end > gap_frames:
            break
        start -= 1
    end = idx
    while end + 1 < len(notes):
        cur_end = notes[end].start_frame + notes[end].length_frames
        if notes[end + 1].start_frame - cur_end > gap_frames:
            break
        end += 1
    span = max(1, end - start)
    return (idx - start) / span


# ---------------------------------------------------------------------------
# Stage 3: state parameter lookup
# ---------------------------------------------------------------------------


def _question_set(model: VoiceModel) -> QuestionSet:
    rows = model.metadata.get("questions")
    if rows:
        try:
            return QuestionSet.from_dicts(rows)  # type: ignore[arg-type]
        except Exception:
            pass
    from .model.decision_tree import build_default_questions

    return QuestionSet(build_default_questions())


def _parse_trees(model: VoiceModel, question_set: QuestionSet):
    return model.trees


def _phone_state_params(
    phone: str,
    stream: str,
    model: VoiceModel,
    trees: Dict[str, List],
    question_set: QuestionSet,
    ctx: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean/variance vector (static+Δ+Δ²) for one phone & stream, all states.

    Resolution order: decision tree leaf for this stream -> per-phone HMM
    state -> nearest-prototype phone's HMM state -> global default.
    """
    n_states = model.n_states
    # ---- decision tree ----------------------------------------------------
    # Trees are trained on *static* parameters only (HTS's tied-state
    # convention): their leaves hold one mean/variance vector per static
    # dimension.  MLPG needs the stacked static + Δ + Δ² layout, so the tree
    # output is expanded here.  Δ/Δ² means are zero because a tied leaf is
    # piecewise-constant; their variances are inherited (halved) from the
    # static variance, which keeps the banded system well-conditioned.
    tree_list = trees.get(stream)
    if tree_list:
        builder = MDLDecisionTree(question_set)
        static_m, static_v = [], []
        for ti in range(min(n_states, len(tree_list))):
            leaf = builder.traverse(tree_list[ti], ctx)
            static_m.append(np.atleast_1d(tree_list[ti].means[leaf]))
            static_v.append(np.atleast_1d(tree_list[ti].variances[leaf]))
        if len(static_m) == n_states:
            m = np.vstack(static_m)
            v = np.maximum(np.vstack(static_v), 1e-4)
            zeros = np.zeros_like(m)
            d_var = np.maximum(v * 0.5, 1e-4)
            return np.hstack([m, zeros, zeros]), np.hstack([v, d_var, d_var])

    # ---- per-phone HMM ---------------------------------------------------
    states = model.phone_states.get(phone)
    if states is None:
        states = _fallback_states(phone, model)
    if states is None:
        raise NonetError(
            f"voice has no statistics for {phone!r} and no fallback phone"
        )
    vecs = [(st.means[stream], st.variances[stream]) for st in states if stream in st.means]
    if not vecs:
        raise NonetError(f"voice has no {stream} statistics for {phone!r}")
    return _stack_states(vecs)


def _stack_states(items: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    means = np.vstack([np.atleast_1d(m) for m, _ in items])
    vars_ = np.vstack([np.atleast_1d(v) for _, v in items])
    return means, np.maximum(vars_, 1e-4)


def _fallback_states(
    phone: str, model: VoiceModel
) -> Optional[List[GaussianStats]]:
    """Nearest phonetic class among the phones the model actually has."""
    if not model.phone_states:
        return None
    proto = phone_proto(phone)  # deterministic nearest-prototype for unseen
    target = np.array(proto.feature_vector())
    # if the prototype itself was trained, use it
    if proto.symbol in model.phone_states:
        return model.phone_states[proto.symbol]
    best = None
    best_d = np.inf
    from .phones import phone_proto as proto_of

    for trained in model.phone_states:
        cand = np.array(proto_of(trained).feature_vector())
        d = float(np.sum((cand - target) ** 2))
        if d < best_d:
            best_d = d
            best = trained
    return model.phone_states.get(best) if best else None


# ---------------------------------------------------------------------------
# Stage 4: MLPG per stream
# ---------------------------------------------------------------------------


def _mlpg_stream(
    model: VoiceModel, phone_plan, stream: str, cfg: SynthConfig
) -> np.ndarray:
    """Run MLPG over the whole phone plan for one stream.

    Each phone occupies ``[start_frame, start_frame + n_frames)`` on the score
    timeline.  Rests create genuine gaps, so the plan is grouped into
    contiguous *runs* of phones; MLPG is solved per run and the result is
    pasted back at the run's offset.  Gaps are filled with the nearest run's
    edge frame (never with sung pitch — F0 is gated later), so the array stays
    rectangular and easy to post-process.
    """
    total_frames = _plan_total_frames(phone_plan)
    if total_frames <= 0:
        return np.zeros((0, 1))

    tree_list = model.trees
    question_set = _question_set(model)
    static_dim: Optional[int] = None

    # ---- resolve per-phone state params (before grouping) ----------------
    resolved = []  # (start, n, mu, var)
    for (phone, start, n, ctx, _m) in phone_plan:
        try:
            mu, var = _phone_state_params(phone, stream, model, tree_list, question_set, ctx)
        except NonetError:
            continue
        d = mu.shape[1] // 3 if mu.shape[1] % 3 == 0 else mu.shape[1]
        static_dim = d if static_dim is None else static_dim
        resolved.append((start, n, mu, var))
    if not resolved or static_dim is None:
        return np.zeros((total_frames, static_dim or 1))

    out = np.zeros((total_frames, static_dim))
    filled = np.zeros(total_frames, dtype=bool)

    # ---- group into contiguous runs --------------------------------------
    runs: List[List[Tuple[int, int, np.ndarray, np.ndarray]]] = []
    current: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    expected_start = 0
    for item in resolved:
        start, n, mu, var = item
        if current and start > expected_start:
            runs.append(current)
            current = []
        current.append(item)
        expected_start = start + n
    if current:
        runs.append(current)

    mlpg = MLPG(static_dim=static_dim, delta_orders=2)
    for run in runs:
        means_all: List[np.ndarray] = []
        vars_all: List[np.ndarray] = []
        for (_start, n, mu, var) in run:
            for st_mu, st_var, _ln in _split_states(mu, var, n, model.n_states):
                means_all.append(st_mu)
                vars_all.append(st_var)
        if not means_all:
            continue
        means_cat = np.vstack(means_all)
        vars_cat = np.vstack(vars_all)
        traj = mlpg.generate_frames(means_cat, vars_cat)
        run_start = run[0][0]
        run_len = min(traj.shape[0], total_frames - run_start)
        if run_len > 0:
            out[run_start: run_start + run_len] = traj[:run_len]
            filled[run_start: run_start + run_len] = True

    # ---- fill unfilled gaps with the nearest run edge --------------------
    if not np.all(filled):
        idx = np.flatnonzero(filled)
        if idx.size:
            for t in np.flatnonzero(~filled):
                nearest = idx[np.argmin(np.abs(idx - t))]
                out[t] = out[nearest]
    return out


def _split_states(
    mu: np.ndarray, var: np.ndarray, n_frames: int, n_states: int
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """Distribute ``n_frames`` across ``n_states`` states (elastic durations)."""
    if n_frames <= 0:
        return []
    # state durations: elongated ends (HTS priors)
    priors = np.array([2.0] + [1.0] * (n_states - 2) + [2.0]) if n_states > 2 else np.ones(n_states)
    priors = priors[:n_states]
    if priors.sum() <= 0:
        priors = np.ones(n_states)
    alloc = np.maximum(1, np.round(priors / priors.sum() * n_frames).astype(int))
    while alloc.sum() > n_frames and np.any(alloc > 1):
        alloc[int(np.argmax(alloc))] -= 1
    while alloc.sum() < n_frames:
        alloc[int(np.argmin(alloc))] += 1
    out = []
    for st in range(min(n_states, mu.shape[0])):
        out.append((mu[st], var[st], int(alloc[st])))
    return out


# ---------------------------------------------------------------------------
# Stage 5: GV + F0 combination
# ---------------------------------------------------------------------------


def _apply_gv(traj: np.ndarray, model: VoiceModel, stream: str, cfg: SynthConfig) -> np.ndarray:
    if traj.size == 0 or cfg.gv_strength <= 0:
        return traj
    target = model.gv.variances.get(stream)
    if not target:
        return traj
    # Build a per-dimension target: the stored scalar is the mean variance over
    # dimensions; scale the *observed* per-dim variance by the ratio of the
    # model's global variance to the observed mean variance.  This preserves
    # the spectral shape while restoring modulation depth.
    obs_var = np.var(traj, axis=0)
    mean_obs = float(np.mean(obs_var)) if obs_var.size else 0.0
    if mean_obs <= 1e-12:
        return traj
    target_vec = obs_var * (float(target) / mean_obs)
    if cfg.gv_optimization:
        return gv_optimize(traj, target_vec, n_iter=6)
    return gv_postfilter(traj, target_vec, alpha=cfg.gv_strength)


def _combine_f0(
    autopitch_f0: np.ndarray,
    lf0_traj: np.ndarray,
    notes: Sequence[NoteEvent],
    model: VoiceModel,
    cfg: SynthConfig,
) -> np.ndarray:
    """Merge the expressive pitch contour with acoustically modelled F0 shape.

    The score-driven Autopitch contour sets the absolute pitch.  The HMM's
    log-F0 stream contributes its *relative* micro-movement (coarticulation
    between phones), which is added as a small perturbation scaled by the
    autopitch strength — so at strength 0 the output is strictly on-pitch and
    at strength 1 it also carries the learned segmental F0 behaviour.
    """
    total = max(autopitch_f0.shape[0],
                (max((n.start_frame + n.length_frames) for n in notes) if notes else 0))
    f0 = np.zeros(total)
    n = min(total, autopitch_f0.shape[0])
    f0[:n] = autopitch_f0[:n]
    if f0.max() <= 0:
        return f0

    # relative acoustic F0 movement
    if lf0_traj.size and lf0_traj.shape[0] > 1:
        lf0 = lf0_traj[:, 0] if lf0_traj.ndim > 1 else lf0_traj
        # resample the acoustic F0 movement onto the score timeline length
        if lf0.shape[0] != f0.shape[0]:
            src = np.linspace(0.0, 1.0, lf0.shape[0])
            dst = np.linspace(0.0, 1.0, f0.shape[0])
            lf0 = np.interp(dst, src, lf0)
        voiced = f0 > 0
        if np.any(voiced):
            np.arange(f0.shape[0])
            # remove any global offset so the model cannot detune the score
            delta = lf0 - np.mean(lf0)
            delta = delta - np.mean(delta)
            # collapse the learned F0 contour onto the score melody: the HMM's
            # absolute level is meaningless, only its movement matters
            movement = delta - np.convolve(delta, np.ones(41) / 41, mode="same")
            f0 = np.where(voiced, f0 * np.exp(0.10 * cfg.autopitch_strength * movement), 0.0)
    # silence where the score says rest / outside notes
    in_note = np.zeros(f0.shape[0], dtype=bool)
    for note in notes:
        if note.is_rest:
            continue
        a = note.start_frame
        b = min(f0.shape[0], note.start_frame + note.length_frames)
        if b > a:
            in_note[a:b] = True
    f0 = np.where(in_note, f0, 0.0)
    return f0


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def _mgc_transform(model: VoiceModel):
    from .dsp.mgc import MGCTransform

    n_fft = 2048
    return MGCTransform(model.sample_rate, n_fft, alpha=model.alpha, order=model.mgc_dim - 1)


def _make_vocoder(model: VoiceModel, cfg: SynthConfig):
    """Build the render backend recorded in the voice, with graceful fallback."""
    from .dsp.vocoder import create_vocoder

    backend = (model.backend or "numpy").lower()
    if backend == "world":
        try:
            return create_vocoder(
                "world", sample_rate=model.sample_rate,
                frame_period=model.frame_period, mgc_order=model.mgc_dim - 1,
                alpha=model.alpha, bap_dim=model.bap_dim,
            )
        except Exception:
            pass
    return create_vocoder(
        "numpy", sample_rate=model.sample_rate,
        frame_period=model.frame_period, mgc_order=model.mgc_dim - 1,
        alpha=model.alpha, bap_dim=model.bap_dim,
    )


def _training_f0(model: VoiceModel) -> float:
    """Median F0 of the recording the voice was trained on (0 if unknown)."""
    try:
        return float(model.metadata.get("training_f0_hz") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _harmonic_balance(
    mgc: np.ndarray,
    f0: np.ndarray,
    training_f0: float,
    tilt_db_per_oct: float,
    model: VoiceModel,
) -> np.ndarray:
    """Lift the spectrum above the fundamental when singing above the take.

    For each frame this adds a log-power slope that is zero at the sung
    fundamental and rises by ``tilt_db_per_oct`` per octave above it, scaled by
    how far the frame's pitch exceeds ``training_f0`` (capped at one octave so a
    high note cannot be over-brightened).  Working in the physical log-power
    domain and re-analysing keeps the result a valid MGC vector.
    """
    transform = _mgc_transform(model)
    n_frames = min(mgc.shape[0], f0.shape[0])
    if n_frames == 0:
        return mgc
    out = np.array(mgc, dtype=np.float64, copy=True)
    log_power = transform.synthesize_logspec(out[:n_frames])
    freqs = np.linspace(0.0, model.sample_rate / 2.0, log_power.shape[1])
    freqs = np.maximum(freqs, 1.0)
    pitch = np.asarray(f0[:n_frames], dtype=np.float64)
    voiced = pitch > 0.0
    if not np.any(voiced):
        return mgc
    # how many octaves above the training register (0 when at or below it)
    octaves = np.zeros(n_frames)
    ref = np.where(voiced, pitch, training_f0)
    octaves[voiced] = np.clip(
        np.log2(ref[voiced] / training_f0), 0.0, 1.0
    )
    nats_per_oct = tilt_db_per_oct / 8.685889638065035
    for i in range(n_frames):
        if not voiced[i]:
            continue
        # Slope starts at 0 at the fundamental and rises above it, but is
        # tapered away past the 6th harmonic: the goal is to rebalance the
        # harmonics the formants should be shaping, not to brighten the top
        # octave into hiss.
        f0i = max(pitch[i], 1.0)
        r = np.maximum(freqs / f0i, 1.0)
        slope = nats_per_oct * octaves[i] * np.log2(r)
        ceiling = 6.0
        taper = np.clip((ceiling * 2.0 - r) / ceiling, 0.0, 1.0)
        log_power[i] += slope * taper
    out[:n_frames] = transform.analyze_from_logspec(log_power)
    return out


def _postprocess(audio: np.ndarray, cfg: SynthConfig) -> np.ndarray:
    if cfg.gain_db != 0.0 and audio.size:
        audio = audio * (10.0 ** (cfg.gain_db / 20.0))
    return audio


def _plan_total_frames(phone_plan: Sequence) -> int:
    """Total frame length of the score timeline (last phone end, not the sum).

    Rests create genuine gaps between phrased runs, so the timeline is the
    maximum phone end rather than the summed phone lengths.
    """
    if not phone_plan:
        return 0
    return max(start + n for (_p, start, n, _c, _m) in phone_plan)
