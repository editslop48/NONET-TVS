"""End-to-end training pipeline: one raw singing file -> one ``.nonet``.

Stages (each is independently callable from the API for experimentation):

1. **Analysis**  — vocoder extracts F0/V-UV/MGC/BAP at 5 ms.
2. **Discovery** — segmenter proposes phones; acoustic clustering groups them;
   the ARPAbet anchorer names the clusters; Baum-Welch refines boundaries.
3. **Labelling** — every discovered phone gets a quinphone + musical context.
4. **Acoustic model** — per-phone 5-state HMMs (MGC/log-F0/BAP + durations).
5. **Tying**     — MDL decision trees cluster state distributions over context.
6. **Autopitch** — singer vibrato/scoop/release profile.
7. **GV**        — global-variance targets per stream from the training data.
8. **Serialize** — everything into a ``.nonet``.

The pipeline is deliberately tolerant: a 30-second take with only 15 distinct
phones still produces a usable voice, because (a) unseen phones are resolved by
the nearest-prototype fallback at synthesis time and (b) the decision trees
share statistics across contexts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .alignment.acoustic_map import AcousticClusterer
from .alignment.baum_welch import refine_alignment
from .alignment.segmenter import SegmentationConfig, Segmenter, SubSegment
from .autopitch.analyzer import analyze_singer
from .model.context import build_contexts
from .model.decision_tree import MDLDecisionTree, QuestionSet, build_default_questions
from .model.hmm_trainer import HMMSegment, MonophoneHMMTrainer, compute_deltas
from .model.serializer import save_nonet
from .phones import PHONE_SET
from .types import (
    STREAM_BAP,
    STREAM_LF0,
    STREAM_MGC,
    DecisionTree,
    GVStats,
    NonetError,
    VoiceModel,
)

__all__ = ["TrainConfig", "TrainingReport", "train_voice", "load_audio", "preprocess_audio"]


@dataclass
class TrainConfig:
    """All knobs for training, with sane musical defaults."""

    sample_rate: int = 44100
    frame_period: float = 5.0
    mgc_order: int = 60
    bap_dim: int = 5
    alpha: float = 0.42
    gamma: float = 0.0
    n_states: int = 5
    #: EM iterations for the per-phone HMMs
    em_iterations: int = 6
    #: Baum-Welch boundary-refinement iterations
    alignment_iterations: int = 5
    #: Acoustic clustering range (40-45 distinct units as specified)
    k_min: int = 40
    k_max: int = 45
    #: MDL scale; higher = smaller trees (more tying)
    mdl_scale: float = 1.0
    #: Maximum context-tree depth
    max_tree_depth: int = 10
    #: Minimum frames per tree leaf
    min_leaf_frames: int = 15
    #: Segmenter tuning
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    #: If True, run MDL context tying (slower, smaller, generalises better)
    context_trees: bool = True
    #: Random seed (determinism guarantee)
    seed: int = 0
    backend: str = "auto"
    verbose: bool = True
    #: Optional progress callback: (stage_name, fraction 0..1)
    progress: Optional[Callable[[str, float], None]] = None


@dataclass
class TrainingReport:
    """Summary of a training run (also stored in the model metadata)."""

    n_frames: int = 0
    duration_sec: float = 0.0
    n_phrases: int = 0
    n_segments: int = 0
    n_clusters: int = 0
    phones_found: List[str] = field(default_factory=list)
    phones_missing: List[str] = field(default_factory=list)
    n_tree_leaves: Dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    autopitch_confidence: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "duration_sec": round(self.duration_sec, 3),
            "n_phrases": self.n_phrases,
            "n_segments": self.n_segments,
            "n_clusters": self.n_clusters,
            "phones_found": list(self.phones_found),
            "phones_missing": list(self.phones_missing),
            "n_tree_leaves": dict(self.n_tree_leaves),
            "elapsed_sec": round(self.elapsed_sec, 2),
            "autopitch_confidence": round(self.autopitch_confidence, 3),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Audio IO
# ---------------------------------------------------------------------------


def load_audio(path: str | Path, target_sr: int = 44100) -> Tuple[np.ndarray, int]:
    """Load a mono float64 waveform, resampling/channel-mixing as needed."""
    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover
        raise NonetError("soundfile is required to read audio") from exc
    p = Path(path)
    if not p.exists():
        raise NonetError(f"audio file not found: {p}")
    data, sr = sf.read(str(p), always_2d=False, dtype="float64")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        data = resample_audio(data, sr, target_sr)
        sr = target_sr
    return np.ascontiguousarray(data, dtype=np.float64), int(sr)


def resample_audio(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High-quality polyphase resampling (scipy)."""
    if src_sr == dst_sr:
        return x
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(src_sr), int(dst_sr))
    return resample_poly(x, dst_sr // g, src_sr // g)


def preprocess_audio(
    x: np.ndarray, sample_rate: int, *, dc_block: bool = True, normalize: bool = True
) -> np.ndarray:
    """Remove DC/rumble, trim silence at the edges and normalise level."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if dc_block:
        from scipy.signal import butter, sosfilt

        sos = butter(2, 40.0 / (sample_rate / 2.0), btype="highpass", output="sos")
        x = sosfilt(sos, x)
    # trim leading/trailing near-silence (10 ms frames, -50 dBFS)
    hop = max(1, sample_rate // 100)
    n = x.shape[0] // hop
    if n > 4:
        frames = x[: n * hop].reshape(n, hop)
        db = 20.0 * np.log10(np.maximum(
            np.sqrt(np.mean(frames * frames, axis=1)), 1e-9))
        active = np.flatnonzero(db > db.max() - 50.0)
        if active.size:
            a = max(0, active[0] * hop - hop)
            b = min(x.shape[0], (active[-1] + 2) * hop)
            x = x[a:b]
    if normalize:
        peak = float(np.max(np.abs(x)))
        if peak > 1e-9:
            x = x * (0.9 / peak)
    return x


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def train_voice(
    audio: np.ndarray | str | Path,
    out_path: str | Path,
    config: Optional[TrainConfig] = None,
) -> Tuple[VoiceModel, TrainingReport]:
    """Train a voice model from a single singing recording.

    Parameters
    ----------
    audio:
        A waveform (mono float) or a path to ``.wav``/``.flac`` audio.
    out_path:
        Where to write the ``.nonet`` file.
    config:
        Training configuration.

    Returns
    -------
    model, report:
        The trained :class:`VoiceModel` and a :class:`TrainingReport`.
    """
    cfg = config or TrainConfig()
    t0 = time.time()
    report = TrainingReport()

    def progress(stage: str, frac: float) -> None:
        if cfg.progress:
            cfg.progress(stage, frac)
        if cfg.verbose:
            print(f"  [{frac * 100:5.1f}%] {stage}")

    rng_seed = int(cfg.seed)
    np.random.seed(rng_seed)

    # ---------------- 1. load & preprocess --------------------------------
    progress("loading audio", 0.02)
    if isinstance(audio, (str, Path)):
        x, sr = load_audio(audio, cfg.sample_rate)
    else:
        x = np.asarray(audio, dtype=np.float64).ravel()
        sr = cfg.sample_rate
    x = preprocess_audio(x, sr)
    if x.shape[0] < sr // 4:
        raise NonetError(
            f"audio is only {x.shape[0] / sr:.2f}s; need at least 0.25s"
        )
    report.duration_sec = x.shape[0] / sr

    # ---------------- 2. vocoder analysis ---------------------------------
    progress("vocoder analysis (F0/MGC/BAP)", 0.10)
    vocoder, backend_name = _make_vocoder(cfg, sr)
    f0, vuv, mgc, bap = vocoder.analyze(x)
    n_frames = f0.shape[0]
    report.n_frames = n_frames

    # ---------------- 3. segmentation & discovery -------------------------
    progress("unsupervised segmentation", 0.25)
    seg_cfg = cfg.segmentation
    seg_cfg.frame_period = cfg.frame_period
    seg_cfg.n_fft = getattr(vocoder, "n_fft", 2048)
    segmenter = Segmenter(seg_cfg)
    phrases, feats, seg_f0 = segmenter.segment(x, sr)

    if not phrases:
        raise NonetError(
            "no singable phrases detected — is the recording silent or very quiet?"
        )

    all_subs: List[SubSegment] = [s for (_a, _b, subs) in phrases for s in subs]
    report.n_phrases = len(phrases)
    report.n_segments = len(all_subs)
    progress(f"found {report.n_phrases} phrases, {len(all_subs)} phone candidates", 0.32)

    # ---------------- 4. acoustic clustering & anchoring ------------------
    progress("acoustic clustering (GMM/k-means)", 0.38)
    clusterer = AcousticClusterer(
        k_min=min(cfg.k_min, max(2, len(all_subs) // 2)),
        k_max=min(cfg.k_max, max(3, len(all_subs) // 2)),
        seed=cfg.seed,
    )
    labels, anchor, k_used = clusterer.fit_predict(all_subs)
    report.n_clusters = k_used
    progress(f"{k_used} acoustic clusters -> ARPAbet anchoring", 0.46)

    # ---------------- 5. build the phone sequence -------------------------
    subs_with_labels: List[Tuple[SubSegment, str]] = []
    for sub, cid in zip(all_subs, labels):
        phone = anchor.mapping.get(int(cid), "AH")
        subs_with_labels.append((sub, phone))

    # ---------------- 6. Baum-Welch boundary refinement -------------------
    progress("Baum-Welch alignment refinement", 0.52)
    # Build a compact feature stream for alignment: MFCC + log-F0
    logf0 = np.log(np.maximum(seg_f0, 1e-6))
    logf0[seg_f0 <= 0] = np.nan
    voiced_med = np.nanmedian(logf0) if np.any(np.isfinite(logf0)) else np.log(200.0)
    logf0 = np.where(np.isfinite(logf0), logf0, voiced_med)
    align_feats = np.hstack([
        feats.mfcc[: n_frames] if feats.mfcc.shape[0] >= n_frames else _pad_rows(feats.mfcc, n_frames),
        logf0[:n_frames, None],
    ])
    # z-score per dimension
    mu = align_feats.mean(axis=0)
    sd = np.where(align_feats.std(axis=0) > 1e-6, align_feats.std(axis=0), 1.0)
    align_feats = (align_feats - mu) / sd

    # Walk phrases in order, mapping each subsegment to its phone.  The
    # phrase segmentation and the label list are produced in the same order,
    # so a single index walk keeps them aligned.
    idx = 0
    labels_stream: List[str] = []
    for (_pa, _pb, phrase_subs) in phrases:
        for _ in phrase_subs:
            labels_stream.append(subs_with_labels[idx][1])
            idx += 1

    refined, align_model = refine_alignment(
        align_feats, labels_stream,
        n_states=cfg.n_states,
        n_iter=cfg.alignment_iterations,
    )
    progress("refined boundaries with embedded HMM", 0.60)

    # ---------------- 7. per-phone HMM training ---------------------------
    progress("training context-dependent HMMs", 0.66)
    hmm_segments = _build_hmm_segments(refined, mgc, f0, vuv, bap, cfg)
    trainer = MonophoneHMMTrainer(
        n_states=cfg.n_states, n_iter=cfg.em_iterations, seed=cfg.seed
    )
    global_stats = _global_stream_stats(hmm_segments)
    trained = trainer.train(hmm_segments, global_stats=global_stats)

    model = VoiceModel(
        sample_rate=sr,
        frame_period=cfg.frame_period,
        ff_order=getattr(vocoder, "order", cfg.mgc_order),
        alpha=cfg.alpha,
        gamma=cfg.gamma,
        mgc_dim=mgc.shape[1],
        bap_dim=bap.shape[1],
        n_states=cfg.n_states,
        backend=backend_name,
    )
    for phone, stats in trained.items():
        model.phone_states[phone] = stats.states
        model.phone_durations[phone] = stats.durations

    # ---------------- 8. MDL context tying --------------------------------
    n_tree_leaves: Dict[str, int] = {}
    question_set = QuestionSet(build_default_questions())
    model.metadata["questions"] = question_set.to_dicts()
    if cfg.context_trees:
        progress("MDL decision-tree clustering", 0.74)
        trees, leaves = _build_context_trees(
            refined, mgc, f0, vuv, bap, cfg, question_set
        )
        model.trees = trees
        n_tree_leaves = leaves
    report.n_tree_leaves = n_tree_leaves

    # ---------------- 9. autopitch profile -------------------------------
    progress("autopitch singer profile", 0.82)
    profile = analyze_singer(f0, cfg.frame_period)
    model.autopitch = profile.to_dict()
    report.autopitch_confidence = profile.confidence

    # ---------------- 10. global variance targets ------------------------
    progress("global-variance statistics", 0.88)
    model.gv = _global_variance(mgc, f0, bap, vuv)

    # ---------------- 11. bookkeeping & save -----------------------------
    found = sorted(model.phone_states.keys())
    missing = sorted(p for p in PHONE_SET if p not in found)
    report.phones_found = found
    report.phones_missing = missing
    if missing:
        report.warnings.append(
            f"{len(missing)} phones not heard in training; they will be "
            "resolved by nearest-class fallback at synthesis time"
        )
    if report.duration_sec < 10.0:
        report.warnings.append(
            "training audio is shorter than 10 s; model quality will be limited"
        )

    report.elapsed_sec = time.time() - t0
    # The pitch register the formants were learned at.  Synthesis uses it to
    # compensate the harmonic balance when a melody is sung above it: at a
    # higher F0 the harmonics are sparser than the formants, so without this
    # the fundamental swallows the spectrum and the voice sounds reedy.
    _voiced = f0[(vuv > 0.5) & (f0 > 50.0)]
    training_f0 = float(np.median(_voiced)) if _voiced.size else 0.0
    model.metadata.update({
        "trained_at": model.metadata.get("trained_at"),
        "training": report.to_dict(),
        "n_frames": n_frames,
        "backend": backend_name,
        "training_f0_hz": round(training_f0, 2),
    })
    progress("serializing .nonet", 0.94)
    out = save_nonet(out_path, model)
    model.metadata["saved_to"] = str(out)
    progress(f"done -> {out}", 1.0)
    return model, report


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------


def _make_vocoder(cfg: TrainConfig, sr: int) -> Tuple[Any, str]:
    """Instantiate the requested backend, falling back to NumPy gracefully.

    Delegates to :func:`nonet.dsp.vocoder.create_vocoder`, the single place that
    knows about backend names, so the trainer and the synthesiser can never
    disagree about which implementation they are using.
    """
    from .dsp.vocoder import available_backends, create_vocoder

    want = (cfg.backend or "auto").lower()
    if want == "auto":
        want = "world" if "world" in available_backends() else "numpy"
    if want == "world" and "world" in available_backends():
        try:
            vocoder = create_vocoder(
                "world", sample_rate=sr, frame_period=cfg.frame_period,
                mgc_order=cfg.mgc_order, alpha=cfg.alpha, bap_dim=cfg.bap_dim,
            )
            if getattr(vocoder, "available", True):
                return vocoder, "world"
        except Exception:
            pass
        print("  (WORLD backend unavailable; using built-in numpy vocoder)")
    vocoder = create_vocoder(
        "numpy", sample_rate=sr, frame_period=cfg.frame_period,
        mgc_order=cfg.mgc_order, alpha=cfg.alpha, bap_dim=cfg.bap_dim,
    )
    return vocoder, "numpy"


def _pad_rows(a: np.ndarray, n: int) -> np.ndarray:
    if a.shape[0] >= n:
        return a[:n]
    pad = np.repeat(a[-1:], n - a.shape[0], axis=0)
    return np.vstack([a, pad])


def _build_hmm_segments(
    refined: Sequence,
    mgc: np.ndarray,
    f0: np.ndarray,
    vuv: np.ndarray,
    bap: np.ndarray,
    cfg: TrainConfig,
) -> List[HMMSegment]:
    """Attach dynamic features & V/UV to every refined segment."""
    lf0 = np.log(np.maximum(f0, 1e-6))
    voiced = f0 > 0
    lf0_interp = np.where(voiced, lf0, np.nan)
    # interpolate unvoiced spans for a continuous F0 contour
    idx = np.arange(lf0.shape[0])
    if np.any(voiced):
        lf0_interp = np.interp(idx, idx[voiced], lf0[voiced])
    else:
        lf0_interp = np.full_like(lf0, np.log(200.0))

    # Activity gate (see _build_context_trees): never let silence into the HMM.
    c0 = mgc[:, 0]
    med_c0 = float(np.median(c0))
    active = c0 > (med_c0 - 2.302585)
    out: List[HMMSegment] = []
    for seg in refined:
        a, b = int(seg.start_frame), int(seg.end_frame)
        a = max(0, min(a, mgc.shape[0] - 1))
        b = max(a + 1, min(b, mgc.shape[0]))
        if not np.any(active[a:b]):
            continue
        n = b - a
        frames = {
            STREAM_MGC: compute_deltas(mgc[a:b]),
            STREAM_LF0: compute_deltas(lf0_interp[a:b, None]),
            STREAM_BAP: compute_deltas(bap[a:b]),
            "vuv": (vuv[a:b] > 0.5).astype(np.float64).reshape(-1, 1),
        }
        out.append(HMMSegment(label=seg.label, frames=frames, n_frames=n))
    return out


def _global_stream_stats(
    segments: Sequence[HMMSegment],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Global (all-phone) mean/var per stream for rare-phone smoothing."""
    acc: Dict[str, List[np.ndarray]] = {}
    for seg in segments:
        for stream, arr in seg.frames.items():
            if stream == "vuv":
                continue
            if arr.size:
                acc.setdefault(stream, []).append(arr)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for stream, blocks in acc.items():
        cat = np.vstack(blocks)
        out[stream] = (cat.mean(axis=0), np.maximum(cat.var(axis=0), 1e-3))
    return out


def _build_context_trees(
    refined: Sequence,
    mgc: np.ndarray,
    f0: np.ndarray,
    vuv: np.ndarray,
    bap: np.ndarray,
    cfg: TrainConfig,
    question_set: QuestionSet,
) -> Tuple[Dict[str, List[Any]], Dict[str, int]]:
    """Build per-state MDL trees for MGC/log-F0/BAP and durations."""
    lf0 = np.log(np.maximum(f0, 1e-6))
    voiced = f0 > 0
    if np.any(voiced):
        idx = np.arange(lf0.shape[0])
        lf0 = np.interp(idx, idx[voiced], lf0[voiced])
    else:
        lf0 = np.full_like(lf0, np.log(200.0))

    # contexts: same phone sequence, default musical context (no score yet)
    phones = [s.label for s in refined]
    from .types import MusicalContext

    musical = [MusicalContext() for _ in phones]
    contexts = build_contexts(phones, musical)
    answers = np.array([question_set.answers(ctx) for ctx in contexts])

    # Per-state frame pools: assign frames to states uniformly within a phone.
    n_states = cfg.n_states
    builders = {
        "mgc": (mgc, np.zeros(len(refined), dtype=int)),
        "lf0": (lf0[:, None], np.zeros(len(refined), dtype=int)),
        "bap": (bap, np.zeros(len(refined), dtype=int)),
    }
    trees: Dict[str, List[Any]] = {}
    leaves_report: Dict[str, int] = {}
    mdl = MDLDecisionTree(
        question_set,
        max_depth=cfg.max_tree_depth,
        min_leaf_count=cfg.min_leaf_frames,
        mdl_scale=cfg.mdl_scale,
    )
    # Energy gate: silence frames (very low c0) teach the trees a spurious
    # "silence leaf" that later swallows whole sustained vowels.  Compute a
    # per-frame activity mask from the MGC c0 (log-energy) and drop frames
    # more than 20 dB below the utterance median.
    c0 = mgc[:, 0] if mgc.ndim > 1 else mgc
    med_c0 = float(np.median(c0))
    # c0 is natural-log amplitude: a 20 dB drop is a factor of 10 in amplitude,
    # i.e. ln(10) ~= 2.303 nats.  Frames below that are silence.
    active = c0 > (med_c0 - 2.302585)
    total_leaves = 0
    for stream, (data, _) in builders.items():
        stream_trees: List[Optional[DecisionTree]] = []
        for state in range(n_states):
            frames_list = []
            ctx_list = []
            for si, seg in enumerate(refined):
                a, b = seg.start_frame, seg.end_frame
                m = max(0, b - a)
                if m < n_states:
                    continue
                edges = np.linspace(0, m, n_states + 1).astype(int)
                fs, fe = a + edges[state], a + edges[state + 1]
                if fe <= fs:
                    continue
                # Keep only active (non-silent) frames so statistical averaging
                # never learns silence as a phone state.
                rows = data[fs:fe]
                mask = active[fs:fe]
                if rows.ndim == 1:
                    rows = rows[:, None]
                rows = rows[mask]
                if rows.shape[0] == 0:
                    continue
                if rows.shape[0] > 40:
                    sel = np.linspace(0, rows.shape[0] - 1, 40).astype(int)
                    rows = rows[sel]
                frames_list.append(rows)
                ctx_list.extend([answers[si]] * rows.shape[0])
            if not frames_list:
                stream_trees.append(None)
                continue
            frames = np.vstack(frames_list)
            ans = np.array(ctx_list, dtype=bool)
            tree = mdl.build(frames, ans)
            stream_trees.append(tree)
            total_leaves += tree.n_leaves
        trees[stream] = [t for t in stream_trees if t is not None]
        leaves_report[stream] = int(sum(t.n_leaves for t in stream_trees if t is not None))
    return trees, leaves_report


def _global_variance(
    mgc: np.ndarray, f0: np.ndarray, bap: np.ndarray, vuv: np.ndarray
) -> GVStats:
    """Estimate GV mean/var per stream from the (single, long) training take."""
    voiced = f0 > 0
    lf0 = np.log(np.maximum(f0, 1e-6))
    if np.any(voiced):
        idx = np.arange(lf0.shape[0])
        lf0 = np.interp(idx, idx[voiced], lf0[voiced])
    gv = GVStats()
    for stream, data in (("mgc", mgc), ("lf0", lf0[:, None]), ("bap", bap)):
        var = np.var(data, axis=0)
        gv.means[stream] = float(np.mean(var))
        gv.variances[stream] = float(np.mean(var))
    return gv
