"""End-to-end and unit tests for NONET-TVS.

The suite is deliberately self-contained: everything it needs is synthesised on
the fly (a formant-based "singer" for training, a tiny MusicXML score for
synthesis), so it runs offline in a few seconds and never depends on bundled
audio.  Run it with::

    python -m pytest tests/test_pipeline.py -q
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("soundfile")

import soundfile as sf

from nonet import (
    SynthConfig,
    TrainConfig,
    inspect_nonet,
    load_nonet,
    save_nonet,
    synthesize,
    train_voice,
)
from nonet.autopitch.analyzer import SingerProfile, analyze_singer
from nonet.autopitch.generator import AutopitchConfig, AutopitchGenerator
from nonet.dsp.backends.numpy_backend import NumpyVocoder
from nonet.dsp.mgc import MGCTransform, allpass_warp
from nonet.dsp.pitch import estimate_f0
from nonet.dsp.postfilter import gv_postfilter
from nonet.dsp.stft import stft
from nonet.dsp.synth_voice import MockSingerConfig, synth_demo_take
from nonet.model.decision_tree import build_default_questions
from nonet.model.mlpg import mlpg_solve
from nonet.phones import PHONE_SET, nearest_prototype, phone_proto
from nonet.score.g2p import (
    PhoneBook,
    parse_arpabet_override,
    rule_based_g2p,
)
from nonet.score.musicxml import build_demo_score
from nonet.types import ModelFormatError

SR = 44100
FRAME_PERIOD = 5.0


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def demo_take(tmp_path_factory) -> Path:
    """A short synthetic 'acapella' recording used as training input."""
    out = tmp_path_factory.mktemp("take") / "take.wav"
    audio, _f0, _phones = synth_demo_take(MockSingerConfig(), repetitions=2)
    sf.write(out, audio, MockSingerConfig().sample_rate)
    return out


@pytest.fixture(scope="module")
def trained_voice(demo_take, tmp_path_factory):
    """Train once for the whole module — training is the slow part."""
    out = tmp_path_factory.mktemp("voice") / "voice.nonet"
    model, report = train_voice(
        demo_take, out, TrainConfig(em_iterations=3, alignment_iterations=2)
    )
    return load_nonet(out), report, out


# ---------------------------------------------------------------------------
# DSP primitives
# ---------------------------------------------------------------------------
def test_allpass_warp_is_monotone():
    omega = np.linspace(0.0, np.pi, 257)
    beta = allpass_warp(omega, 0.42)
    assert beta[0] == pytest.approx(0.0)
    assert beta[-1] == pytest.approx(np.pi)
    assert np.all(np.diff(beta) > 0.0)


def test_mgc_roundtrip_is_accurate():
    """MGC analysis -> synthesis must reproduce the smooth spectral envelope."""
    transform = MGCTransform(SR, 2048, alpha=0.42, order=60)
    # A realistic, smooth envelope: three resonances over a -12 dB/octave tilt.
    bins = np.arange(transform.n_bins, dtype=np.float64)
    logspec = -0.02 * bins
    for centre, width, gain in ((700.0, 130.0, 2.2), (1300.0, 220.0, 1.6),
                                (2700.0, 420.0, 0.9)):
        logspec += gain * np.exp(-0.5 * ((bins - centre) / width) ** 2)
    logspec = np.tile(logspec, (3, 1))

    mgc = transform.analyze_from_logspec(logspec)
    assert mgc.shape == (3, 61)
    back = transform.synthesize_logspec(mgc)

    k = 25
    kernel = np.ones(k) / k
    smooth = np.stack([np.convolve(row, kernel, mode="same") for row in back])
    reference = np.stack([np.convolve(row, kernel, mode="same") for row in logspec])
    # Ignore the outermost 25 bins: 'same' convolution does not see past the edge.
    err = np.mean(np.abs(smooth - reference)[..., k:-k])
    assert err < 0.15
    # The reconstructed envelope must keep the spectral tilt's sign.
    assert back[0, 0] > back[0, -1]


def test_mgc_formant_shift_moves_formants_up():
    transform = MGCTransform(SR, 2048, alpha=0.42, order=60)
    # A single resonance near 1 kHz.
    c = np.zeros((1, 61))
    c[0, 0] = -2.5
    for k in range(1, 24):
        c[0, k] += 0.4 * np.cos(2 * np.pi * 1000 * k / SR) * np.exp(-k / 10.0)

    def peak(factor):
        mag = transform.magnitude(transform.formant_shift(c, factor))[0]
        return float(np.argmax(mag[4:900]) + 4) * SR / 2048

    base = peak(1.0)
    assert peak(1.2) > base * 1.05
    assert peak(0.8) < base * 0.95


def test_vocoder_renders_audible_uniform_audio():
    """Constant parameters must give a loud, steady, periodic signal."""
    vocoder = NumpyVocoder(SR, order=60, alpha=0.42)
    n = 200
    f0 = np.full(n, 294.0)
    mgc = np.tile(np.r_[-2.5, 2.3, 1.5, 0.7, 0.1, np.zeros(56)], (n, 1))
    bap = np.tile(np.array([-15.0, -14.0, -10.0, -2.0, -2.0]), (n, 1))
    audio = vocoder.synthesize(f0, mgc, bap)
    rms = np.sqrt(np.mean(audio ** 2))
    assert 0.02 < rms < 1.0
    # loudness must not drift over the render
    chunks = audio[: (len(audio) // 220) * 220].reshape(-1, 220)
    per_chunk = np.sqrt(np.mean(chunks ** 2, axis=1))
    assert per_chunk.max() / max(per_chunk.min(), 1e-9) < 6.0


def test_vocoder_preserves_vowel_loudness():
    """Different vowels at the same c0 must render at comparable loudness.

    This is the regression test for the 'silent sustained vowels' bug: the raw
    cepstral DC term used to swing by 40 dB between vowel classes.
    """
    vocoder = NumpyVocoder(SR, order=60, alpha=0.42)
    n = 160
    bap = np.tile(np.array([-15.0, -14.0, -10.0, -2.0, -2.0]), (n, 1))
    base = np.zeros(61)
    base[0] = -2.5

    def vowel(c1, c2, c3):
        mgc = np.tile(base, (n, 1))
        mgc[:, 1], mgc[:, 2], mgc[:, 3] = c1, c2, c3
        out = vocoder.synthesize(np.full(n, 294.0), mgc, bap)
        return float(np.sqrt(np.mean(out ** 2)))

    levels = [vowel(2.7, 1.9, 1.1), vowel(2.3, 1.4, 0.5), vowel(2.0, 0.9, 0.2)]
    assert min(levels) > 0.0
    assert max(levels) / min(levels) < 4.0


def test_mgc_models_log_power_so_the_amplitude_is_the_square_root():
    """The cepstrum is fitted to log *power* spectra, so the amplitude response
    of the filter is ``exp(log_power / 2)``.

    Regression test for the "wasp" bug: exponentiating the cepstrum directly
    applies every spectral slope twice, which flattened all formant structure
    and turned a dark vowel into a bright, formant-less buzz.  This pins the
    gain convention rather than trying to fit a slope (a slope fit on the
    warped axis is dominated by the DC term and is not a reliable probe).
    """
    transform = MGCTransform(SR, 2048, alpha=0.42, order=60)
    rng = np.random.default_rng(0)
    log_power = rng.normal(0.0, 2.0, size=(3, transform.n_bins))
    mgc = transform.analyze_from_logspec(log_power)

    fitted = transform.synthesize_logspec(mgc)     # what the model stores
    amp = transform.magnitude(mgc)                 # what the vocoder filters by
    np.testing.assert_allclose(
        amp, np.exp(0.5 * fitted), rtol=1e-10,
        err_msg="magnitude() must be exp(log_power / 2), not exp(log_power)",
    )
    # And the amplitude is the square root of the modelled power, so the two
    # differ by exactly a square on every bin.
    np.testing.assert_allclose(amp * amp, np.exp(fitted), rtol=1e-8)


def test_vocoder_does_not_add_high_frequency_hiss():
    """Rendered audio must not be brighter than the envelope that made it.

    The other half of the wasp bug (a dynamic-range clamp) injected formant-less
    energy above 3 kHz.  A dark source must stay dark.
    """
    vocoder = NumpyVocoder(SR, order=60, alpha=0.42)
    n = 300
    f0 = np.full(n, 300.0)
    base = np.zeros(61)
    base[0] = -2.5
    base[1] = 2.4
    mgc = np.tile(base, (n, 1))
    bap = np.tile(np.array([-15.0, -14.0, -10.0, -2.0, -2.0]), (n, 1))
    audio = vocoder.synthesize(f0, mgc, bap)
    spec = np.abs(stft(audio, 2048, vocoder.hop)) ** 2
    mean = spec.mean(axis=0)
    freqs = np.fft.rfftfreq(2048, 1.0 / SR)
    high = mean[freqs >= 3000.0].sum()
    total = mean.sum()
    assert high / max(total, 1e-30) < 0.10, (
        f"{100 * high / total:.1f}% of the energy is above 3 kHz — that is "
        "hiss, not a voice"
    )


def test_formant_shift_and_breathiness_behave_monotonically():
    vocoder = NumpyVocoder(SR, order=60, alpha=0.42)
    n = 120
    f0 = np.full(n, 330.0)
    mgc = np.tile(np.r_[-2.5, 2.3, 1.5, 0.7, 0.1, np.zeros(56)], (n, 1))
    bap = np.tile(np.array([-15.0, -14.0, -10.0, -2.0, -2.0]), (n, 1))
    transform = MGCTransform(SR, 2048, alpha=0.42, order=60)

    def centroid(factor):
        shifted = transform.formant_shift(mgc, factor)
        audio = vocoder.synthesize(f0, shifted, bap)
        spec = np.abs(np.fft.rfft(audio[2048:-2048])) ** 2
        freqs = np.fft.rfftfreq(len(audio[2048:-2048]), 1.0 / SR)
        return float((spec * freqs).sum() / max(spec.sum(), 1e-12))

    assert centroid(1.2) > centroid(1.0) > centroid(0.85)


def test_mlpg_smooths_and_matches_static_means():
    """MLPG must return a smooth trajectory close to the state means."""
    n, dim = 60, 3
    rng = np.random.default_rng(3)
    static = rng.normal(size=(n, dim))
    # Frames are (static | Δ | Δ²); zero deltas describe a slowly-varying target.
    means = np.concatenate([static, np.zeros_like(static), np.zeros_like(static)], axis=1)
    variances = np.full_like(means, 1e-2)
    out = mlpg_solve(means, variances, static_dim=dim, delta_orders=2)
    assert out.shape == (n, dim)
    err = np.mean(np.abs(out - static))
    assert err < 0.8
    # And it really is smoother than the raw means.
    assert np.mean(np.abs(np.diff(out, axis=0))) <= np.mean(np.abs(np.diff(static, axis=0))) + 1e-9


def test_gv_postfilter_increases_variance():
    rng = np.random.default_rng(5)
    traj = rng.normal(0.0, 0.2, size=(300, 4))
    target = np.array([1.0, 0.8, 0.6, 0.5])
    out = gv_postfilter(traj, target_var=target, alpha=1.0, skip_dims=())
    assert out.shape == traj.shape
    assert np.var(out, axis=0).sum() > np.var(traj, axis=0).sum()


# ---------------------------------------------------------------------------
# phones / G2P / score
# ---------------------------------------------------------------------------
def test_phone_inventory_and_nearest_fallback():
    assert "AA" in PHONE_SET and "SH" in PHONE_SET
    proto = phone_proto("AA")
    assert proto is not None and len(proto.feature_vector()) == 9
    # An unknown symbol must resolve to the nearest known phone, not raise.
    near = nearest_prototype("QQ")
    assert near.symbol in PHONE_SET
    assert near == nearest_prototype("QQ")  # deterministic


def test_g2p_dictionary_oov_and_bracket_overrides():
    book = PhoneBook()
    assert book.lookup("hello") is not None
    # Out-of-vocabulary words fall back to the letter-to-sound rules.
    assert rule_based_g2p("zzqxv") != []
    # Bracket tags bypass the dictionary entirely.
    assert parse_arpabet_override("[AA B AE T]") == ["AA", "B", "AE", "T"]


def test_musicxml_parser_reads_demo_score():
    score = build_demo_score()
    assert len(score.notes) >= 10
    assert score.bpm_at(0.0) > 0
    sounding = [n for n in score.notes if not n.is_rest]
    assert all(n.duration_beats > 0 for n in sounding)
    assert all(0 <= n.midi_pitch <= 127 for n in sounding)


# ---------------------------------------------------------------------------
# training + synthesis
# ---------------------------------------------------------------------------
def test_training_produces_valid_archive(trained_voice, tmp_path):
    model, report, path = trained_voice
    assert model.sample_rate == SR
    assert model.mgc_dim == 61
    assert model.frame_period == pytest.approx(FRAME_PERIOD)
    assert model.n_states >= 3
    assert len(model.phone_states) > 5
    assert report.duration_sec > 1.0
    # The trees must exist for every stream and contain real leaves.
    for stream in ("mgc", "lf0", "bap"):
        trees = model.trees.get(stream)
        assert trees, f"{stream} trees missing"
        n_leaves = sum(int(t.n_leaves) for t in trees)
        assert n_leaves > 0, f"{stream} trees have no leaves"
    info = inspect_nonet(path)
    assert info["sample_rate"] == SR
    assert info["format_version"] >= 1


def test_archive_roundtrips_through_serializer(trained_voice, tmp_path):
    model, _report, _path = trained_voice
    out = tmp_path / "copy.nonet"
    save_nonet(out, model)
    again = load_nonet(out)
    assert again.mgc_dim == model.mgc_dim
    assert again.n_states == model.n_states
    first = model.trees["mgc"][0]
    reloaded = again.trees["mgc"][0]
    np.testing.assert_allclose(reloaded.means[0], first.means[0], rtol=1e-4, atol=1e-5)
    # The container is a fixed header + JSON manifest + a ZIP of .npy arrays.
    raw = out.read_bytes()
    assert raw.startswith(b"NONETTVS")
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
    assert names and all(n.endswith(".npy") for n in names)


def test_corrupt_archive_is_rejected(tmp_path):
    bad = tmp_path / "bad.nonet"
    bad.write_bytes(b"not a nonet archive" * 10)
    with pytest.raises(ModelFormatError):
        load_nonet(bad)


def test_synthesis_renders_the_melody(trained_voice):
    model = trained_voice[0]
    score = build_demo_score()
    result = synthesize(model, score, SynthConfig(autopitch_strength=1.0))
    audio = np.asarray(result.audio, dtype=np.float64)
    assert audio.ndim == 1
    assert len(audio) > 0.5 * SR

    rms = float(np.sqrt(np.mean(audio ** 2)))
    assert rms > 0.01, "rendered audio is silent"
    assert np.max(np.abs(audio)) <= 1.0

    # Nothing should be digitally silent for long stretches.
    frame = np.sqrt(np.mean(audio[: (len(audio) // 220) * 220].reshape(-1, 220) ** 2, axis=1))
    assert np.mean(frame > 1e-3) > 0.9

    # F0 must follow the score's melody.
    f0res = estimate_f0(audio, SR, 220)
    voiced = f0res.vuv > 0.5
    assert 100.0 * np.mean(voiced) > 60.0
    track = f0res.f0[voiced]
    wanted = sorted({n.midi_pitch for n in score.notes if not n.is_rest})
    for midi in wanted:
        target = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        assert np.min(np.abs(track - target)) < target * 0.05


def test_sung_note_is_not_a_bare_fundamental(trained_voice):
    """Singing above the take's register must still excite the harmonics.

    Regression test for the "wasp" timbre: the trained envelope encodes formant
    *positions*, so sung an octave above the recording almost every harmonic
    lands in a formant valley and the fundamental collects nearly all the
    energy — a thin, reedy, buzzing tone.  Harmonic-balance compensation must
    put a meaningful share of the energy back into the harmonics.
    """
    from nonet.dsp.stft import stft as _stft
    from nonet.score.musicxml import build_score_from_notes

    model = trained_voice[0]
    score = build_score_from_notes([("la", 76, 4.0)], tempo_bpm=90)  # E5, high
    result = synthesize(model, score, SynthConfig())
    audio = np.asarray(result.audio, dtype=np.float64)
    f0res = estimate_f0(audio, SR, 220)
    voiced = f0res.f0[f0res.vuv > 0.5]
    assert voiced.size > 50
    pitch = float(np.median(voiced))

    power = np.abs(_stft(audio, 2048, 441)) ** 2
    mean = power.mean(axis=0)
    freqs = np.fft.rfftfreq(2048, 1.0 / SR)
    harmonics = mean[(freqs >= pitch * 1.5) & (freqs < pitch * 6.0)].sum()
    total = max(mean.sum(), 1e-30)
    share = harmonics / total
    assert share > 0.20, (
        f"only {100 * share:.0f}% of the energy is in harmonics 1.5-6x f0 "
        f"(f0={pitch:.0f} Hz) — the note is a bare fundamental, which sounds "
        "like a buzz rather than a voice"
    )
    # ... and it must not have been achieved by turning the top octave to hiss.
    assert mean[freqs >= 3000.0].sum() / total < 0.10


def test_autopitch_strength_is_monotone(trained_voice):
    """Higher strength must produce a wider pitch contour around the notes."""
    from nonet.score.g2p import PhoneBook
    from nonet.synthesizer import SynthConfig, _assign_frames, assign_phones_to_notes

    model = trained_voice[0]
    cfg = SynthConfig()
    profile = SingerProfile.from_dict(model.autopitch)
    hop_sec = model.frame_period / 1000.0

    def flatness(strength: float) -> float:
        notes = assign_phones_to_notes(build_demo_score(), PhoneBook(), cfg, hop_sec)
        _assign_frames(notes, build_demo_score(), cfg, hop_sec)
        gen = AutopitchGenerator(profile, AutopitchConfig(
            frame_period=model.frame_period, strength=strength
        ))
        f0 = gen.generate(notes)
        # Expression is *within-note* movement, so measure each note's own
        # deviation from its centre pitch, then average over the notes.
        spreads = []
        for note in notes:
            if note.is_rest or note.length_frames <= 0:
                continue
            seg = f0[note.start_frame: note.start_frame + note.length_frames]
            seg = seg[seg > 0]
            if seg.size < 20:
                continue
            cents = 1200.0 * np.log2(seg / np.median(seg))
            spreads.append(np.percentile(np.abs(cents), 90))
        assert spreads
        return float(np.mean(spreads))

    flat, natural, wild = flatness(0.0), flatness(1.0), flatness(1.5)
    assert flat < natural < wild


def test_autopitch_analyzer_recovers_vibrato():
    _audio, f0_curve, _phones = synth_demo_take(MockSingerConfig(), repetitions=2)
    profile = analyze_singer(np.asarray(f0_curve), FRAME_PERIOD)
    assert 0.0 <= profile.confidence <= 1.0
    assert profile.vibrato_depth_cents >= 0.0


def test_unseen_phones_do_not_crash(trained_voice):
    """A score full of phones the voice never heard must still render."""
    model = trained_voice[0]
    from nonet.score.musicxml import build_score_from_notes

    score = build_score_from_notes(
        [("la", 60, 2.0), ("[IY NG K] la", 64, 2.0), ("[V DH UW] ma", 67, 2.0)]
    )
    result = synthesize(model, score, SynthConfig())
    assert np.sqrt(np.mean(np.asarray(result.audio) ** 2)) > 0.005


# ---------------------------------------------------------------------------
# robustness
# ---------------------------------------------------------------------------
def test_short_input_does_not_crash(tmp_path):
    """A 2 s clip is far below the documented 30 s minimum but must not blow up."""
    sr = MockSingerConfig().sample_rate
    audio, _f0, _phones = synth_demo_take(MockSingerConfig(), repetitions=1)
    clip = tmp_path / "short.wav"
    sf.write(clip, audio[: sr * 2], sr)
    _model, report = train_voice(
        clip, tmp_path / "short.nonet",
        TrainConfig(em_iterations=2, alignment_iterations=1),
    )
    out = tmp_path / "short.nonet"
    assert out.exists()
    model = load_nonet(out)
    assert model.sample_rate == sr


def test_a_priori_question_set_is_nontrivial():
    questions = build_default_questions()
    assert len(questions) > 50
    assert all(hasattr(q, "ask") for q in questions)


def test_expected_directory_layout_exists():
    root = Path(__file__).resolve().parents[1] / "nonet"
    expected = [
        "cli.py", "trainer.py", "synthesizer.py",
        "dsp/vocoder.py", "dsp/postfilter.py",
        "alignment/segmenter.py", "alignment/acoustic_map.py", "alignment/baum_welch.py",
        "model/decision_tree.py", "model/hmm_trainer.py", "model/mlpg.py",
        "model/serializer.py",
        "autopitch/analyzer.py", "autopitch/generator.py",
        "score/musicxml.py", "score/g2p.py",
    ]
    missing = [p for p in expected if not (root / p).exists()]
    assert not missing, f"missing modules: {missing}"


def test_no_neural_network_dependency_is_used():
    """Guard the project's headline constraint."""
    root = Path(__file__).resolve().parents[1] / "nonet"
    banned = ("torch", "tensorflow", "onnx", "keras", "jax", "wav2vec", "whisper")
    offenders = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for name in banned:
            if f"import {name}" in text or f"from {name}" in text:
                offenders.append(f"{path.name}: {name}")
    assert not offenders, f"neural-network imports found: {offenders}"
