"""Self-contained demo: synthetic take -> trained voice -> rendered song.

``nonet demo`` calls :func:`run_demo`; the same function is used by the
end-to-end test, so the shipped demo *is* the regression test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from .dsp.synth_voice import MockSingerConfig, synth_demo_take
from .model.serializer import load_nonet
from .score.musicxml import DEMO_SCORE, parse_musicxml
from .synthesizer import SynthConfig, synthesize
from .trainer import TrainConfig, train_voice

__all__ = ["run_demo", "make_training_take"]


def make_training_take(seconds: float = 20.0, seed: int = 7):
    """Render a synthetic "singer" take long enough to train on."""
    cfg = MockSingerConfig(seed=seed)
    # each repetition of the demo phone pattern is ~5 s; compute the count
    reps = max(2, int(round(seconds / 5.0)))
    audio, f0, phones = synth_demo_take(cfg, repetitions=reps)
    return audio, f0, phones, cfg.sample_rate


def run_demo(
    out_dir: str | Path = "nonet_demo",
    seconds: float = 20.0,
    verbose: bool = True,
) -> Dict[str, Path]:
    """Run the full pipeline and return the paths of the artefacts."""
    import soundfile as sf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. synthetic training recording ---------------------------------
    audio, _f0, _phones, sr = make_training_take(seconds=seconds)
    take_path = out / "training_take.wav"
    sf.write(str(take_path), audio, sr, subtype="PCM_24")
    if verbose:
        print(f"synthetic take: {take_path} ({audio.shape[0] / sr:.1f}s)")

    # ---- 2. train --------------------------------------------------------
    voice_path = out / "demo_voice.nonet"
    train_voice(
        take_path,
        voice_path,
        TrainConfig(verbose=verbose, context_trees=True),
    )

    # ---- 3. render the demo score ---------------------------------------
    model = load_nonet(voice_path)
    score = parse_musicxml(DEMO_SCORE)
    wav_path = out / "demo_song.wav"
    synthesize(model, score, SynthConfig(), write_to=wav_path)
    if verbose:
        print(f"rendered song: {wav_path}")

    return {
        "training_take": take_path,
        "voice": voice_path,
        "song": wav_path,
        "score": _write_demo_score(out / "demo_score.musicxml"),
    }


def _write_demo_score(path: Path) -> Path:
    path.write_text(DEMO_SCORE, encoding="utf-8")
    return path
