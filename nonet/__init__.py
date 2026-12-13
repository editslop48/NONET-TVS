"""NONET-TVS — No Neural Network, Trainable Vocal Synthesizer.

A deterministic, classical (HMM/GMM + source-filter vocoder) singing-voice
synthesis engine.  There are no neural networks anywhere in this package: the
model is decision-tree-clustered context-dependent HMMs, generation is MLPG,
and synthesis is WORLD-style source-filter vocoding.

Quick start
-----------
>>> from nonet import train_voice, load_nonet, synthesize
>>> model, report = train_voice("singer.wav", "voice.nonet")   # doctest: +SKIP
>>> result = synthesize(load_nonet("voice.nonet"), "song.musicxml")  # doctest: +SKIP

Public API
----------
* :func:`nonet.trainer.train_voice` — train from a single recording.
* :func:`nonet.synthesizer.synthesize` — render a MusicXML score.
* :func:`nonet.model.serializer.load_nonet` / :func:`save_nonet` — the
  ``.nonet`` voice archive.
* :class:`nonet.types.VoiceModel` — the in-memory model.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .types import (
    AcousticFeatures,
    AlignmentError,
    DecisionTree,
    ModelFormatError,
    NonetError,
    NoteEvent,
    PhoneSegment,
    ScoreError,
    VocoderError,
    VoiceModel,
)

# Re-export the high-level entry points lazily to keep import time low and to
# avoid pulling in scipy/soundfile for code that only needs the types.
_LAZY = {
    "train_voice": ("nonet.trainer", "train_voice"),
    "TrainConfig": ("nonet.trainer", "TrainConfig"),
    "TrainingReport": ("nonet.trainer", "TrainingReport"),
    "synthesize": ("nonet.synthesizer", "synthesize"),
    "SynthConfig": ("nonet.synthesizer", "SynthConfig"),
    "SynthesisResult": ("nonet.synthesizer", "SynthesisResult"),
    "load_nonet": ("nonet.model.serializer", "load_nonet"),
    "save_nonet": ("nonet.model.serializer", "save_nonet"),
    "inspect_nonet": ("nonet.model.serializer", "inspect_nonet"),
    "load_score": ("nonet.score.musicxml", "load_score"),
    "parse_musicxml": ("nonet.score.musicxml", "parse_musicxml"),
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        module_name, attr = _LAZY[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'nonet' has no attribute {name!r}")


__all__ = [
    "__version__",
    "AcousticFeatures",
    "AlignmentError",
    "DecisionTree",
    "ModelFormatError",
    "NonetError",
    "NoteEvent",
    "PhoneSegment",
    "ScoreError",
    "VoiceModel",
    "VocoderError",
    "train_voice",
    "TrainConfig",
    "TrainingReport",
    "synthesize",
    "SynthConfig",
    "SynthesisResult",
    "load_nonet",
    "save_nonet",
    "inspect_nonet",
    "load_score",
    "parse_musicxml",
]
