#!/usr/bin/env python
"""Render a short demonstration song with no input files at all.

This is the same pipeline as ``nonet demo`` but written out so you can see each
call.  It synthesises a "singer" recording, trains a ``.nonet`` voice from it,
builds a score, and renders the audio.

    python examples/demo_pipeline.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from nonet import SynthConfig, TrainConfig, load_nonet, synthesize, train_voice
from nonet.dsp.synth_voice import MockSingerConfig, synth_demo_take
from nonet.score.musicxml import load_score
from nonet.synthesizer import write_wav

HERE = Path(__file__).resolve().parent
OUT = HERE / "demo_out"


def main() -> int:
    OUT.mkdir(exist_ok=True)

    # 1. "Record" a take.  In real life this is your own acapella .wav file.
    singer = MockSingerConfig()
    audio, _f0, _phones = synth_demo_take(singer, repetitions=3)
    take = OUT / "take.wav"
    sf.write(take, audio, singer.sample_rate)
    print(f"take: {take}  {len(audio) / singer.sample_rate:.1f} s")

    # 2. Train.  One argument of data, nothing else.
    voice_path = OUT / "voice.nonet"
    _model, report = train_voice(take, voice_path, TrainConfig(verbose=True))
    print(f"voice: {voice_path}  ({report.n_clusters} clusters, "
          f"{len(report.phones_found)} phones)")

    # 3. Sing.  Autopitch strength, formant shift and breathiness are all knobs.
    model = load_nonet(voice_path)
    score = load_score(HERE / "twinkle.musicxml")
    for strength in (0.0, 1.0, 1.5):
        result = synthesize(model, score, SynthConfig(autopitch_strength=strength))
        path = OUT / f"twinkle_autopitch_{strength:.1f}.wav"
        write_wav(path, result.audio, model.sample_rate)
        rms = float(np.sqrt(np.mean(np.asarray(result.audio) ** 2)))
        print(f"rendered {path.name}  rms {rms:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
