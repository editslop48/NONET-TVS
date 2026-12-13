#!/usr/bin/env python
"""Train a voice from your own recording and sing the bundled example score.

Usage
-----
    python examples/train_and_sing.py path/to/your_take.wav

``your_take.wav`` should be one mono file of roughly 30 s to 5 min of sustained
singing — no transcript, no MIDI, no labels.  The script prints what the trainer
discovered, warns about phones it never heard, then renders
``examples/sung_twinkle.wav``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from nonet import (
    SynthConfig,
    TrainConfig,
    load_nonet,
    load_score,
    synthesize,
    train_voice,
)

HERE = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    take = Path(argv[1])
    if not take.exists():
        print(f"no such file: {take}", file=sys.stderr)
        return 1

    voice_path = HERE / "my_voice.nonet"
    print(f"training from {take} ...")
    _model, report = train_voice(
        take,
        voice_path,
        TrainConfig(em_iterations=6, alignment_iterations=5, seed=1234, verbose=True),
    )

    print()
    print(f"  take duration   : {report.duration_sec:.1f} s")
    print(f"  phrases         : {report.n_phrases}")
    print(f"  phone candidates: {report.n_segments}")
    print(f"  clusters        : {report.n_clusters}")
    print(f"  phones learned  : {len(report.phones_found)}")
    print(f"  autopitch conf. : {report.autopitch_confidence:.2f}")
    if report.phones_missing:
        print(f"  not heard       : {' '.join(report.phones_missing)}")
        print("                    (these use the nearest-class tree fallback)")
    for warning in report.warnings:
        print(f"  warning: {warning}")

    print()
    model = load_nonet(voice_path)
    score = load_score(HERE / "twinkle.musicxml")
    out = HERE / "sung_twinkle.wav"
    result = synthesize(
        model,
        score,
        SynthConfig(autopitch_strength=1.0, breathiness=1.1, gain_db=-3.0),
    )
    from nonet.synthesizer import write_wav  # local import keeps the top tidy

    write_wav(out, result.audio, model.sample_rate)
    print(f"rendered {out}  ({len(result.audio) / model.sample_rate:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
