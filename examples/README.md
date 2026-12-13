# Examples

Everything here runs offline. Both scripts are pure Python and use only the
`nonet` package.

| File | What it does |
| --- | --- |
| `demo_pipeline.py` | Trains a voice from a synthetic take and renders the melody at three autopitch strengths |
| `train_and_sing.py` | Trains on **your own** recording and sings `twinkle.musicxml` |
| `twinkle.musicxml` | A plain-lyrics score (words go through the bundled CMUdict) |
| `twinkle_arpabet.musicxml` | The same melody with explicit `[ARPAbet]` tags, bypassing the dictionary |

## Run the self-contained demo

```bash
python examples/demo_pipeline.py
```

Writes to `examples/demo_out/`:

```
take.wav                          # the "acapella" input
voice.nonet                       # trained archive
twinkle_autopitch_0.0.wav         # strict MIDI tuning
twinkle_autopitch_1.0.wav         # learned singer style
twinkle_autopitch_1.5.wav         # exaggerated
```

## Train on your own voice

```bash
python examples/train_and_sing.py my_take.wav
```

`my_take.wav` must be one mono file of ~30 s to 5 min of sustained singing. No
transcript, MIDI or labels of any kind are needed. The script prints the phone
inventory the trainer discovered, lists any phones it never heard, and renders
`examples/sung_twinkle.wav`.

## Or just use the CLI

```bash
nonet demo                                             # zero-input demo
nonet train my_take.wav -o my_voice.nonet              # train
nonet synth my_voice.nonet examples/twinkle.musicxml -o sung.wav
nonet synth my_voice.nonet examples/twinkle.musicxml -o wild.wav \
    --autopitch-strength 1.5 --formant-shift 1.1 --breathiness 1.4
nonet inspect my_voice.nonet
```

## Writing your own score

Any MusicXML file works. The only NONET-specific convention is that a lyric may
contain an ARPAbet tag in square brackets, which bypasses the pronunciation
dictionary for that word:

```xml
<lyric><text>[DH AH] the</text></lyric>
```

Use `build_score_from_notes` when you want to build a score in code instead of
writing XML:

```python
from nonet.score.musicxml import build_score_from_notes

score = build_score_from_notes(
    [("la", 60, 2.0), ("[IY NG K] la", 64, 2.0), ("", 67, 1.0), ("ma", -1, 1.0)],
    tempo_bpm=100,
)  # a MIDI pitch of -1 is a rest
```
