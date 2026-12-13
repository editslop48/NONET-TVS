# NONET-TVS

**No Neural Network, Trainable Vocal Synthesizer.**

NONET-TVS is a deterministic, classical-statistical singing synthesizer written
in pure Python. You give it **one raw acapella recording** — no transcript, no
MIDI, no parallel data — and it discovers the phonemes acoustically, anchors them
to ARPAbet, trains context-dependent HMMs with MDL decision trees, and can then
sing any MusicXML score with a controllable "singer style".

There is **no neural network anywhere in this project**: no PyTorch, no
TensorFlow, no ONNX, no neural vocoder, no wav2vec/Whisper. Everything is
classical DSP plus HMM/GMM/decision-tree statistics:

| Stage | Method |
| --- | --- |
| Analysis | FFT-YIN pitch, de-rippled warped mel-generalised cepstrum (MGC), 5-band aperiodicity (BAP) |
| Segmentation | energy + spectral-flux + HNR + formant-based syllable/phone discovery |
| Phone discovery | k-means → GMM-HMM → Baum–Welch refinement, ≈40–45 clusters |
| Anchoring | Hungarian assignment onto a universal ARPAbet acoustic prototype table |
| Acoustic modelling | 5-state left-to-right HMMs, Baum–Welch, static+Δ+Δ² features |
| Context clustering | quinphone + musical context, MDL decision-tree splitting |
| Parameter generation | MLPG (maximum-likelihood parameter generation) + Toda–Tokuda GV post-filter |
| Synthesis | delta-pulse glottal source + BAP-derived aperiodic noise → time-varying MGC envelope |
| Expression | Autopitch: overshoot, scoop, vibrato, preparation dips, phrase-final droop |

---

## Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

Requirements are deliberately boring: `numpy`, `scipy`, `soundfile`, `typer`.

Optional extras:

```bash
pip install -e '.[world]'    # pyworld + pysptk: bit-exact WORLD/HTS front end
pip install -e '.[all]'      # world + musicxml + dev tooling
pip install -e '.[dev]'      # pytest, ruff
```

The pure-NumPy vocoder is the default and needs no compiler. `pyworld`/`pysptk`
are only used if you ask for `--backend world` and they are actually installed;
otherwise NONET falls back to NumPy and tells you so.

---

## Quick start

One command, no arguments — trains a synthetic voice, renders a song, writes
everything to `nonet_demo/`:

```bash
nonet demo
```

Output:

```
nonet_demo/training_take.wav     # the "acapella" recording used for training
nonet_demo/demo_voice.nonet      # the trained voice archive
nonet_demo/demo_score.musicxml   # the score that was sung
nonet_demo/demo_song.wav         # the rendered song
```

### Train on your own voice

```bash
nonet train my_take.wav -o my_voice.nonet
```

`my_take.wav` must be **one mono file**, roughly 30 s – 5 min of *sustained
singing* (long notes are what make the autopitch profile work). No text, MIDI or
label file is needed or accepted.

Useful options:

```bash
nonet train my_take.wav -o my_voice.nonet \
    --sample-rate 44100 \
    --em-iterations 6 \
    --alignment-iterations 5 \
    --phones-min 40 --phones-max 45 \
    --frame-period 5 \
    --backend auto \
    --seed 1234
```

Run `nonet train --help` for the full list. Training progress is printed to
stderr as percentages; the model is written atomically when the last stage
finishes.

### Sing a score

```bash
nonet synth my_voice.nonet song.musicxml -o out.wav
```

Expression and tone controls:

```bash
nonet synth my_voice.nonet song.musicxml -o out.wav \
    --autopitch-strength 1.2   # 0 = strict MIDI, 1 = learned style, 1.5 = exaggerated
    --formant-shift 1.06       # >1 brighter/shorter tract, <1 darker
    --breathiness 1.3          # >1 breathier, <1 cleaner
    --gv 0.8                   # global-variance strength (keeps the voice from buzzing)
    --gain-db -3
    --transpose -2             # semitones
    --tempo 96                 # override the score's tempo
```

`--autopitch-strength 0` gives you dead-straight, quantised MIDI pitches; `1`
reproduces the vibrato/attack behaviour measured from your recording.

### Inspect a voice

```bash
nonet inspect my_voice.nonet          # human-readable summary
nonet inspect my_voice.nonet --json   # machine-readable
```

Shows sample rate, feature dimensions, how many phones were learned, per-stream
tree leaf counts, the extracted singer profile (vibrato rate/depth, attack
offset, phrase droop, tuning) and any training warnings — e.g. which ARPAbet
phones were never heard and will fall back to their nearest phonetic class.

---

## The `.nonet` format

A `.nonet` file is a single portable archive:

```
┌───────────────────────────────────────────────┐
│ b"NONETTVS"  8 bytes magic                    │
│ uint32 format_version                         │
│ uint32 manifest_length                        │
│ uint32 archive_length                         │
├───────────────────────────────────────────────┤
│ JSON manifest (metadata + decision trees +    │
│ state Gaussians + GV stats + autopitch        │
│ profile + SHA-256 digests of every array)     │
├───────────────────────────────────────────────┤
│ ZIP: one float32 .npy per parameter array     │
└───────────────────────────────────────────────┘
```

Everything needed to reproduce a render is inside the file, including the
metadata (format version, sample rate, feature dimensions, creation date,
training duration) and the SHA-256 of each array, which is verified on load.

```python
from nonet import load_nonet, inspect_nonet

model = load_nonet("my_voice.nonet")
print(model.sample_rate, model.mgc_dim, model.n_states)
print(inspect_nonet("my_voice.nonet")["phones_trained"])
```

---

## Python API

### Train

```python
from nonet import train_voice, TrainConfig

model, report = train_voice(
    "my_take.wav",
    "my_voice.nonet",
    TrainConfig(em_iterations=6, alignment_iterations=5, seed=1234),
    )
print(report.n_phrases, report.n_clusters, report.phones_found)
print("never heard:", report.phones_missing)
```

### Synthesize

```python
from nonet import load_nonet, load_score, synthesize, SynthConfig

model = load_nonet("my_voice.nonet")
score = load_score("song.musicxml")
result = synthesize(model, score, SynthConfig(autopitch_strength=1.2))

result.audio    # float64 mono, model.sample_rate
result.notes    # per-note timing used for the render
```

`train_voice` also accepts an in-memory waveform, and `synthesize` accepts an
in-memory `Score` built with `nonet.score.musicxml.build_score_from_notes` — handy
for tests and notebooks:

```python
from nonet.score.musicxml import build_score_from_notes

score = build_score_from_notes(
    [("la", 60, 2.0), ("[IY NG K] la", 64, 2.0), ("ma", 67, 1.0)],
    tempo_bpm=100,
)
```

### Vocoder access

```python
from nonet.dsp.vocoder import available_backends, create_vocoder

print(available_backends())            # ('numpy',) or ('numpy', 'world')
vocoder = create_vocoder("numpy", sample_rate=44100, mgc_order=60)
f0, vuv, mgc, bap = vocoder.analyze(audio)
audio = vocoder.synthesize(f0, mgc, bap)
```

---

## Score input

`nonet synth` reads standard MusicXML (`.musicxml`, `.xml`, `.mxl` compressed).
It handles notes, rests, ties across barlines, chords, grace notes, tempo marks,
time-signature changes, dynamics and lyrics.

Lyrics are converted to ARPAbet by a **bundled CMUdict** (135 k entries) with a
deterministic letter-to-sound rule fallback for words that are not in it.

You can always bypass the dictionary by writing ARPAbet directly inside square
brackets in the lyric:

```xml
<lyric><text>[DH AH] the</text></lyric>
<lyric><text>[K AE T]</text></lyric>
```

The bracket tag wins over any dictionary entry, which makes it easy to fix
pronunciation without editing the score's words.

Durations are allocated the way a singer would: **consonants are elastic and
start just before the beat**, while **vowels carry the note's rhythm**. So a
quarter-note C4 on "stra" sings a C4 for the beat with a short `S T R` lead-in.

---

## Testing

```bash
python -m pytest tests/test_pipeline.py -q
```

The suite synthesises everything it needs (a formant-based "singer" take and a
small score), so it runs offline in about 15 seconds. It covers the DSP
primitives, MGC round-trip and formant shifting, the vocoder's loudness
consistency, MLPG and GV, the G2P and MusicXML parsers, `.nonet` round-trips and
corruption handling, end-to-end training + synthesis (including that the rendered
pitch actually tracks the melody), unseen-phone fallback, short-input
robustness, the required directory layout, and a guard test that asserts no
neural-network library is imported anywhere in the package.

---

## Project layout

```
nonet/
├── cli.py                  # nonet train / synth / inspect / demo / version
├── trainer.py              # 11-stage training pipeline
├── synthesizer.py          # score -> audio
├── demo.py                 # self-contained demo (synthetic take + song)
├── phones.py               # ARPAbet inventory + acoustic prototypes
├── types.py                # dataclasses, exceptions, feature types
├── data/
│   ├── cmudict.dict        # bundled CMUdict (135,166 entries)
│   └── CMUDICT_LICENSE
├── dsp/
│   ├── vocoder.py          # backend factory: analyze() / synthesize()
│   ├── mgc.py              # warped mel-generalised cepstrum + formant shift
│   ├── pitch.py            # FFT-YIN F0, band aperiodicity, HNR
│   ├── features.py         # formants, MFCC, LPC, centroid, ZCR
│   ├── stft.py             # windowed STFT / ISTFT
│   ├── postfilter.py       # GV post-filter, GV optimisation, spectral shaping
│   ├── synth_voice.py      # synthetic "singer" used by the demo and tests
│   └── backends/
│       ├── base.py         # backend protocol
│       ├── numpy_backend.py# pure-NumPy source-filter vocoder (default)
│       └── world_backend.py# optional WORLD + pysptk front end
├── alignment/
│   ├── segmenter.py        # unsupervised syllable/phone segmentation
│   ├── acoustic_map.py     # clustering + ARPAbet anchoring
│   └── baum_welch.py       # embedded-HMM boundary refinement
├── model/
│   ├── decision_tree.py    # MDL context trees + a-priori question set
│   ├── hmm_trainer.py      # left-to-right Baum-Welch EM
│   ├── context.py          # quinphone + musical context construction
│   ├── mlpg.py             # banded MLPG solver
│   └── serializer.py       # .nonet read/write/inspect
├── autopitch/
│   ├── analyzer.py         # measure a singer's expression from F0
│   └── generator.py        # apply that expression to a score
└── score/
    ├── musicxml.py         # MusicXML / MXL parser
    └── g2p.py              # CMUdict + rule-based G2P + [ARPAbet] overrides
```

---

## Design notes

**No transcripts.** Phone discovery is unsupervised: the segmenter proposes
syllable-like units, k-means/GMM groups their acoustics, Baum–Welch refines the
boundaries, and the clusters are matched to ARPAbet by comparing acoustic
prototypes (formants, centroid, ZCR, HNR, voicing, manner). A voice trained on
23 discovered phones can still sing all 39+ phones, because unseen symbols
resolve through the decision trees to the nearest phonetic class.

**Never raw HMM means.** Synthesis always runs MLPG over static+Δ+Δ² features to
get a smooth trajectory, then applies the Toda–Tokuda global-variance post-filter.
Without GV, MLPG output is systematically over-smoothed and sounds muffled and
buzzy; the GV statistics are stored per stream in the archive.

**MGC, not raw FFT.** Averaging raw spectral bins inside an HMM state smears
formants. A 61-dimension warped MGC averages gracefully and inverts cleanly.

**Gain convention.** The cepstrum is fitted to log *power* spectra, so the
vocoder's amplitude response is `exp(log_power / 2)`. Exponentiating the
cepstrum directly applies every spectral slope twice, flattening the formants
into a formant-less buzz — the single most audible defect during development,
and now pinned by `test_mgc_models_log_power_so_the_amplitude_is_the_square_root`.

**Harmonic balance.** A trained envelope encodes formant *positions*, not a
pitch-matched source spectrum. Sung above the pitch the voice was trained at,
the harmonics are sparser than the formant humps, so nearly every harmonic falls
in a valley and the fundamental collects the energy — the note sounds reedy and
thin. Measured on the demo voice: 7 % of the energy sat in the harmonics of a
high note, versus 60 % once compensated. Synthesis therefore lifts the band
between the fundamental and its 6th harmonic in proportion to how far the sung
pitch exceeds the take's median F0 (stored as `training_f0_hz` in the archive),
tapering off above that so the top octave never turns to hiss. Disable with
`harmonic_tilt_db_per_oct=0`.

**Loudness is modelled, not accidental.** The cepstral DC term swings by tens of
dB between vowel classes, so applying a raw envelope to a pulse train makes one
vowel silent and the next deafening. The vocoder treats the cepstrum as a
*shape* — median-anchored, dynamic-range clamped — and re-applies the level the
acoustic model actually predicts, `exp(c0)`. The voiced and aperiodic sources are
RMS-matched before cross-fading by BAP. `test_vocoder_preserves_vowel_loudness`
locks this in.

**Determinism.** All randomness is seeded (`--seed`), so the same take produces a
byte-identical voice and the same score the same audio.

---

## Troubleshooting

**"pyworld/pysptk could not be installed"** — you do not need them. The NumPy
backend is complete and is the default. `--backend auto` silently uses it.

**The rendered voice is quiet** — check `--gain-db`; the default is −3 dB with
peak normalisation to 0.95. Use `--gv 1.0` for maximum variance.

**Some words are sung oddly** — add a `[ARPAbet]` tag to that lyric, e.g.
`[R IH Z AH M]`. `nonet inspect` lists which phones your voice actually learned.

**"16 phones not heard in training"** — normal for a short take. Those phones use
the nearest-class decision-tree fallback. A longer, more varied recording (aim
for 1–2 minutes of sustained singing) reduces the list.

---

## Licence

NONET-TVS code is released under the MIT licence. The bundled CMU Pronouncing
Dictionary is distributed under its own permissive terms — see
`nonet/data/CMUDICT_LICENSE`.
