"""MusicXML / MXL parser: notes, rests, ties, tempo, lyrics, ARPAbet tags.

Uses only :mod:`xml.etree.ElementTree` from the standard library, so parsing
works with no optional dependency.  ``music21`` is *not* required (it is listed
as an optional extra for users who want its wider repertoire support, but this
parser is the production path).

Supported score features
------------------------
* ``part`` -> ``measure`` -> ``note`` structure, chords (``<chord/>``),
  rests, grace notes (skipped), and voices (all voices are merged in time
  order, which is what a monophonic vocal line needs).
* Durations expressed as ``<duration>`` with the current ``<divisions>``, plus
  dotted and tuplet-adjusted values.
* ``<tie>`` and ``<tied>`` elements, including tie chains that span measures.
* Tempo from ``<sound tempo>``, ``<metronome>`` and ``<direction>`` words
  (``"Allegro"`` etc. map through a small Italian dictionary).
* Time signature changes (used to convert beats to seconds).
* Lyrics: ``<lyric><text>`` with syllable hyphens/extenders, plus explicit
  ``[ARPAbet]`` bracket tags which bypass the dictionary entirely.
* Key signature (informational; the synthetic singer's register is relative).

Output is a list of :class:`~nonet.types.NoteEvent` with *beat*-based timing;
the synthesiser converts beats to frames using the tempo map.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

from ..types import NoteEvent, ScoreError

__all__ = [
    "TempoEvent",
    "Score",
    "parse_musicxml",
    "parse_mxl",
    "load_score",
    "build_demo_score",
    "build_score_from_notes",
]

#: Semitone offset of each <step> above C.
_STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

#: A tiny Italian tempo-word dictionary (BPM at quarter = 1 beat).
_TEMPO_WORDS: Dict[str, float] = {
    "grave": 40, "largo": 50, "lento": 55, "adagio": 66, "andante": 80,
    "moderato": 100, "allegretto": 112, "allegro": 132, "vivace": 152,
    "presto": 176, "prestissimo": 200,
}

_TIE_TYPES = {"tie", "tied", "slur"}


@dataclass
class TempoEvent:
    """A tempo marking at a given beat position."""

    beat: float
    bpm: float

    def to_dict(self) -> Dict[str, float]:
        return {"beat": float(self.beat), "bpm": float(self.bpm)}


@dataclass
class TimeSignature:
    beat: float
    numerator: int
    denominator: int


@dataclass
class Score:
    """A parsed monophonic vocal score."""

    notes: List[NoteEvent] = field(default_factory=list)
    tempos: List[TempoEvent] = field(default_factory=lambda: [TempoEvent(0.0, 120.0)])
    time_signatures: List[TimeSignature] = field(default_factory=list)
    title: str = ""
    key_fifths: int = 0
    #: Highest/lowest MIDI pitch in the score (informational).
    min_pitch: float = 0.0
    max_pitch: float = 0.0

    @property
    def total_beats(self) -> float:
        if not self.notes:
            return 0.0
        return max(n.start_beat + n.duration_beats for n in self.notes)

    def bpm_at(self, beat: float) -> float:
        """Tempo active at a given beat (step-wise tempo map)."""
        bpm = self.tempos[0].bpm if self.tempos else 120.0
        for ev in sorted(self.tempos, key=lambda t: t.beat):
            if ev.beat <= beat + 1e-9:
                bpm = ev.bpm
            else:
                break
        return bpm

    def beat_to_seconds(self, beat: float) -> float:
        """Integrate the tempo map from 0 to ``beat``.

        Tempo is piecewise constant between markers; each segment integrates
        analytically, so no quantisation error builds up over a long piece.
        """
        events = sorted(self.tempos, key=lambda t: t.beat)
        if not events:
            return beat * 60.0 / 120.0
        total = 0.0
        for i, ev in enumerate(events):
            start = ev.beat
            end = events[i + 1].beat if i + 1 < len(events) else float("inf")
            if beat <= start:
                break
            seg_end = min(beat, end)
            total += (seg_end - start) * 60.0 / max(ev.bpm, 1e-6)
        return total

    def seconds_to_beat(self, seconds: float, resolution: float = 0.01) -> float:
        """Invert :meth:`beat_to_seconds` by bisection (monotone mapping)."""
        if seconds <= 0:
            return 0.0
        lo, hi = 0.0, self.total_beats + 100.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.beat_to_seconds(mid) < seconds:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def load_score(path: str | Path) -> Score:
    """Parse a ``.musicxml``, ``.xml`` or compressed ``.mxl`` file."""
    p = Path(path)
    if not p.exists():
        raise ScoreError(f"score file not found: {p}")
    if p.suffix.lower() == ".mxl":
        return parse_mxl(p)
    return parse_musicxml(p.read_bytes())


def parse_mxl(path: str | Path) -> Score:
    """Parse a compressed MusicXML ``.mxl`` archive."""
    with zipfile.ZipFile(path) as zf:
        # The root file is declared in META-INF/container.xml; fall back to
        # the first .xml/.musicxml member if that is missing.
        target: Optional[str] = None
        try:
            container = ET.fromstring(zf.read("META-INF/container.xml"))
            for el in container.iter():
                if el.tag.endswith("rootfile"):
                    target = el.attrib.get("full-path")
                    break
        except (KeyError, ET.ParseError):
            target = None
        if target is None:
            for name in zf.namelist():
                if name.lower().endswith((".xml", ".musicxml")):
                    target = name
                    break
        if target is None:
            raise ScoreError(f"no MusicXML document inside {path}")
        return parse_musicxml(zf.read(target))


def parse_musicxml(data: bytes | str) -> Score:
    """Parse MusicXML from bytes or a string."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ScoreError(f"malformed MusicXML: {exc}") from exc

    score = Score()
    _read_title(root, score)

    # Choose the first part (vocal line).  Multi-part scores sing part 1.
    part = _first(root, "part")
    if part is None:
        raise ScoreError("MusicXML contains no <part>")

    divisions = 1.0
    current_beat = 0.0
    notes: List[NoteEvent] = []
    max_beat = 0.0

    for measure in _children(part, "measure"):
        # ---- attributes ---------------------------------------------------
        for attr in _children(measure, "attributes"):
            div = _text(attr, "divisions")
            if div is not None:
                try:
                    divisions = max(float(div), 1e-6)
                except ValueError:
                    pass
            ts_num = _text(attr, "time/numerator")
            ts_den = _text(attr, "time/denominator")
            if ts_num is not None and ts_den is not None:
                score.time_signatures.append(
                    TimeSignature(current_beat, int(ts_num), int(ts_den))
                )
            key = _text(attr, "key/fifths")
            if key is not None:
                try:
                    score.key_fifths = int(key)
                except ValueError:
                    pass

        # ---- tempo / direction -------------------------------------------
        for direction in _children(measure, "direction"):
            bpm = _parse_tempo(direction)
            if bpm is not None:
                beat = current_beat
                off = _text(direction, "offset")
                if off is not None:
                    beat = current_beat + float(off) / divisions
                score.tempos.append(TempoEvent(beat, bpm))
        for sound in measure.iter():
            if sound.tag.endswith("sound") and "tempo" in sound.attrib:
                try:
                    score.tempos.append(TempoEvent(current_beat, float(sound.attrib["tempo"])))
                except ValueError:
                    pass

        # ---- notes ---------------------------------------------------------
        # ``beat_in_measure`` advances note by note; ``current_beat`` is the
        # onset of the measure.  Chords do not advance the clock.
        beat_in_measure = 0.0
        for note in _children(measure, "note"):
            dur_text = _text(note, "duration")
            try:
                duration_units = float(dur_text) if dur_text is not None else 0.0
            except ValueError:
                duration_units = 0.0
            duration_beats = duration_units / divisions
            is_grace = _first(note, "grace") is not None
            is_chord = _first(note, "chord") is not None
            if is_grace:
                continue

            if is_chord:
                # chord members share the onset of the previous note
                start_beat = current_beat + max(0.0, beat_in_measure - duration_beats)
            else:
                start_beat = current_beat + beat_in_measure
            is_rest = _first(note, "rest") is not None
            pitch = _parse_pitch(note)
            tie_start, tie_stop = _parse_ties(note)

            # handle tie continuations: merge into the previous note
            merged = False
            if (not is_rest and tie_stop and notes):
                prev = notes[-1]
                if abs((prev.start_beat + prev.duration_beats) - start_beat) < 1e-6:
                    prev.duration_beats += duration_beats
                    prev.is_tie_start = tie_start
                    merged = True
            if not merged:
                lyric, syl = _parse_lyric(note)
                ev = NoteEvent(
                    midi_pitch=pitch if pitch is not None else 60.0,
                    duration_beats=duration_beats,
                    start_beat=start_beat,
                    lyric=lyric,
                    is_tie_start=tie_start,
                    is_rest=is_rest,
                )
                notes.append(ev)
            if not is_chord:
                beat_in_measure += duration_beats

        # ---- advance the clock by the measure's actual length ---------------
        # Use the time signature when the written notes under-fill the bar
        # (common when a pickup or a rest is implied); otherwise trust notes.
        measure_length = beat_in_measure
        if score.time_signatures:
            ts = score.time_signatures[-1]
            bar_len = ts.numerator * (4.0 / ts.denominator)
            if bar_len > 0 and measure_length < bar_len - 1e-6:
                measure_length = bar_len
        current_beat += measure_length
        max_beat = max(max_beat, current_beat)

    score.notes = notes
    # ensure a single tempo at 0 exists and is sorted/deduped
    score.tempos = _dedupe_tempos(score.tempos)
    if notes:
        pitches = [n.midi_pitch for n in notes if not n.is_rest]
        score.min_pitch = min(pitches) if pitches else 0.0
        score.max_pitch = max(pitches) if pitches else 0.0
    return score


# ---------------------------------------------------------------------------
# Element helpers (namespace-agnostic)
# ---------------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _children(el: ET.Element, name: str) -> List[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def _first(el: ET.Element, name: str) -> Optional[ET.Element]:
    for c in el:
        if _local(c.tag) == name:
            return c
    # support paths such as "time/numerator"
    if "/" in name:
        cur: Optional[ET.Element] = el
        for part in name.split("/"):
            if cur is None:
                return None
            cur = _first(cur, part)
        return cur
    return None


def _text(el: ET.Element, name: str) -> Optional[str]:
    child = _first(el, name)
    if child is None:
        return None
    return (child.text or "").strip() or None


def _parse_pitch(note: ET.Element) -> Optional[float]:
    pitch = _first(note, "pitch")
    if pitch is None:
        return None
    step = _text(pitch, "step")
    octave = _text(pitch, "octave")
    if step is None or octave is None:
        return None
    alter = _text(pitch, "alter")
    semis = _STEP_SEMITONES.get(step.upper(), 0)
    midi = (int(octave) + 1) * 12 + semis
    if alter is not None:
        try:
            midi += float(alter)
        except ValueError:
            pass
    return float(midi)


def _parse_ties(note: ET.Element) -> Tuple[bool, bool]:
    start = stop = False
    for el in note:
        name = _local(el.tag)
        if name in _TIE_TYPES:
            t = el.attrib.get("type", "")
            if t == "start":
                start = True
            elif t == "stop":
                stop = True
        if name == "notations":
            for sub in el:
                if _local(sub.tag) in _TIE_TYPES:
                    t = sub.attrib.get("type", "")
                    if t == "start":
                        start = True
                    elif t == "stop":
                        stop = True
    return start, stop


def _parse_lyric(note: ET.Element) -> Tuple[str, str]:
    for lyric in _children(note, "lyric"):
        texts = []
        syl = ""
        for sub in lyric:
            name = _local(sub.tag)
            if name == "text" and sub.text:
                texts.append(sub.text.strip())
            elif name == "syllabic" and sub.text:
                syl = sub.text.strip()
        text = " ".join(t for t in texts if t)
        if text:
            return text, syl
    return "", ""


def _parse_tempo(direction: ET.Element) -> Optional[float]:
    # <sound tempo="120"/>
    for el in direction.iter():
        if _local(el.tag) == "sound" and "tempo" in el.attrib:
            try:
                return float(el.attrib["tempo"])
            except ValueError:
                pass
    # <metronome><per-minute>120</per-minute>
    metronome = next((e for e in direction.iter() if _local(e.tag) == "metronome"), None)
    if metronome is not None:
        per_min = _text(metronome, "per-minute")
        if per_min:
            try:
                return float(per_min)
            except ValueError:
                pass
    # <words>Allegro</words>
    for el in direction.iter():
        if _local(el.tag) == "words" and el.text:
            for word, bpm in _TEMPO_WORDS.items():
                if word in el.text.lower():
                    return bpm
    return None


def _dedupe_tempos(tempos: List[TempoEvent]) -> List[TempoEvent]:
    by_beat: Dict[float, TempoEvent] = {}
    for ev in tempos:
        key = round(ev.beat, 6)
        by_beat[key] = ev
    if 0.0 not in by_beat:
        by_beat[0.0] = TempoEvent(0.0, 120.0)
    return [by_beat[k] for k in sorted(by_beat)]


def _read_title(root: ET.Element, score: Score) -> None:
    for el in root.iter():
        if _local(el.tag) == "movement-title" and el.text:
            score.title = el.text.strip()
            return
    work = next((e for e in root.iter() if _local(e.tag) == "work"), None)
    if work is not None:
        t = _text(work, "work-title")
        if t:
            score.title = t


# ---------------------------------------------------------------------------
# Built-in demo score
# ---------------------------------------------------------------------------

DEMO_SCORE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>NONET Demo - Twinkle</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="104"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>Twin</text></lyric></note>
      <note><pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>kle</text></lyric></note>
      <note><pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>twin</text></lyric></note>
      <note><pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>kle</text></lyric></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>lit</text></lyric></note>
      <note><pitch><step>A</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>tle</text></lyric></note>
      <note><pitch><step>G</step><octave>4</octave></pitch>
        <duration>8</duration><type>half</type>
        <lyric><syllabic>single</syllabic><text>star</text></lyric></note>
    </measure>
    <measure number="3">
      <note><pitch><step>F</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>[F AA R]</text></lyric></note>
      <note><pitch><step>F</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>[AW EY]</text></lyric></note>
      <note><pitch><step>E</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>[HH AY]</text></lyric></note>
      <note><pitch><step>E</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>[AH B AH V]</text></lyric></note>
    </measure>
    <measure number="4">
      <note><pitch><step>D</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>[DH AH]</text></lyric></note>
      <note><pitch><step>D</step><octave>4</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <lyric><syllabic>single</syllabic><text>[W ER L D]</text></lyric></note>
      <note><rest/><duration>8</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>
"""


def build_demo_score() -> Score:
    """Parse and return the bundled demo score."""
    return parse_musicxml(DEMO_SCORE)


def build_demo_musicxml() -> str:
    """Return the bundled demo score as a MusicXML string."""
    return DEMO_SCORE


def render_musicxml(notes: Sequence[Tuple[str, int, float]], tempo_bpm: float = 100.0) -> str:
    """Build a minimal, valid MusicXML document from a note list.

    Parameters
    ----------
    notes:
        ``(lyric, midi_pitch, duration_beats)`` triples.  ``midi_pitch`` of
        ``-1`` marks a rest.  The lyric may be a word, an ARPAbet bracket tag
        such as ``"[AA B AE T]"``, or an empty string for a hummed note.
    tempo_bpm:
        Quarter-note tempo written into the first measure.

    Returns
    -------
    str
        A complete ``score-partwise`` MusicXML document.  This is the tiny
        generator used by the tests and the :mod:`nonet.demo` helpers; the
        production path always parses a real score.
    """
    divisions = 4  # 16th-note resolution
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<score-partwise version=\"3.1\">",
        "  <part-list>",
        '    <score-part id="P1"><part-name>Voice</part-name></score-part>',
        "  </part-list>",
        '  <part id="P1">',
        '    <measure number="1">',
        "      <attributes>",
        "        <divisions>%d</divisions>" % divisions,
        "        <key><fifths>0</fifths></key>",
        "        <time><beats>4</beats><beat-type>4</beat-type></time>",
        "        <clef><sign>G</sign><line>2</line></clef>",
        "      </attributes>",
        "      <direction placement=\"above\"><direction-type>"
        "<metronome><beat-unit>quarter</beat-unit>"
        "<per-minute>%d</per-minute></metronome></direction-type>"
        "<sound tempo=\"%g\"/></direction>" % (int(round(tempo_bpm)), tempo_bpm),
    ]
    for lyric, midi, beats in notes:
        duration = max(int(round(float(beats) * divisions)), 1)
        if midi is None or midi < 0:
            lines.append(
                "      <note><rest/><duration>%d</duration>"
                "<voice>1</voice><type>quarter</type></note>" % duration
            )
            continue
        step, alter, octave = _midi_to_step(midi)
        lines.append("      <note>")
        pitch = "<pitch><step>%s</step>" % step
        if alter:
            pitch += "<alter>%d</alter>" % alter
        pitch += "<octave>%d</octave></pitch>" % octave
        lines.append("        " + pitch)
        lines.append("        <duration>%d</duration>" % duration)
        lines.append("        <voice>1</voice><type>quarter</type>")
        if lyric:
            lines.append(
                '        <lyric number="1"><syllabic>single</syllabic>'
                "<text>%s</text></lyric>" % lyric
            )
        lines.append("      </note>")
    lines += ["    </measure>", "  </part>", "</score-partwise>"]
    return "\n".join(lines)


def _midi_to_step(midi: int) -> Tuple[str, int, int]:
    """Convert a MIDI pitch number to ``(step, alter, octave)``."""
    pc = int(midi) % 12
    octave = int(midi) // 12 - 1
    table = {0: ("C", 0), 1: ("C", 1), 2: ("D", 0), 3: ("E", -1), 4: ("E", 0),
             5: ("F", 0), 6: ("F", 1), 7: ("G", 0), 8: ("A", -1), 9: ("A", 0),
             10: ("B", -1), 11: ("B", 0)}
    step, alter = table[pc]
    return step, alter, octave


def build_score_from_notes(
    notes: Sequence[Tuple[str, int, float]], tempo_bpm: float = 100.0
) -> Score:
    """Build an in-memory :class:`Score` from ``(lyric, midi, beats)`` triples.

    Convenience wrapper around :func:`render_musicxml` + :func:`parse_musicxml`,
    used by tests and by anyone who wants to synthesise a melody without writing
    a MusicXML file first.
    """
    return parse_musicxml(render_musicxml(notes, tempo_bpm=tempo_bpm))
