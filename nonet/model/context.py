"""Quinphone context labelling (linguistic + musical features).

HTS labels each phone with a *full context* from which the decision-tree
questions are derived.  NONET's context vector contains:

* the ±2 phone quinphone window, in both raw-phone and phonetic-class form;
* rhythm: note index, note length, position inside the note;
* pitch: absolute pitch class, interval to the previous/next note, direction;
* phrase structure: distance to phrase start/end, legato (tied/slurred) flags;
* prosody: syllable stress.

The same function is used at training time (attaching context to discovered
phones) and at synthesis time (attaching context to notes), which is what keeps
tree traversal consistent between the two.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from ..phones import (
    AFFRICATES,
    BACK_CONSONANTS,
    CONSONANTS,
    DIPHTHONGS,
    FRICATIVES,
    FRONT_CONSONANTS,
    GLIDES,
    LIQUIDS,
    NASALS,
    PAUSES,
    ROUND_VOWELS,
    STOPS,
    UNVOICED_CONSONANTS,
    VOICED_CONSONANTS,
    VOWEL_BACKNESS,
    VOWEL_HEIGHT,
    VOWELS,
    normalise_symbol,
)
from ..types import LabeledPhone, MusicalContext, PhoneSegment

__all__ = [
    "class_of",
    "pitch_class",
    "interval_class",
    "build_labelled_phones",
    "context_dict_for_phone",
    "add_class_features",
]


def class_of(phone: str) -> str:
    """Map a phone to the *class name* used by :class:`Question` values.

    The default question set stores class names such as ``"vowel"`` in its
    ``values`` sets, so contexts must expose class membership under the same
    names.  We therefore return the most specific class the phone belongs to,
    and :func:`add_class_features` adds *all* matching class names.
    """
    p = normalise_symbol(phone)
    if p in PAUSES:
        return "pause"
    if p in VOWELS:
        return "vowel"
    if p in NASALS:
        return "nasal"
    if p in LIQUIDS:
        return "liquid"
    if p in GLIDES:
        return "glide"
    if p in STOPS:
        return "stop"
    if p in AFFRICATES:
        return "affricate"
    if p in FRICATIVES:
        return "fricative"
    return "consonant"


def phone_classes(phone: str) -> set:
    """All class names that apply to ``phone`` (multi-membership)."""
    p = normalise_symbol(phone)
    out = {class_of(p)}
    if p in VOWELS:
        out.add("sonorant")
        if p in DIPHTHONGS:
            out.add("diphthong")
        else:
            out.add("monophthong")
        for name, members in VOWEL_HEIGHT.items():
            if p in members:
                out.add("high_vowel" if name == "high" else
                        "low_vowel" if name == "low" else "mid_vowel")
        for name, members in VOWEL_BACKNESS.items():
            if p in members:
                out.add(name if name != "central" else "central")
        if p in ROUND_VOWELS:
            out.add("rounded")
    elif p in CONSONANTS:
        out.add("consonant")
        if p in VOICED_CONSONANTS:
            out.add("voiced_consonant")
        if p in UNVOICED_CONSONANTS:
            out.add("unvoiced_consonant")
        if p in NASALS or p in LIQUIDS or p in GLIDES:
            out.add("sonorant")
        if p in STOPS or p in AFFRICATES or p in FRICATIVES:
            out.add("obstruent")
        if p in FRONT_CONSONANTS:
            out.add("front")
        if p in BACK_CONSONANTS:
            out.add("back")
        if p in ("P", "B", "M", "F", "V", "W"):
            out.add("labial")
        if p in ("T", "D", "S", "Z", "N", "L", "TH", "DH"):
            out.add("coronal")
        if p in ("K", "G", "NG", "Y"):
            out.add("dorsal")
    return out


def pitch_class(midi: float, low: float = 55.0, high: float = 76.0) -> str:
    """Coarse register class: ``low`` / ``mid`` / ``high``."""
    if midi < low:
        return "low"
    if midi > high:
        return "high"
    return "mid"


def semitone_interval(a: float, b: float) -> float:
    return float(b) - float(a)


def interval_class(prev: Optional[float], cur: float, leap: float = 4.0) -> str:
    """Direction & size of the melodic interval into ``cur``."""
    if prev is None:
        return "same"
    d = semitone_interval(prev, cur)
    if d > leap:
        return "leap_up"
    if d < -leap:
        return "leap_down"
    if d > 0.25:
        return "up"
    if d < -0.25:
        return "down"
    return "same"


def note_length_class(note_frames: int, frame_period: float = 5.0) -> str:
    ms = note_frames * frame_period
    if ms < 200.0:
        return "short"
    if ms > 600.0:
        return "long"
    return "medium"


def context_dict_for_phone(
    phones: Sequence[str],
    index: int,
    musical: Sequence[MusicalContext],
    phrase_len: int,
    phrase_pos_frame_of: Optional[Sequence[int]] = None,
    phrase_total_frames: Optional[int] = None,
) -> Dict[str, object]:
    """Build the full context dictionary for one phone in a phrase.

    Parameters
    ----------
    phones:
        Ordered phone list of the phrase.
    index:
        Position of the phone whose context is wanted.
    musical:
        Per-phone :class:`MusicalContext` (same length as ``phones``).
    phrase_len:
        Number of phones in the phrase.
    phrase_pos_frame_of:
        Optional per-phone onset frame (for ``phrase_pos``).
    phrase_total_frames:
        Optional phrase length in frames.
    """
    n = len(phones)
    prev2 = phones[index - 2] if index >= 2 else "pau"
    prev1 = phones[index - 1] if index >= 1 else "pau"
    cur = phones[index]
    next1 = phones[index + 1] if index + 1 < n else "pau"
    next2 = phones[index + 2] if index + 2 < n else "pau"
    window = {"prev2": prev2, "prev1": prev1, "cur": cur,
              "next1": next1, "next2": next2}

    ctx: Dict[str, object] = {}
    for pos, ph in window.items():
        ctx[f"{pos}_phone"] = normalise_symbol(ph)
        ctx[f"{pos}_class"] = phone_classes(ph)
        ctx[f"{pos}_raw"] = normalise_symbol(ph)

    m = musical[index]
    prev_midi = m.prev_midi
    ctx.update({
        "pitch_class": pitch_class(m.midi_pitch),
        "interval_class": interval_class(prev_midi, m.midi_pitch),
        "note_position": "initial" if m.is_attack else (
            "final" if index + 1 >= n else "medial"),
        "note_length": note_length_class(m.note_length),
        "stress": int(m.stress),
        "legato": bool(m.is_legato),
        "note_index": int(index),
        "phone_index": int(index),
        "num_phones": int(phrase_len),
        "phrase_len": int(phrase_len),
    })
    # phrase-relative position: first/last two phones get start/end tags
    if index <= 1:
        ctx["phrase_pos"] = "start"
    elif index >= n - 2:
        ctx["phrase_pos"] = "end"
    else:
        ctx["phrase_pos"] = "mid"
    if phrase_pos_frame_of is not None and phrase_total_frames:
        ctx["frame_ratio_in_phrase"] = float(
            phrase_pos_frame_of[index] / max(phrase_total_frames, 1)
        )
    return ctx


def build_contexts(
    phones: Sequence[str],
    musical: Sequence[MusicalContext],
) -> List[Dict[str, object]]:
    """Context dict for every phone in a phrase."""
    return [
        context_dict_for_phone(phones, i, musical, len(phones))
        for i in range(len(phones))
    ]


def build_labelled_phones(
    segments: Sequence[PhoneSegment],
    musical: Optional[Sequence[MusicalContext]] = None,
    phrase_index: int = 0,
) -> List[LabeledPhone]:
    """Convert a phrase's segments into ``LabeledPhone`` objects with context."""
    phones = [s.label for s in segments]
    n = len(segments)
    if musical is None:
        musical = [MusicalContext() for _ in range(n)]
    out: List[LabeledPhone] = []
    for i, seg in enumerate(segments):
        ctx = context_dict_for_phone(phones, i, musical, n)
        out.append(
            LabeledPhone(
                label=normalise_symbol(seg.label),
                prev2=str(ctx.get("prev2_phone", "pau")),
                prev1=str(ctx.get("prev1_phone", "pau")),
                next1=str(ctx.get("next1_phone", "pau")),
                next2=str(ctx.get("next2_phone", "pau")),
                context=musical[i],
                start_frame=seg.start_frame,
                end_frame=seg.end_frame,
                phrase_index=phrase_index,
                segment_index=i,
            )
        )
    return out


def add_class_features(ctx: Dict[str, object]) -> Dict[str, object]:
    """Ensure all ``*_class`` entries are sets of class names (in-place copy)."""
    out = dict(ctx)
    for pos in ("prev2", "prev1", "cur", "next1", "next2"):
        key = f"{pos}_class"
        val = out.get(key)
        if isinstance(val, str):
            out[key] = phone_classes(val)
    return out
