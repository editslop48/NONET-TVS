"""English lyrics -> ARPAbet, with ``[ARPAbet]`` bracket overrides.

The phonemiser tries, in order:

1. **Direct ARPAbet** if the syllable is bracketed: ``[K AE T]`` ->
   ``["K", "AE", "T"]``.  This is the escape hatch that lets a composer pin a
   pronunciation exactly, and it is detected *before* any dictionary lookup.
2. **CMU Pronouncing Dictionary** (bundled, 134 k entries) on the cleaned word.
   Alternate pronunciations ``(2)`` are kept as candidates; the first is used.
3. **Rule-based G2P fallback** for out-of-vocabulary words: letter-to-sound
   rules covering digraphs (``sh``, ``ch``, ``th``, ``ph``, ``oo``, ``ea`` ...),
   silent-e, final-y, doubled consonants, and a vowel-follows-consonant rule.
   Crude compared with a statistical G2P, but deterministic and good enough to
   keep synthesis running for a name or a nonsense syllable.

The dictionary ships inside the package (``nonet/data/cmudict.dict``) so the
engine has no runtime network or external-data dependency.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..phones import PHONE_TABLE, normalise_symbol

__all__ = [
    "PhoneBook",
    "parse_arpabet_override",
    "is_arpabet_override",
    "word_to_phones",
    "lyric_to_phones",
    "split_syllables",
]

#: All legal ARPAbet tokens (uppercase, no stress) plus the pauses.
_ARPABET = set(PHONE_TABLE.keys())


def is_arpabet_override(text: str) -> bool:
    """True if the lyric fragment looks like an explicit ``[..]`` phone list."""
    t = text.strip()
    return t.startswith("[") and t.endswith("]") and len(t) > 2


def parse_arpabet_override(text: str) -> List[str]:
    """Parse ``"[K AE T]"`` (or ``"K AE T"``) into ``["K", "AE", "T"]``.

    Stress digits are stripped and unknown tokens are passed through: the
    caller's :func:`nonet.phones.phone_proto` handles unseen symbols with a
    deterministic nearest-class fallback, so a typo degrades gracefully instead
    of crashing the render.
    """
    inner = text.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    # accept comma/space/hyphen separators so "[AH-R-P]" also works
    tokens = [t for t in re.split(r"[\s,\-]+", inner) if t]
    out: List[str] = []
    for tok in tokens:
        sym = normalise_symbol(tok)
        if sym in _ARPABET:
            out.append(sym)
        else:
            # keep it; phone_proto resolves unknown symbols deterministically
            out.append(sym)
    return out


# ---------------------------------------------------------------------------
# CMU dictionary
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_cmudict() -> Dict[str, List[List[str]]]:
    """Load the bundled CMU dictionary into ``{word: [pron, ...]}``."""
    candidates = [
        Path(__file__).resolve().parent.parent / "data" / "cmudict.dict",
    ]
    for path in candidates:
        if path.exists():
            return _parse_cmudict(path)
    return {}


def _parse_cmudict(path: Path) -> Dict[str, List[List[str]]]:
    d: Dict[str, List[List[str]]] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(";;;"):
                continue
            # strip trailing comments such as "# place, danish"
            if "#" in line:
                line = line.split("#", 1)[0].strip()
            parts = line.split()
            if len(parts) < 2:
                continue
            word = parts[0].lower()
            phones = [normalise_symbol(p) for p in parts[1:]]
            d.setdefault(word, []).append(phones)
    return d


class PhoneBook:
    """Lyric -> phone conversion with dictionary and rule fallbacks."""

    def __init__(self, use_dictionary: bool = True) -> None:
        self._dict: Dict[str, List[List[str]]] = _load_cmudict() if use_dictionary else {}

    def lookup(self, word: str) -> Optional[List[str]]:
        """Dictionary pronunciation of ``word`` (first variant), or None."""
        key = _clean_word(word)
        if not key:
            return None
        entries = self._dict.get(key)
        if entries:
            return list(entries[0])
        # try simple morphological variants: plural, -ed, -ing
        for suffix, repl in (("s", ""), ("es", ""), ("ed", ""), ("ing", ""),
                             ("'s", ""), ("n't", "not")):
            if key.endswith(suffix) and len(key) > len(suffix) + 1:
                stem = key[: -len(suffix)] + repl
                entries = self._dict.get(stem)
                if entries:
                    phones = list(entries[0])
                    phones += _suffix_phones(suffix)
                    return phones
        return None

    def word_to_phones(self, word: str) -> List[str]:
        """ARPAbet phones for one word (never empty unless the word is)."""
        w = word.strip()
        if not w:
            return []
        if is_arpabet_override(w):
            return parse_arpabet_override(w)
        dict_pron = self.lookup(w)
        if dict_pron:
            return dict_pron
        return rule_based_g2p(_clean_word(w))

    def lyric_to_phones(self, lyric: str) -> List[Tuple[str, int]]:
        """Phones for a lyric (possibly several words) with per-phone stress.

        Returns a list of ``(phone, stress)`` where stress is the CMU digit
        (0/1/2) for vowels and 0 for consonants.
        """
        text = lyric.strip()
        if not text:
            return []
        if is_arpabet_override(text):
            return [(p, 1) for p in parse_arpabet_override(text)]
        out: List[Tuple[str, int]] = []
        for word in re.split(r"\s+", text):
            raw = self._raw_pron(word)
            for tok in raw:
                phone, stress = _split_stress(tok)
                out.append((phone, stress))
        return out

    def _raw_pron(self, word: str) -> List[str]:
        """Pronunciation preserving stress digits when available."""
        key = _clean_word(word)
        entries = self._dict.get(key)
        if entries:
            return list(entries[0])
        # fall back to variant stripping, then rules with default stress
        phones = self.lookup(word)
        return phones if phones else rule_based_g2p(key)


def word_to_phones(word: str) -> List[str]:
    """Module-level convenience using a cached :class:`PhoneBook`."""
    return _default_book().word_to_phones(word)


def lyric_to_phones(lyric: str) -> List[Tuple[str, int]]:
    return _default_book().lyric_to_phones(lyric)


@lru_cache(maxsize=1)
def _default_book() -> PhoneBook:
    return PhoneBook()


def _clean_word(word: str) -> str:
    w = word.lower().strip()
    w = re.sub(r"[^a-z'\-]", "", w)
    return w


def _split_stress(tok: str) -> Tuple[str, int]:
    tok = tok.strip()
    if not tok:
        return "", 0
    if tok[-1].isdigit():
        return normalise_symbol(tok), int(tok[-1])
    return normalise_symbol(tok), 0


def _suffix_phones(suffix: str) -> List[str]:
    return {
        "s": ["Z"], "es": ["IH", "Z"], "ed": ["D"], "ing": ["IH", "NG"],
        "'s": ["Z"], "n't": ["T"],
    }.get(suffix, [])


# ---------------------------------------------------------------------------
# Rule-based letter-to-sound fallback
# ---------------------------------------------------------------------------

_VOWELS = "aeiouy"

#: Ordered digraph/trigraph rules (longest first when matching).
_DIGRAPHS: Sequence[Tuple[str, List[str]]] = (
    ("ough", ["AO"]),
    ("augh", ["AO"]),
    ("tion", ["SH", "AH", "N"]),
    ("sion", ["ZH", "AH", "N"]),
    ("tch", ["CH"]),
    ("dge", ["JH"]),
    ("sch", ["S", "K"]),
    ("ph", ["F"]),
    ("sh", ["SH"]),
    ("ch", ["CH"]),
    ("th", ["TH"]),
    ("wh", ["W"]),
    ("ck", ["K"]),
    ("ng", ["NG"]),
    ("qu", ["K", "W"]),
    ("oo", ["UW"]),
    ("ee", ["IY"]),
    ("ea", ["IY"]),
    ("ai", ["EY"]),
    ("ay", ["EY"]),
    ("oa", ["OW"]),
    ("ow", ["AW"]),
    ("ou", ["AW"]),
    ("oi", ["OY"]),
    ("oy", ["OY"]),
    ("au", ["AO"]),
    ("aw", ["AO"]),
    ("ie", ["IY"]),
    ("ei", ["EY"]),
    ("ue", ["UW"]),
    ("ui", ["UW"]),
    ("ar", ["AA", "R"]),
    ("or", ["AO", "R"]),
    ("er", ["ER"]),
    ("ir", ["ER"]),
    ("ur", ["ER"]),
)

_SINGLE: Dict[str, List[str]] = {
    "a": ["AE"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH"],
    "f": ["F"], "g": ["G"], "h": ["HH"], "i": ["IH"], "j": ["JH"],
    "k": ["K"], "l": ["L"], "m": ["M"], "n": ["N"], "o": ["AA"],
    "p": ["P"], "q": ["K"], "r": ["R"], "s": ["S"], "t": ["T"],
    "u": ["AH"], "v": ["V"], "w": ["W"], "x": ["K", "S"], "y": ["IY"],
    "z": ["Z"],
}


def rule_based_g2p(word: str) -> List[str]:
    """Deterministic letter-to-sound fallback for out-of-vocabulary words."""
    w = _clean_word(word)
    if not w:
        return []
    phones: List[str] = []
    i = 0
    n = len(w)
    while i < n:
        matched = False
        for digraph, ph in _DIGRAPHS:
            if w.startswith(digraph, i):
                phones.extend(ph)
                i += len(digraph)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        # silent final e after a consonant (hope, time)
        if ch == "e" and i == n - 1 and n > 2 and w[i - 1] not in _VOWELS:
            i += 1
            continue
        # soft c / g before e, i, y
        if ch == "c" and i + 1 < n and w[i + 1] in "eiy":
            phones.append("S")
            i += 1
            continue
        if ch == "g" and i + 1 < n and w[i + 1] in "eiy":
            phones.append("JH")
            i += 1
            continue
        # doubled consonant -> single
        if i + 1 < n and ch == w[i + 1] and ch not in _VOWELS:
            phones.extend(_SINGLE.get(ch, ["AH"]))
            i += 2
            continue
        # final y after a consonant -> IY handled by _SINGLE; keep simple
        phones.extend(_SINGLE.get(ch, ["AH"]))
        i += 1
    # collapse adjacent duplicate consonants (k-k, t-t)
    out: List[str] = []
    for p in phones:
        if out and out[-1] == p and p not in ("AA", "AE", "AH", "AO", "EH",
                                               "IH", "IY", "OW", "UH", "UW"):
            continue
        out.append(p)
    return out


def split_syllables(phones: Sequence[str]) -> List[List[str]]:
    """Roughly split a phone sequence into syllables (maximal onset principle).

    A new syllable starts at the last consonant cluster before a vowel.  Used
    to distribute phones over notes when a single lyric spans several notes.
    """
    syllables: List[List[str]] = []
    vowel_ids = set()
    for i, p in enumerate(phones):
        if p in ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
                 "IH", "IY", "OW", "OY", "UH", "UW"):
            vowel_ids.add(i)
    if not vowel_ids:
        return [list(phones)] if phones else []
    nucleus_positions = sorted(vowel_ids)
    boundaries: List[int] = [0]
    for k in range(1, len(nucleus_positions)):
        prev, cur = nucleus_positions[k - 1], nucleus_positions[k]
        # place the boundary just before the maximal onset of the new nucleus
        cut = cur
        j = cur - 1
        while j > prev and phones[j] not in _VOWEL_SET:
            cut = j
            j -= 1
        boundaries.append(cut)
    boundaries.append(len(phones))
    for k in range(len(boundaries) - 1):
        seg = list(phones[boundaries[k]: boundaries[k + 1]])
        if seg:
            syllables.append(seg)
    return syllables


_VOWEL_SET = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
              "IH", "IY", "OW", "OY", "UH", "UW"}
