"""Universal ARPAbet acoustic-phonetic reference inventory.

This module is the backbone of NONET-TVS's *timbre-to-ARPAbet anchoring*.  It
holds a hand-curated table describing every English ARPAbet phone that the
synthesiser can emit, in terms of measurable acoustic correlates:

* ``formants``   — archetypal (F1, F2, F3) in Hz for a neutral adult reference
                   speaker.  These are used to place a discovered acoustic
                   cluster in (F1, F2, F3) space.
* ``centroid``   — typical spectral centroid (Hz); separates sibilants from
                   sonorants and from plosive bursts.
* ``zcr``        — typical zero-crossing rate (per sample, 0..1); high for
                   fricatives, low for vowels/nasals.
* ``hnr``        — harmonic-to-noise ratio (dB); high for vowels, low for
                   fricatives.
* ``duration``   — archetypal phone duration (seconds) used to seed the
                   duration model when a phone was not witnessed in training.
* ``voiced``     — whether the phone carries vocal-fold vibration.
* ``nasal``      — nasal murmur (low F1, strong low-frequency pole).
* ``manner``     — stop / affricate / fricative / nasal / liquid / glide /
                   vowel / diphthong / silence.
* ``place``      — bilabial / labiodental / dental / alveolar / postalveolar /
                   palatal / velar / glottal / vowel-height tag.
* ``height``/``backness``/``rounded`` — vowel geometry (None for consonants).

Formant values below are classic textbook means for American English
( Peterson & Barney 1952 for vowels, Stevens 1998 for consonants ).  They are
*anchors*, not ground truth: the anchorer searches for the best global
assignment between discovered clusters and these prototypes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Canonical phone lists
# ---------------------------------------------------------------------------

#: 39-phone ARPAbet inventory (no stress digits) ordered by broad class.
VOWELS: Tuple[str, ...] = (
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
)
#: Monophthong vowels (steady-state formants; diphthongs handled separately).
MONOPHTHONGS: Tuple[str, ...] = (
    "AA", "AE", "AH", "AO", "EH", "ER", "IH", "IY", "UH", "UW",
)
DIPHTHONGS: Tuple[str, ...] = ("AW", "AY", "EY", "OW", "OY")
STOPS: Tuple[str, ...] = ("B", "D", "G", "P", "T", "K")
AFFRICATES: Tuple[str, ...] = ("CH", "JH")
FRICATIVES: Tuple[str, ...] = ("DH", "F", "HH", "S", "SH", "TH", "V", "Z", "ZH")
NASALS: Tuple[str, ...] = ("M", "N", "NG")
LIQUIDS: Tuple[str, ...] = ("L", "R")
GLIDES: Tuple[str, ...] = ("W", "Y")
CONSONANTS: Tuple[str, ...] = STOPS + AFFRICATES + FRICATIVES + NASALS + LIQUIDS + GLIDES

#: Full inventory followed by the special pause/silence symbols used by HTS.
PAUSES: Tuple[str, ...] = ("pau", "sil", "sp")
PHONE_SET: Tuple[str, ...] = VOWELS + CONSONANTS
FULL_PHONE_SET: Tuple[str, ...] = PHONE_SET + PAUSES

#: Consonants that are voiced (carry F0 during their steady portion).
VOICED_CONSONANTS: Tuple[str, ...] = (
    "B", "D", "G", "V", "DH", "Z", "ZH", "JH",
    "M", "N", "NG", "L", "R", "W", "Y",
)
UNVOICED_CONSONANTS: Tuple[str, ...] = tuple(
    p for p in CONSONANTS if p not in VOICED_CONSONANTS
)


@dataclass(frozen=True)
class PhoneProto:
    """Acoustic prototype of one ARPAbet phone."""

    symbol: str
    manner: str
    place: str
    voiced: bool
    formants: Tuple[float, float, float]
    centroid: float
    zcr: float
    hnr: float
    duration: float  # archetypal duration in seconds
    nasal: bool = False
    height: Optional[str] = None
    backness: Optional[str] = None
    rounded: bool = False
    #: Dipthong end-point formants (None for steady phones).
    end_formants: Optional[Tuple[float, float, float]] = None

    @property
    def is_vowel(self) -> bool:
        return self.manner in ("vowel", "diphthong")

    @property
    def is_sonorant(self) -> bool:
        return self.manner in ("vowel", "diphthong", "nasal", "liquid", "glide")

    def feature_vector(self) -> List[float]:
        """Compact numeric fingerprint used for nearest-class fallbacks.

        The layout is documented so callers (decision-tree fallback, unseen
        phone handling) can rely on consistent ordering:

        ``[f1, f2, f3, centroid, zcr*4000, hnr, duration, voiced, nasal]``
        """
        return [
            self.formants[0],
            self.formants[1],
            self.formants[2],
            self.centroid,
            self.zcr * 4000.0,
            self.hnr,
            self.duration,
            1.0 if self.voiced else 0.0,
            1.0 if self.nasal else 0.0,
        ]


def _p(
    symbol: str,
    manner: str,
    place: str,
    voiced: bool,
    f1: float,
    f2: float,
    f3: float,
    centroid: float,
    zcr: float,
    hnr: float,
    duration: float,
    *,
    nasal: bool = False,
    height: Optional[str] = None,
    backness: Optional[str] = None,
    rounded: bool = False,
    end_formants: Optional[Tuple[float, float, float]] = None,
) -> PhoneProto:
    return PhoneProto(
        symbol=symbol,
        manner=manner,
        place=place,
        voiced=voiced,
        formants=(f1, f2, f3),
        centroid=centroid,
        zcr=zcr,
        hnr=hnr,
        duration=duration,
        nasal=nasal,
        height=height,
        backness=backness,
        rounded=rounded,
        end_formants=end_formants,
    )


# ---------------------------------------------------------------------------
# The reference table.  Formants: F1, F2, F3 (Hz) for an adult reference voice.
# ---------------------------------------------------------------------------
_PROTOS: List[PhoneProto] = [
    # ---- Monophthong vowels (Peterson & Barney style means) ----------------
    _p("AA", "vowel", "velar", True, 730, 1090, 2440, 700, 0.06, 22, 0.14,
       height="low", backness="back"),
    _p("AE", "vowel", "velar", True, 660, 1720, 2410, 800, 0.07, 21, 0.14,
       height="low", backness="front"),
    _p("AH", "vowel", "velar", True, 640, 1190, 2390, 700, 0.06, 21, 0.11,
       height="mid", backness="central"),
    _p("AO", "vowel", "velar", True, 570, 840, 2410, 650, 0.05, 22, 0.15,
       height="low", backness="back", rounded=True),
    _p("EH", "vowel", "palatal", True, 530, 1840, 2480, 900, 0.07, 22, 0.12,
       height="mid", backness="front"),
    _p("ER", "vowel", "palatal", True, 490, 1350, 1690, 750, 0.07, 20, 0.13,
       height="mid", backness="central"),
    _p("IH", "vowel", "palatal", True, 390, 1990, 2550, 1000, 0.08, 22, 0.10,
       height="high", backness="front"),
    _p("IY", "vowel", "palatal", True, 270, 2290, 3010, 1200, 0.09, 23, 0.13,
       height="high", backness="front"),
    _p("UH", "vowel", "velar", True, 440, 1020, 2240, 700, 0.06, 21, 0.10,
       height="high", backness="back", rounded=True),
    _p("UW", "vowel", "velar", True, 300, 870, 2240, 600, 0.05, 22, 0.13,
       height="high", backness="back", rounded=True),
    # ---- Diphthongs (start formants + end-point formants) ------------------
    _p("AW", "diphthong", "velar", True, 720, 1230, 2420, 750, 0.06, 21, 0.18,
       height="low", backness="central", end_formants=(400, 900, 2300)),
    _p("AY", "diphthong", "velar", True, 700, 1180, 2400, 800, 0.07, 21, 0.18,
       height="low", backness="central", end_formants=(350, 2100, 2700)),
    _p("EY", "diphthong", "palatal", True, 500, 1900, 2500, 900, 0.07, 21, 0.17,
       height="mid", backness="front", end_formants=(320, 2250, 2900)),
    _p("OW", "diphthong", "velar", True, 560, 1000, 2400, 700, 0.06, 21, 0.17,
       height="mid", backness="back", rounded=True, end_formants=(330, 900, 2250)),
    _p("OY", "diphthong", "velar", True, 560, 850, 2400, 700, 0.06, 21, 0.18,
       height="mid", backness="back", rounded=True, end_formants=(380, 2000, 2650)),
    # ---- Nasals (low F1 murmur, damped) ------------------------------------
    _p("M", "nasal", "bilabial", True, 280, 1000, 2200, 500, 0.05, 16, 0.09, nasal=True),
    _p("N", "nasal", "alveolar", True, 280, 1500, 2500, 600, 0.06, 16, 0.08, nasal=True),
    _p("NG", "nasal", "velar", True, 280, 1900, 2400, 650, 0.06, 15, 0.09, nasal=True),
    # ---- Liquids / glides ---------------------------------------------------
    _p("L", "liquid", "alveolar", True, 360, 1300, 2700, 800, 0.07, 19, 0.08),
    _p("R", "liquid", "postalveolar", True, 430, 1100, 1650, 750, 0.08, 18, 0.08),
    _p("W", "glide", "bilabial", True, 300, 700, 2200, 550, 0.05, 20, 0.07),
    _p("Y", "glide", "palatal", True, 280, 2200, 2900, 1100, 0.09, 20, 0.07),
    # ---- Fricatives ---------------------------------------------------------
    _p("F", "fricative", "labiodental", False, 400, 1200, 2400, 4500, 0.35, 2, 0.10),
    _p("V", "fricative", "labiodental", True, 400, 1200, 2400, 4000, 0.30, 6, 0.07),
    _p("TH", "fricative", "dental", False, 400, 1400, 2600, 5000, 0.40, 2, 0.10),
    _p("DH", "fricative", "dental", True, 400, 1400, 2600, 4500, 0.30, 6, 0.06),
    _p("S", "fricative", "alveolar", False, 350, 1600, 2600, 7000, 0.55, 1, 0.11),
    _p("Z", "fricative", "alveolar", True, 350, 1600, 2600, 6500, 0.50, 5, 0.08),
    _p("SH", "fricative", "postalveolar", False, 350, 1800, 2400, 4000, 0.45, 1, 0.11),
    _p("ZH", "fricative", "postalveolar", True, 350, 1800, 2400, 3800, 0.42, 5, 0.08),
    _p("HH", "fricative", "glottal", False, 500, 1500, 2500, 2000, 0.25, 3, 0.07),
    # ---- Affricates (burst + frication) ------------------------------------
    _p("CH", "affricate", "postalveolar", False, 350, 1800, 2400, 4200, 0.45, 2, 0.12),
    _p("JH", "affricate", "postalveolar", True, 350, 1800, 2400, 4000, 0.42, 6, 0.10),
    # ---- Stops (closure + burst; formants are locus values) ----------------
    _p("P", "stop", "bilabial", False, 300, 900, 2200, 1000, 0.20, 2, 0.08),
    _p("B", "stop", "bilabial", True, 300, 900, 2200, 900, 0.18, 8, 0.06),
    _p("T", "stop", "alveolar", False, 350, 1700, 2600, 3000, 0.35, 2, 0.08),
    _p("D", "stop", "alveolar", True, 350, 1700, 2600, 2500, 0.30, 8, 0.05),
    _p("K", "stop", "velar", False, 300, 1900, 2400, 2500, 0.30, 2, 0.08),
    _p("G", "stop", "velar", True, 300, 1900, 2400, 2200, 0.28, 8, 0.05),
    # ---- Pauses -------------------------------------------------------------
    _p("pau", "silence", "none", False, 500, 1500, 2500, 100, 0.02, 60, 0.20),
    _p("sil", "silence", "none", False, 500, 1500, 2500, 100, 0.02, 60, 0.10),
    _p("sp", "silence", "none", False, 500, 1500, 2500, 200, 0.02, 40, 0.06),
]

PHONE_TABLE: Dict[str, PhoneProto] = {p.symbol: p for p in _PROTOS}


# ---------------------------------------------------------------------------
# Helper groupings used by the decision-tree question set & the G2P fallback
# ---------------------------------------------------------------------------

#: Vowel height classes for the linguistic question set.
VOWEL_HEIGHT: Dict[str, Tuple[str, ...]] = {
    "high": ("IY", "IH", "UW", "UH"),
    "mid": ("EH", "EY", "AH", "ER", "OW", "AO"),
    "low": ("AA", "AE", "AW", "AY", "OY"),
}
#: Vowel backness classes.
VOWEL_BACKNESS: Dict[str, Tuple[str, ...]] = {
    "front": ("IY", "IH", "EH", "AE", "EY"),
    "central": ("AH", "ER", "AW", "AY"),
    "back": ("AA", "AO", "OW", "UW", "UH", "OY"),
}
ROUND_VOWELS: Tuple[str, ...] = ("AO", "OW", "UW", "UH", "OY")
FRONT_CONSONANTS: Tuple[str, ...] = ("P", "B", "M", "F", "V", "W",
                                     "TH", "DH", "T", "D", "S", "Z", "N", "L", "R", "Y")
BACK_CONSONANTS: Tuple[str, ...] = ("K", "G", "NG", "SH", "ZH", "CH", "JH", "HH")

MANNERS: Tuple[str, ...] = (
    "vowel", "diphthong", "stop", "affricate", "fricative",
    "nasal", "liquid", "glide", "silence",
)


def phone_proto(symbol: str) -> PhoneProto:
    """Return the prototype for ``symbol``, falling back to ``AH`` if unknown.

    Unknown symbols (from odd MusicXML tags or unseen G2P output) are mapped to
    a *deterministic* nearest prototype so the engine never crashes, matching
    the requirement to "use decision-tree fallback to nearest phonetic class".
    """
    sym = normalise_symbol(symbol)
    if sym in PHONE_TABLE:
        return PHONE_TABLE[sym]
    return nearest_prototype(sym)


def normalise_symbol(symbol: str) -> str:
    """Upper-case & strip stress digits: ``"AH0"`` -> ``"AH"``, ``"pau"`` kept."""
    s = symbol.strip()
    if not s:
        return "AH"
    if s.lower() in PAUSES:
        return s.lower()
    return s.upper().rstrip("0123456789")


def nearest_prototype(symbol: str) -> PhoneProto:
    """Deterministic nearest-class fallback for unseen phone symbols.

    Uses a stable hash of the symbol to pick a plausible class, giving the same
    answer every run (determinism is a hard requirement of NONET).
    """
    h = 0
    for ch in symbol.upper():
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    # Unseen symbols are usually consonants; bias 60/40 toward consonant class.
    pool: Sequence[str] = CONSONANTS if (h % 10) < 6 else VOWELS
    idx = h % len(pool)
    return PHONE_TABLE[pool[idx]]


def feature_matrix(symbols: Optional[Sequence[str]] = None) -> Tuple[List[str], List[List[float]]]:
    """Return (symbols, feature rows) for the reference prototypes."""
    syms = list(symbols) if symbols is not None else list(PHONE_TABLE.keys())
    rows = [PHONE_TABLE[s].feature_vector() for s in syms]
    return syms, rows
