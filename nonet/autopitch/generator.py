"""Expressive F0 contour generation ("Autopitch" synthesis).

Given the notes of a score and a :class:`~nonet.autopitch.analyzer.SingerProfile`
learned from the singer, produce a continuous frame-level F0 contour that
sounds sung rather than sequenced.  The generator composes, per note:

1. **Target curve** — the MIDI/log-F0 of the note, optionally compressed toward
   the singer's register (``pitch_compression``) and offset by the singer's
   global ``tuning_cents``.
2. **Preparation / scoop** — an exponential glide from a pre-note offset
   (``scoop_cents(interval)``) into the target.  For big upward leaps the scoop
   is deeper and *starts below* the previous note, which is what singers
   actually do ("vowel preparation").
3. **Attack overshoot** — small overshoot of the target on fast onsets,
   decaying with ``attack_time_sec``.
4. **Vibrato** — damped-onset sinusoidal modulation with the learned rate,
   depth, onset delay and ramp; depth is further scaled by note duration so
   short notes do less vibrato (as people actually sing).
5. **Release** — a downward droop over ``release_time_sec`` at the note end,
   plus a phrase-final droop on the last note of every phrase.
6. **Jitter** — tiny coloured noise at ``jitter_cents`` for micro-variation.

A single scalar, ``--autopitch-strength`` (0 = strict MIDI, 1 = the learned
style, >1 exaggerated), scales every expressive component relative to the
target.  All curve parameters are deterministic functions of the score, the
profile, and a fixed seed, so two renders of the same score are identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..types import NoteEvent
from .analyzer import SingerProfile, default_profile

__all__ = ["AutopitchConfig", "AutopitchGenerator", "midi_to_hz", "hz_to_midi"]


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * np.log2(max(hz, 1e-6) / 440.0)


@dataclass
class AutopitchConfig:
    """Configuration for the expressive F0 generator."""

    frame_period: float = 5.0
    strength: float = 1.0
    #: Never let vibrato push a note more than this many semitones from target.
    max_deviation_semitones: float = 1.5
    #: Extra vibrato onset offset (seconds) added on top of the learned value.
    vibrato_delay_bias: float = 0.0
    seed: int = 0
    #: Apply pitch compression toward the singer's register.
    compress: bool = True


class AutopitchGenerator:
    """Render frame-level F0 contours from notes + a singer profile."""

    def __init__(
        self,
        profile: Optional[SingerProfile] = None,
        config: Optional[AutopitchConfig] = None,
    ) -> None:
        self.profile = profile or default_profile()
        self.cfg = config or AutopitchConfig()

    # ------------------------------------------------------------------ public
    def generate(self, notes: Sequence[NoteEvent]) -> np.ndarray:
        """Return per-frame F0 (Hz, 0 = unvoiced) for the whole note sequence."""
        if not notes:
            return np.zeros(0)
        total = max(max(n.start_frame + n.length_frames for n in notes), 1)
        f0 = np.zeros(total, dtype=np.float64)
        s = float(np.clip(self.cfg.strength, 0.0, 3.0))
        rng = np.random.default_rng(self.cfg.seed)

        # phrase boundaries: a break of > 80 ms between notes starts a phrase
        phrase_gap = int(round(0.080 / (self.cfg.frame_period / 1000.0)))
        phrase_starts = [0]
        for i in range(1, len(notes)):
            prev_end = notes[i - 1].start_frame + notes[i - 1].length_frames
            if notes[i].start_frame - prev_end > phrase_gap:
                phrase_starts.append(i)
        phrase_ends = set()
        for i, _start in enumerate(phrase_starts):
            end = phrase_starts[i + 1] if i + 1 < len(phrase_starts) else len(notes)
            phrase_ends.add(end - 1)

        for idx, note in enumerate(notes):
            if note.is_rest or note.length_frames <= 0:
                continue
            prev_pitch = notes[idx - 1].midi_pitch if idx > 0 else None
            contour = self._note_contour(
                note, prev_pitch, s,
                is_phrase_final=(idx in phrase_ends),
                is_phrase_initial=(idx in phrase_starts),
                rng=rng,
            )
            a = note.start_frame
            b = min(total, a + contour.shape[0])
            # Overlapping notes (legato) get a crossfade on the pitch curve.
            if np.any(f0[a:b] > 0):
                existing = f0[a:b]
                w = existing > 0
                f0[a:b][w] = 0.5 * (existing[w] + contour[: b - a][w])
                f0[a:b][~w] = contour[: b - a][~w]
            else:
                f0[a:b] = contour[: b - a]
        return f0

    # ----------------------------------------------------------------- private
    def _note_contour(
        self,
        note: NoteEvent,
        prev_pitch: Optional[float],
        strength: float,
        is_phrase_final: bool,
        is_phrase_initial: bool,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Expressive log-F0 (Hz) contour for one note."""
        n = int(note.length_frames)
        hop = self.cfg.frame_period / 1000.0
        t = np.arange(n) * hop  # seconds within the note
        duration = n * hop
        prof = self.profile

        # ---- 1. target -----------------------------------------------------
        target_midi = float(note.midi_pitch)
        if self.cfg.compress:
            # Compression pulls extremes toward the singer's comfortable centre
            # (learned only in magnitude; the centre is the note itself so this
            # stays a pure expressive device, not a transposition).
            target_midi -= prof.pitch_compression * (
                np.sign(target_midi - 60.0) * min(abs(target_midi - 60.0), 12.0) / 12.0
            ) * strength
        cents = np.zeros(n)
        cents += prof.tuning_cents * strength * 0.25

        # ---- 2. scoop / preparation ----------------------------------------
        if prev_pitch is not None:
            interval = target_midi - float(prev_pitch)
            scoop = prof.scoop_cents(interval) * strength
            # start deeper for big upward leaps (under-shoot then rise)
            if interval > 2.0:
                scoop += 4.0 * (interval - 2.0) * strength
            tc = max(0.02, prof.attack_time_sec * 2.5)
            # exponential approach from scoop -> 0
            cents += scoop * np.exp(-t / tc)

        # ---- 3. attack overshoot -------------------------------------------
        if float(note.velocity) > 0.7 and duration < 0.5:
            overshoot = -0.4 * prof.attack_offset_cents * strength
            cents += overshoot * np.exp(-((t - prof.attack_time_sec) ** 2) / (2 * (0.03) ** 2))

        # ---- 4. vibrato -----------------------------------------------------
        onset = max(0.0, prof.vibrato_onset_sec * strength + self.cfg.vibrato_delay_bias)
        depth = prof.vibrato_depth_cents * strength
        # scale vibrato down on short notes and on phrase-initial fast notes
        dur_scale = float(np.clip((duration - 0.18) / 0.45, 0.0, 1.0))
        depth *= dur_scale
        if depth > 0.5 and duration > onset + 0.05:
            ramp = float(max(prof.vibrato_ramp_sec, 0.02))
            gate = 1.0 - np.exp(-np.maximum(t - onset, 0.0) / ramp)
            gate[t < onset] = 0.0
            # slight rate drift (deterministic per note) for naturalness
            rate = prof.vibrato_rate_hz * (1.0 + 0.02 * np.sin(2 * np.pi * target_midi / 24.0))
            cents += depth * gate * np.sin(2.0 * np.pi * rate * t)

        # ---- 5. release droop ----------------------------------------------
        rt = max(0.02, prof.release_time_sec)
        rel_gate = np.clip((t - (duration - rt)) / rt, 0.0, 1.0)
        drop = prof.release_drop_cents * strength
        if is_phrase_final:
            drop += prof.phrase_final_droop_cents * strength
        cents += drop * (rel_gate ** 1.5)

        # ---- 6. micro jitter ------------------------------------------------
        jitter_std = prof.jitter_cents * strength * 0.35
        if jitter_std > 0.05:
            noise = rng.standard_normal(n)
            # colour the noise so it does not sound like static
            k = np.exp(-np.arange(1, 5) / 1.5)
            k /= k.sum()
            jit = np.convolve(noise, k, mode="same")
            jit *= jitter_std / max(np.std(jit), 1e-6)
            cents += jit

        # ---- 7. clamp and convert to Hz ------------------------------------
        max_dev = self.cfg.max_deviation_semitones * 100.0
        cents = np.clip(cents, -max_dev, max_dev)
        if strength <= 1e-6:
            cents[:] = 0.0
        midi = target_midi + cents / 100.0
        return midi_to_hz(1.0) * 0.0 + 440.0 * np.power(2.0, (midi - 69.0) / 12.0)
