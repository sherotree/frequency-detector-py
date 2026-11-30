"""Optional equal-temperament note helpers (A4 = 440 Hz).

These helpers are convenience utilities only. The primary API of this
package reports raw frequency in Hz (plus min / average / max).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

A4_HZ = 440.0
A4_MIDI = 69
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def frequency_to_midi(frequency: float, *, a4_hz: float = A4_HZ) -> float:
    """Convert frequency in Hz to a continuous MIDI note number."""
    if frequency <= 0:
        raise ValueError("frequency must be positive")
    return A4_MIDI + 12.0 * math.log2(frequency / a4_hz)


def midi_to_frequency(midi: float, *, a4_hz: float = A4_HZ) -> float:
    """Convert a MIDI note number to frequency in Hz."""
    return a4_hz * (2.0 ** ((midi - A4_MIDI) / 12.0))


def midi_to_note_name(midi: int) -> str:
    """Map an integer MIDI note number to a name like ``A4``."""
    name = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"


def frequency_to_note(
    frequency: float,
    *,
    a4_hz: float = A4_HZ,
) -> Tuple[str, float, float]:
    """Map a frequency to nearest note name, exact Hz retained, and cents offset.

    Returns:
        ``(note_name, frequency, cents)`` where ``cents`` is relative to the
        nearest equal-temperament note (positive = sharp).
    """
    midi = frequency_to_midi(frequency, a4_hz=a4_hz)
    nearest = int(round(midi))
    cents = (midi - nearest) * 100.0
    return midi_to_note_name(nearest), frequency, cents


def parse_note_name(note: str) -> Optional[int]:
    """Parse a note name like ``A4`` or ``C#3`` into a MIDI number."""
    note = note.strip()
    if len(note) < 2:
        return None
    if note[1] == "#":
        name, octave_s = note[:2], note[2:]
    else:
        name, octave_s = note[:1], note[1:]
    try:
        octave = int(octave_s)
    except ValueError:
        return None
    name = name.upper() if len(name) == 1 else name[0].upper() + "#"
    try:
        index = NOTE_NAMES.index(name)
    except ValueError:
        return None
    return (octave + 1) * 12 + index
