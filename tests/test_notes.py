"""Tests for optional note helpers."""

from frequency_detector.notes import (
    frequency_to_note,
    midi_to_frequency,
    parse_note_name,
)


def test_a4_roundtrip():
    assert abs(midi_to_frequency(69) - 440.0) < 1e-9
    name, freq, cents = frequency_to_note(440.0)
    assert name == "A4"
    assert abs(freq - 440.0) < 1e-9
    assert abs(cents) < 1e-6


def test_c4_frequency():
    midi = parse_note_name("C4")
    assert midi == 60
    assert abs(midi_to_frequency(midi) - 261.625565) < 0.01


def test_parse_sharp():
    assert parse_note_name("C#4") == 61
