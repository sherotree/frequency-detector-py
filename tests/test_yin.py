"""Tests for the YIN frequency estimator."""

import numpy as np

from frequency_detector.yin import yin_frequency


def _tone(freq: float, sr: int = 22050, duration: float = 0.1) -> np.ndarray:
    t = np.arange(int(sr * duration)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float64)


def test_yin_detects_440():
    sr = 22050
    frame = _tone(440.0, sr=sr, duration=2048 / sr)
    freq, confidence = yin_frequency(frame, sr)
    assert freq is not None
    assert abs(freq - 440.0) < 2.0
    assert confidence > 0.5


def test_yin_detects_261_63():
    sr = 22050
    frame = _tone(261.63, sr=sr, duration=2048 / sr)
    freq, _ = yin_frequency(frame, sr, fmin=80.0, fmax=500.0)
    assert freq is not None
    assert abs(freq - 261.63) < 2.0


def test_yin_detects_82_41():
    sr = 22050
    # Longer window for low fundamentals.
    frame = _tone(82.41, sr=sr, duration=4096 / sr)
    freq, _ = yin_frequency(frame, sr, fmin=60.0, fmax=300.0)
    assert freq is not None
    assert abs(freq - 82.41) < 2.0


def test_yin_detects_1000():
    sr = 22050
    frame = _tone(1000.0, sr=sr, duration=2048 / sr)
    freq, _ = yin_frequency(frame, sr, fmin=100.0, fmax=1500.0)
    assert freq is not None
    assert abs(freq - 1000.0) < 5.0


def test_yin_silence_is_unvoiced():
    frame = np.zeros(2048, dtype=np.float64)
    freq, confidence = yin_frequency(frame, 22050)
    assert freq is None
    assert confidence == 0.0
