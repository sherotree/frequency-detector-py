"""Tests for the high-level analysis API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from frequency_detector import (
    FrequencyFrame,
    FrequencyResult,
    __version__,
    analyze,
    analyze_buffer,
    analyze_file,
)
from frequency_detector.audio import write_sine_wav


def test_version():
    assert __version__ == "0.1.0"


def test_analyze_buffer_440(a4_samples):
    samples, sr = a4_samples
    result = analyze_buffer(samples, sr, frame_size=2048, hop_size=512)
    assert isinstance(result, FrequencyResult)
    assert result.voiced_frame_count > 0
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 440.0) < 3.0
    assert result.frequency is not None
    assert abs(result.frequency - 440.0) < 3.0
    assert result.min_frequency is not None
    assert result.max_frequency is not None
    assert result.min_frequency <= result.average_frequency <= result.max_frequency
    assert all(isinstance(f, FrequencyFrame) for f in result.contour)


@pytest.mark.parametrize(
    "freq,tolerance,fmin,fmax",
    [
        (440.0, 3.0, 65.0, 1500.0),
        (261.63, 3.0, 65.0, 1500.0),
        (82.41, 3.0, 60.0, 300.0),
        (1000.0, 8.0, 100.0, 1500.0),
    ],
)
def test_analyze_buffer_sine_targets(sine_samples, freq, tolerance, fmin, fmax):
    # Longer / larger window for the lowest target.
    duration = 1.2 if freq < 100 else 0.8
    frame_size = 4096 if freq < 100 else 2048
    samples, sr = sine_samples(freq, duration=duration)
    result = analyze_buffer(
        samples,
        sr,
        frame_size=frame_size,
        hop_size=512,
        fmin=fmin,
        fmax=fmax,
    )
    assert result.voiced_frame_count > 0
    assert result.average_frequency is not None
    assert abs(result.average_frequency - freq) < tolerance
    assert result.min_frequency is not None
    assert result.max_frequency is not None
    assert abs(result.min_frequency - freq) < tolerance * 2
    assert abs(result.max_frequency - freq) < tolerance * 2


def test_analyze_file_wav(a4_wav: Path):
    result = analyze_file(a4_wav, max_duration=None)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 440.0) < 3.0
    assert result.duration_analyzed == pytest.approx(1.0, abs=0.05)


def test_analyze_file_c4(c4_wav: Path):
    result = analyze_file(c4_wav, max_duration=None)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 261.63) < 3.0


def test_analyze_file_e2(e2_wav: Path):
    result = analyze_file(e2_wav, max_duration=None, frame_size=4096, fmin=60.0, fmax=300.0)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 82.41) < 3.0


def test_analyze_file_1000(hz1000_wav: Path):
    result = analyze_file(hz1000_wav, max_duration=None, fmin=100.0, fmax=1500.0)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 1000.0) < 8.0


def test_analyze_silence(silence_wav: Path):
    result = analyze_file(silence_wav, max_duration=None)
    assert result.frequency is None
    assert result.average_frequency is None
    assert result.min_frequency is None
    assert result.max_frequency is None
    assert result.voiced_frame_count == 0


def test_analyze_numpy_via_analyze(a4_samples):
    samples, sr = a4_samples
    result = analyze(samples, sample_rate=sr)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 440.0) < 3.0


def test_analyze_bytes_wav(a4_wav: Path):
    data = a4_wav.read_bytes()
    result = analyze(data, format_hint="wav", max_duration=None)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 440.0) < 3.0


def test_max_duration_cap(fixtures_dir: Path):
    path = fixtures_dir / "long_a4.wav"
    write_sine_wav(path, 440.0, duration=3.0, sample_rate=22050)
    capped = analyze_file(path, max_duration=0.5)
    full = analyze_file(path, max_duration=None)
    assert capped.duration_analyzed == pytest.approx(0.5, abs=0.05)
    assert full.duration_analyzed == pytest.approx(3.0, abs=0.05)


def test_analyze_requires_sample_rate_for_array():
    with pytest.raises(ValueError, match="sample_rate"):
        analyze(np.zeros(1000, dtype=np.float32))


def test_mp3_when_ffmpeg_available(a4_mp3: Path):
    result = analyze_file(a4_mp3, max_duration=None)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 440.0) < 5.0


def test_m4a_when_ffmpeg_available(a4_m4a: Path):
    result = analyze_file(a4_m4a, max_duration=None)
    assert result.average_frequency is not None
    assert abs(result.average_frequency - 440.0) < 5.0


def test_frame_voiced_property(a4_samples):
    samples, sr = a4_samples
    result = analyze_buffer(samples, sr)
    voiced = [f for f in result.contour if f.voiced]
    assert voiced
    assert voiced[0].frequency is not None
