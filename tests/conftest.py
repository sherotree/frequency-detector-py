"""Shared fixtures for frequency-detector tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from frequency_detector.audio import write_sine_wav

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    return FIXTURES


@pytest.fixture(scope="session")
def a4_wav(fixtures_dir: Path) -> Path:
    path = fixtures_dir / "a4_440.wav"
    write_sine_wav(path, 440.0, duration=1.0, sample_rate=22050)
    return path


@pytest.fixture(scope="session")
def c4_wav(fixtures_dir: Path) -> Path:
    path = fixtures_dir / "c4_261.wav"
    write_sine_wav(path, 261.63, duration=1.0, sample_rate=22050)
    return path


@pytest.fixture(scope="session")
def e2_wav(fixtures_dir: Path) -> Path:
    path = fixtures_dir / "e2_82.wav"
    write_sine_wav(path, 82.41, duration=1.5, sample_rate=22050)
    return path


@pytest.fixture(scope="session")
def hz1000_wav(fixtures_dir: Path) -> Path:
    path = fixtures_dir / "tone_1000.wav"
    write_sine_wav(path, 1000.0, duration=1.0, sample_rate=22050)
    return path


@pytest.fixture(scope="session")
def silence_wav(fixtures_dir: Path) -> Path:
    path = fixtures_dir / "silence.wav"
    write_sine_wav(path, 440.0, duration=0.5, sample_rate=22050, amplitude=0.0)
    return path


def _ffmpeg_encode(src: Path, dst: Path, *codec_args: str) -> Path:
    import shutil
    import subprocess

    if dst.exists():
        return dst
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not available for compressed fixture")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            *codec_args,
            str(dst),
        ],
        check=True,
    )
    return dst


@pytest.fixture(scope="session")
def a4_mp3(fixtures_dir: Path, a4_wav: Path) -> Path:
    """Encode A4 as MP3 via ffmpeg when available."""
    return _ffmpeg_encode(
        a4_wav,
        fixtures_dir / "a4_440.mp3",
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "2",
    )


@pytest.fixture(scope="session")
def a4_m4a(fixtures_dir: Path, a4_wav: Path) -> Path:
    """Encode A4 as M4A/AAC via ffmpeg when available."""
    return _ffmpeg_encode(
        a4_wav,
        fixtures_dir / "a4_440.m4a",
        "-codec:a",
        "aac",
    )


@pytest.fixture
def a4_samples() -> tuple[np.ndarray, int]:
    sr = 22050
    t = np.arange(int(sr * 0.8)) / sr
    return (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), sr


@pytest.fixture
def sine_samples():
    def _make(freq: float, *, sr: int = 22050, duration: float = 0.8) -> tuple[np.ndarray, int]:
        t = np.arange(int(sr * duration)) / sr
        return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr

    return _make
