"""Load audio files and buffers into mono float32 PCM."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import BinaryIO, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
AudioInput = Union[PathLike, bytes, bytearray, memoryview, BinaryIO]

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac"}
COMPRESSED_EXTENSIONS = {".mp3", ".m4a", ".aac"}


class AudioLoadError(RuntimeError):
    """Raised when audio cannot be decoded."""


def _extension_of(source: AudioInput, hint: Optional[str] = None) -> str:
    if hint:
        ext = hint if hint.startswith(".") else f".{hint}"
        return ext.lower()
    if isinstance(source, (str, Path)):
        return Path(source).suffix.lower()
    return ""


def _read_bytes(source: AudioInput) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    data = source.read()
    if isinstance(data, str):
        raise AudioLoadError("file-like object must be opened in binary mode")
    return data


def _is_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def _pcm16_to_float(raw: bytes, channels: int) -> np.ndarray:
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def _load_wav_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    """Decode a WAV buffer with the stdlib ``wave`` module (PCM / float)."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width == 2:
        samples = _pcm16_to_float(raw, channels)
    elif sample_width == 1:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        arr = (arr - 128.0) / 128.0
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        samples = arr
    elif sample_width == 4:
        audio_format = int.from_bytes(data[20:22], "little") if len(data) >= 22 else 1
        if audio_format == 3:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        else:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        samples = arr
    else:
        raise AudioLoadError(f"unsupported WAV sample width: {sample_width}")
    return samples, int(sample_rate)


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _decode_with_ffmpeg(
    data: bytes,
    *,
    suffix: str,
    target_sr: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Decode compressed audio via ffmpeg to mono PCM WAV."""
    if not _ffmpeg_available():
        raise AudioLoadError(
            "ffmpeg is required to decode MP3, M4A, and AAC. "
            "Install ffmpeg and ensure it is on PATH."
        )

    with tempfile.TemporaryDirectory(prefix="freqdet-") as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / f"input{suffix if suffix else '.bin'}"
        dst = tmp_path / "output.wav"
        src.write_bytes(data)

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-f",
            "wav",
        ]
        if target_sr is not None:
            cmd.extend(["-ar", str(int(target_sr))])
        cmd.append(str(dst))

        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise AudioLoadError(f"ffmpeg failed to decode audio: {err or exc}") from exc

        return _load_wav_bytes(dst.read_bytes())


def _maybe_resample(
    samples: np.ndarray,
    sample_rate: int,
    target_sr: Optional[int],
) -> Tuple[np.ndarray, int]:
    if target_sr is None or target_sr == sample_rate:
        return samples, sample_rate
    if target_sr <= 0:
        raise ValueError("target_sr must be positive")
    duration = samples.size / float(sample_rate)
    n_out = max(1, int(round(duration * target_sr)))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    resampled = np.interp(x_new, x_old, samples).astype(np.float32)
    return resampled, int(target_sr)


def load_audio(
    source: AudioInput,
    *,
    format_hint: Optional[str] = None,
    target_sr: Optional[int] = None,
    max_duration: Optional[float] = 120.0,
) -> Tuple[np.ndarray, int]:
    """Load audio as mono float32 samples in ``[-1, 1]``.

    Args:
        source: File path, raw bytes, or binary file-like object.
        format_hint: Optional extension (``\"wav\"``, ``\".mp3\"``, …) when
            ``source`` is bytes / a stream without a filename.
        target_sr: Optional sample rate to resample to. ``None`` keeps the
            decoded rate.
        max_duration: If set, only the first ``max_duration`` seconds are
            returned. Pass ``None`` for no duration cap.

    Returns:
        ``(samples, sample_rate)``.

    Notes:
        WAV PCM is decoded with the standard library. MP3, M4A, and AAC require
        ``ffmpeg`` on PATH. There is no hard file-size limit in this library.
    """
    ext = _extension_of(source, format_hint)
    data = _read_bytes(source)

    if not data:
        raise AudioLoadError("empty audio input")

    if ext and ext not in SUPPORTED_EXTENSIONS and not _is_wav(data):
        raise AudioLoadError(
            f"unsupported audio format '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if _is_wav(data) and ext in ("", ".wav"):
        samples, sr = _load_wav_bytes(data)
        samples, sr = _maybe_resample(samples, sr, target_sr)
    elif ext in COMPRESSED_EXTENSIONS or (ext == "" and not _is_wav(data)):
        suffix = ext if ext in COMPRESSED_EXTENSIONS else ".bin"
        samples, sr = _decode_with_ffmpeg(data, suffix=suffix, target_sr=target_sr)
    elif _is_wav(data):
        samples, sr = _load_wav_bytes(data)
        samples, sr = _maybe_resample(samples, sr, target_sr)
    else:
        raise AudioLoadError(
            f"unsupported audio format '{ext or 'unknown'}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if max_duration is not None:
        if max_duration < 0:
            raise ValueError("max_duration must be >= 0 or None")
        max_samples = int(max_duration * sr)
        if samples.size > max_samples:
            samples = samples[:max_samples]

    if samples.size == 0:
        raise AudioLoadError("decoded audio has zero samples")

    return np.asarray(samples, dtype=np.float32), int(sr)


def write_sine_wav(
    path: PathLike,
    frequency: float,
    *,
    duration: float = 1.0,
    sample_rate: int = 22050,
    amplitude: float = 0.5,
) -> Path:
    """Write a mono sine WAV (helper for tests and demos)."""
    path = Path(path)
    t = np.arange(int(duration * sample_rate), dtype=np.float64) / sample_rate
    samples = (amplitude * np.sin(2.0 * np.pi * frequency * t)).astype(np.float32)
    _write_wav_pcm16(path, samples, sample_rate)
    return path
