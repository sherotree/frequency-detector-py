"""High-level frequency analysis API."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .audio import AudioInput, load_audio
from .models import FrequencyFrame, FrequencyResult
from .yin import yin_frequency

DEFAULT_MAX_DURATION = 120.0  # seconds
DEFAULT_FRAME_SIZE = 2048
DEFAULT_HOP_SIZE = 512
DEFAULT_FMIN = 65.0
DEFAULT_FMAX = 1500.0
DEFAULT_THRESHOLD = 0.15
DEFAULT_TARGET_SR = 22050


def _summarize(
    contour: Sequence[FrequencyFrame],
    *,
    duration_analyzed: float,
    sample_rate: int,
) -> FrequencyResult:
    voiced = [f for f in contour if f.frequency is not None]
    if not voiced:
        return FrequencyResult(
            contour=tuple(contour),
            frequency=None,
            min_frequency=None,
            average_frequency=None,
            max_frequency=None,
            duration_analyzed=duration_analyzed,
            sample_rate=sample_rate,
            frame_count=len(contour),
            voiced_frame_count=0,
        )

    freqs = [float(f.frequency) for f in voiced if f.frequency is not None]
    average = float(sum(freqs) / len(freqs))
    return FrequencyResult(
        contour=tuple(contour),
        frequency=average,
        min_frequency=float(min(freqs)),
        average_frequency=average,
        max_frequency=float(max(freqs)),
        duration_analyzed=duration_analyzed,
        sample_rate=sample_rate,
        frame_count=len(contour),
        voiced_frame_count=len(voiced),
    )


def analyze_buffer(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_size: int = DEFAULT_FRAME_SIZE,
    hop_size: int = DEFAULT_HOP_SIZE,
    fmin: float = DEFAULT_FMIN,
    fmax: float = DEFAULT_FMAX,
    threshold: float = DEFAULT_THRESHOLD,
) -> FrequencyResult:
    """Analyze a mono (or multi-channel) PCM buffer.

    Multi-channel arrays shaped ``(n_samples, n_channels)`` are mixed to mono
    by averaging channels. There is no duration cap here; truncate the buffer
    yourself or use :func:`analyze_file` / :func:`analyze`.

    Returns min / average / max Hz over voiced frames. The primary
    ``frequency`` field is the average of voiced estimates.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if frame_size < 32:
        raise ValueError("frame_size is too small")
    if hop_size < 1:
        raise ValueError("hop_size must be >= 1")

    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError("samples must be 1-D or 2-D")

    if x.size == 0:
        return _summarize([], duration_analyzed=0.0, sample_rate=sample_rate)

    if x.size < frame_size:
        x = np.pad(x, (0, frame_size - x.size))

    window = np.hanning(frame_size)
    contour: list[FrequencyFrame] = []
    n = x.size
    for start in range(0, n - frame_size + 1, hop_size):
        frame = x[start : start + frame_size] * window
        time = (start + frame_size / 2.0) / float(sample_rate)
        freq, _confidence = yin_frequency(
            frame,
            sample_rate,
            fmin=fmin,
            fmax=fmax,
            threshold=threshold,
        )
        if freq is None:
            contour.append(FrequencyFrame(time=time, frequency=None))
        else:
            contour.append(
                FrequencyFrame(
                    time=float(time),
                    frequency=float(freq),
                )
            )

    duration = n / float(sample_rate)
    return _summarize(contour, duration_analyzed=duration, sample_rate=sample_rate)


def analyze_file(
    path: Union[str, Path],
    *,
    max_duration: Optional[float] = DEFAULT_MAX_DURATION,
    target_sr: Optional[int] = DEFAULT_TARGET_SR,
    frame_size: int = DEFAULT_FRAME_SIZE,
    hop_size: int = DEFAULT_HOP_SIZE,
    fmin: float = DEFAULT_FMIN,
    fmax: float = DEFAULT_FMAX,
    threshold: float = DEFAULT_THRESHOLD,
) -> FrequencyResult:
    """Analyze an audio file on disk (MP3, WAV, M4A, or AAC).

    Args:
        path: Path to the audio file.
        max_duration: Analyze only the first ``max_duration`` seconds.
            Defaults to ``120`` (two minutes). Pass ``None`` for no cap.
        target_sr: Resample to this rate before analysis (default ``22050``).
            Pass ``None`` to keep the source sample rate when possible.
        frame_size: Analysis window length in samples.
        hop_size: Hop size between windows in samples.
        fmin: Lowest frequency to search (Hz).
        fmax: Highest frequency to search (Hz).
        threshold: YIN absolute threshold.
    """
    samples, sr = load_audio(
        path,
        target_sr=target_sr,
        max_duration=max_duration,
    )
    return analyze_buffer(
        samples,
        sr,
        frame_size=frame_size,
        hop_size=hop_size,
        fmin=fmin,
        fmax=fmax,
        threshold=threshold,
    )


def analyze(
    source: Union[AudioInput, np.ndarray],
    *,
    sample_rate: Optional[int] = None,
    format_hint: Optional[str] = None,
    max_duration: Optional[float] = DEFAULT_MAX_DURATION,
    target_sr: Optional[int] = DEFAULT_TARGET_SR,
    frame_size: int = DEFAULT_FRAME_SIZE,
    hop_size: int = DEFAULT_HOP_SIZE,
    fmin: float = DEFAULT_FMIN,
    fmax: float = DEFAULT_FMAX,
    threshold: float = DEFAULT_THRESHOLD,
) -> FrequencyResult:
    """Analyze a file path, encoded bytes / stream, or PCM buffer.

    When ``source`` is a NumPy array, ``sample_rate`` is required and
    ``max_duration`` / ``target_sr`` are ignored (the buffer is analyzed as-is).

    For file paths and encoded buffers, ``max_duration`` defaults to 120 seconds
    and may be set to ``None`` to analyze the entire input. There is no hard
    byte-size limit.
    """
    if isinstance(source, np.ndarray):
        if sample_rate is None:
            raise ValueError("sample_rate is required when analyzing a NumPy buffer")
        return analyze_buffer(
            source,
            sample_rate,
            frame_size=frame_size,
            hop_size=hop_size,
            fmin=fmin,
            fmax=fmax,
            threshold=threshold,
        )

    samples, sr = load_audio(
        source,  # type: ignore[arg-type]
        format_hint=format_hint,
        target_sr=target_sr,
        max_duration=max_duration,
    )
    return analyze_buffer(
        samples,
        sr,
        frame_size=frame_size,
        hop_size=hop_size,
        fmin=fmin,
        fmax=fmax,
        threshold=threshold,
    )
