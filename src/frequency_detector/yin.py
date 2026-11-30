"""YIN time-domain fundamental-frequency detection (De Cheveigné & Kawahara, 2002)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _difference(frame: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute the YIN difference function for lags ``0 .. max_lag``."""
    w = frame.size
    n_fft = 1 << int(np.ceil(np.log2(2 * w)))
    spectrum = np.fft.rfft(frame, n=n_fft)
    acf = np.fft.irfft(spectrum * np.conjugate(spectrum), n=n_fft)[:w]
    energy = np.cumsum(frame * frame)
    energy = np.concatenate(([0.0], energy))
    taus = np.arange(max_lag + 1)
    remaining = w - taus
    head = energy[remaining] - energy[0]
    tail = energy[w] - energy[taus]
    d = head + tail - 2.0 * acf[taus]
    d[0] = 0.0
    return np.maximum(d, 0.0)


def _cumulative_mean_normalized_difference(diff: np.ndarray) -> np.ndarray:
    """Convert the difference function into CMND."""
    cmnd = np.empty_like(diff)
    cmnd[0] = 1.0
    running = 0.0
    for tau in range(1, diff.size):
        running += diff[tau]
        if running == 0.0:
            cmnd[tau] = 1.0
        else:
            cmnd[tau] = diff[tau] * tau / running
    return cmnd


def _absolute_threshold(
    cmnd: np.ndarray,
    threshold: float,
    min_lag: int,
) -> Optional[int]:
    """Return the smallest lag above ``min_lag`` that dips under ``threshold``."""
    tau = min_lag
    n = cmnd.size
    while tau < n:
        if cmnd[tau] < threshold:
            while tau + 1 < n and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            return int(tau)
        tau += 1
    if min_lag >= n:
        return None
    tau = int(np.argmin(cmnd[min_lag:]) + min_lag)
    if cmnd[tau] >= 1.0:
        return None
    return tau


def _parabolic_interpolation(cmnd: np.ndarray, tau: int) -> float:
    """Refine lag ``tau`` with parabolic interpolation; return fractional lag."""
    if tau <= 0 or tau >= cmnd.size - 1:
        return float(tau)
    alpha = float(cmnd[tau - 1])
    beta = float(cmnd[tau])
    gamma = float(cmnd[tau + 1])
    denom = 2.0 * (alpha - 2.0 * beta + gamma)
    if denom == 0.0:
        return float(tau)
    delta = (alpha - gamma) / denom
    if abs(delta) > 1.0:
        return float(tau)
    return float(tau) + delta


def yin_frequency(
    frame: np.ndarray,
    sample_rate: int,
    *,
    fmin: float = 65.0,
    fmax: float = 1500.0,
    threshold: float = 0.15,
) -> Tuple[Optional[float], float]:
    """Estimate the fundamental frequency of a single mono frame.

    Args:
        frame: 1-D float audio samples for one analysis window.
        sample_rate: Sample rate in Hz.
        fmin: Lowest frequency to search (Hz).
        fmax: Highest frequency to search (Hz).
        threshold: YIN absolute threshold; lower is stricter.

    Returns:
        ``(frequency_hz_or_None, confidence)`` where confidence is
        ``1 - cmnd[tau]`` at the chosen lag (higher is better). Unvoiced
        frames return ``(None, confidence)``.
    """
    if frame.ndim != 1:
        raise ValueError("frame must be a 1-D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if fmin <= 0 or fmax <= fmin:
        raise ValueError("require 0 < fmin < fmax")

    x = np.asarray(frame, dtype=np.float64)
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-6:
        return None, 0.0

    max_lag = min(x.size - 1, int(sample_rate / fmin))
    min_lag = max(2, int(sample_rate / fmax))
    if max_lag <= min_lag:
        return None, 0.0

    diff = _difference(x, max_lag)
    cmnd = _cumulative_mean_normalized_difference(diff)
    tau = _absolute_threshold(cmnd, threshold, min_lag)
    if tau is None:
        return None, 0.0

    confidence = 1.0 - float(cmnd[tau])
    if cmnd[tau] >= threshold * 2.0 and confidence < 0.5:
        if cmnd[tau] >= threshold:
            return None, confidence

    refined = _parabolic_interpolation(cmnd, tau)
    if refined <= 0:
        return None, confidence
    frequency = sample_rate / refined
    if frequency < fmin or frequency > fmax:
        return None, confidence
    return float(frequency), float(confidence)
