"""Result types for frequency analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class FrequencyFrame:
    """One analysis window in the frequency contour.

    Attributes:
        time: Window center time in seconds from the start of the analyzed audio.
        frequency: Estimated fundamental frequency in Hz, or ``None`` if unvoiced.
    """

    time: float
    frequency: Optional[float]

    @property
    def voiced(self) -> bool:
        """Whether this frame has a detected fundamental frequency."""
        return self.frequency is not None


@dataclass(frozen=True)
class FrequencyResult:
    """Frequency contour and Hz summary statistics for an analyzed clip.

    Attributes:
        contour: Time series of per-frame frequency estimates.
        frequency: Primary estimate in Hz (mean of voiced frames), or ``None``.
        min_frequency: Lowest voiced frequency in Hz, or ``None``.
        average_frequency: Mean voiced frequency in Hz, or ``None``.
        max_frequency: Highest voiced frequency in Hz, or ``None``.
        duration_analyzed: Length of audio that was analyzed, in seconds.
        sample_rate: Sample rate used for analysis.
        frame_count: Total number of analysis frames (voiced and unvoiced).
        voiced_frame_count: Number of frames with a detected frequency.
    """

    contour: Sequence[FrequencyFrame]
    frequency: Optional[float]
    min_frequency: Optional[float]
    average_frequency: Optional[float]
    max_frequency: Optional[float]
    duration_analyzed: float = 0.0
    sample_rate: int = 0
    frame_count: int = 0
    voiced_frame_count: int = 0
