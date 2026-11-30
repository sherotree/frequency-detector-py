"""Command-line interface for frequency-detector."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

from . import __version__
from .analyze import (
    DEFAULT_FMAX,
    DEFAULT_FMIN,
    DEFAULT_FRAME_SIZE,
    DEFAULT_HOP_SIZE,
    DEFAULT_MAX_DURATION,
    DEFAULT_TARGET_SR,
    DEFAULT_THRESHOLD,
    analyze_file,
)
from .models import FrequencyResult


def _result_to_dict(result: FrequencyResult, *, include_contour: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "frequency": result.frequency,
        "min_frequency": result.min_frequency,
        "average_frequency": result.average_frequency,
        "max_frequency": result.max_frequency,
        "duration_analyzed": result.duration_analyzed,
        "sample_rate": result.sample_rate,
        "frame_count": result.frame_count,
        "voiced_frame_count": result.voiced_frame_count,
    }
    if include_contour:
        payload["contour"] = [
            {
                "time": f.time,
                "frequency": f.frequency,
            }
            for f in result.contour
        ]
    return payload


def _print_human(result: FrequencyResult) -> None:
    print(f"Duration analyzed: {result.duration_analyzed:.2f}s")
    print(f"Sample rate:       {result.sample_rate} Hz")
    print(f"Frames:            {result.voiced_frame_count}/{result.frame_count} voiced")
    if result.frequency is not None:
        print(f"Frequency:         {result.frequency:.2f} Hz")
    else:
        print("Frequency:         —")
    if result.min_frequency is not None:
        print(f"Min frequency:     {result.min_frequency:.2f} Hz")
    else:
        print("Min frequency:     —")
    if result.average_frequency is not None:
        print(f"Average frequency: {result.average_frequency:.2f} Hz")
    else:
        print("Average frequency: —")
    if result.max_frequency is not None:
        print(f"Max frequency:     {result.max_frequency:.2f} Hz")
    else:
        print("Max frequency:     —")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frequency-detector",
        description=(
            "Estimate fundamental frequency in Hz from an audio file "
            "(MP3, WAV, M4A, AAC). Reports frequency plus min / average / max."
        ),
    )
    parser.add_argument("path", help="Path to an audio file")
    parser.add_argument(
        "--max-duration",
        type=float,
        default=DEFAULT_MAX_DURATION,
        help=(
            f"Only analyze the first N seconds (default: {DEFAULT_MAX_DURATION:g}). "
            "Use 0 or a negative value for no cap."
        ),
    )
    parser.add_argument(
        "--no-max-duration",
        action="store_true",
        help="Analyze the entire file (overrides --max-duration)",
    )
    parser.add_argument(
        "--target-sr",
        type=int,
        default=DEFAULT_TARGET_SR,
        help=f"Resample to this rate before analysis (default: {DEFAULT_TARGET_SR})",
    )
    parser.add_argument(
        "--frame-size",
        type=int,
        default=DEFAULT_FRAME_SIZE,
        help=f"Analysis window size in samples (default: {DEFAULT_FRAME_SIZE})",
    )
    parser.add_argument(
        "--hop-size",
        type=int,
        default=DEFAULT_HOP_SIZE,
        help=f"Hop size in samples (default: {DEFAULT_HOP_SIZE})",
    )
    parser.add_argument(
        "--fmin",
        type=float,
        default=DEFAULT_FMIN,
        help=f"Minimum frequency to detect in Hz (default: {DEFAULT_FMIN:g})",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=DEFAULT_FMAX,
        help=f"Maximum frequency to detect in Hz (default: {DEFAULT_FMAX:g})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"YIN absolute threshold (default: {DEFAULT_THRESHOLD:g})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON (summary only)",
    )
    parser.add_argument(
        "--contour",
        action="store_true",
        help="Include the full frequency contour in JSON output",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.no_max_duration or args.max_duration is not None and args.max_duration <= 0:
        max_duration: Optional[float] = None
    else:
        max_duration = float(args.max_duration)

    try:
        result = analyze_file(
            args.path,
            max_duration=max_duration,
            target_sr=args.target_sr,
            frame_size=args.frame_size,
            hop_size=args.hop_size,
            fmin=args.fmin,
            fmax=args.fmax,
            threshold=args.threshold,
        )
    except Exception as exc:  # noqa: BLE001 — surface clean CLI errors
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json or args.contour:
        print(json.dumps(_result_to_dict(result, include_contour=args.contour), indent=2))
    else:
        _print_human(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
