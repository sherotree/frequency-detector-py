"""CLI smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

from frequency_detector.cli import main


def test_cli_human(a4_wav: Path, capsys):
    code = main([str(a4_wav), "--no-max-duration"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Frequency:" in out
    assert "Min frequency:" in out
    assert "Average frequency:" in out
    assert "Max frequency:" in out
    assert "440" in out


def test_cli_json(a4_wav: Path, capsys):
    code = main([str(a4_wav), "--json", "--no-max-duration"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["average_frequency"] is not None
    assert abs(payload["average_frequency"] - 440.0) < 3.0
    assert payload["min_frequency"] is not None
    assert payload["max_frequency"] is not None
    assert "contour" not in payload


def test_cli_json_contour(a4_wav: Path, capsys):
    code = main([str(a4_wav), "--contour", "--no-max-duration"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload["contour"], list)
    assert payload["contour"]
