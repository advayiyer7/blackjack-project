"""Capture failures must not be reported as saved frames or leak the grabber."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pytest
from scripts import capture_session


class FakeGrabber:
    def __init__(self):
        self.closed = False

    def grab(self, region):
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


@pytest.mark.parametrize("value", ["0", "-0.5", "nan", "inf", "-inf"])
def test_capture_interval_must_be_positive_and_finite(value, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["capture_session.py", "--interval", value])
    with pytest.raises(SystemExit) as exc:
        capture_session.parse_args()
    assert exc.value.code == 2


@pytest.mark.parametrize("region", ["0,0,0,676", "0,0,960,-1", "0,0,960", "x,0,960,676"])
def test_invalid_manual_region_rejected_before_session_created(region, tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["capture_session.py", "--region", region, "--out", str(tmp_path)]
    )
    monkeypatch.setattr(
        capture_session, "set_dpi_awareness", lambda: pytest.fail("capture setup started")
    )

    with pytest.raises(SystemExit) as exc:
        capture_session.main()

    assert exc.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_manual_region_allows_negative_screen_origin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["capture_session.py", "--region=-960,0,960,676"])
    assert capture_session.parse_args().region == (-960, 0, 960, 676)


def test_capture_interval_accepts_positive_seconds(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["capture_session.py", "--interval", "0.25"])
    assert capture_session.parse_args().interval == 0.25


def test_failed_frame_write_stops_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(capture_session, "START_COUNTDOWN_S", 0)
    monkeypatch.setattr(capture_session.cv2, "imwrite", lambda *_: False)

    def stop_after_one_iteration(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(capture_session.time, "sleep", stop_after_one_iteration)

    with pytest.raises(OSError, match="frame_00000.png"):
        capture_session.capture_loop(FakeGrabber(), (0, 0, 4, 4), tmp_path, 0.5)


def test_failed_preview_write_does_not_prompt_for_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(capture_session.cv2, "imwrite", lambda *_: False)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("preview was not saved"))

    with pytest.raises(OSError, match="region_preview.png"):
        capture_session.confirm_preview(FakeGrabber(), (0, 0, 4, 4), tmp_path)


def test_main_closes_grabber_when_capture_fails(tmp_path, monkeypatch):
    grabber = FakeGrabber()
    monkeypatch.setattr(capture_session, "Grabber", lambda: grabber)
    monkeypatch.setattr(capture_session, "set_dpi_awareness", lambda: None)
    monkeypatch.setattr(
        capture_session,
        "parse_args",
        lambda: argparse.Namespace(region=(0, 0, 960, 676), out=tmp_path, interval=0.5),
    )
    monkeypatch.setattr(capture_session, "confirm_preview", lambda *_: True)
    monkeypatch.setattr(
        capture_session, "capture_loop", lambda *_: (_ for _ in ()).throw(OSError("disk full"))
    )

    with pytest.raises(OSError, match="disk full"):
        capture_session.main()

    assert grabber.closed


def test_invalid_preview_region_can_be_retried(tmp_path, monkeypatch, capsys):
    grabber = FakeGrabber()
    monkeypatch.setattr(capture_session, "Grabber", lambda: grabber)
    monkeypatch.setattr(capture_session, "set_dpi_awareness", lambda: None)
    monkeypatch.setattr(
        capture_session,
        "parse_args",
        lambda: argparse.Namespace(region=(0, 0, 960, 676), out=tmp_path, interval=0.5),
    )
    previews = []

    def confirm(_grabber, region, _session_dir):
        previews.append(region)
        return len(previews) == 3

    answers = iter(("0,0,0,676", "-960,0,960,676"))
    monkeypatch.setattr(capture_session, "confirm_preview", confirm)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(capture_session, "capture_loop", lambda *_: 0)

    capture_session.main()

    assert previews == [(0, 0, 960, 676), (0, 0, 960, 676), (-960, 0, 960, 676)]
    assert "Invalid region" in capsys.readouterr().out
    (meta_path,) = tmp_path.glob("session_*/session_meta.json")
    assert json.loads(meta_path.read_text(encoding="utf-8"))["region"] == [-960, 0, 960, 676]
    assert grabber.closed
