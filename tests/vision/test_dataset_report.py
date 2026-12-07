"""A failed label refresh must preserve the previous per-session labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from scripts import dataset_report

from bjcounter.vision.autolabel import CLASS_NAMES
from bjcounter.vision.dataset import iter_real_frames


def setup_session(tmp_path, monkeypatch):
    session = tmp_path / "raw" / "session_test"
    session.mkdir(parents=True)
    (session / "session_meta.json").write_text("{}", encoding="utf-8")
    (session / "frame_00000.png").write_bytes(b"frame")
    labels = session / "detections.json"
    labels.write_text('{"previous": true}', encoding="utf-8")
    monkeypatch.setattr(dataset_report, "RAW", tmp_path / "raw")
    monkeypatch.setattr(
        dataset_report,
        "analyze_session",
        lambda *_args, **_kwargs: {
            "frames_valid": 1,
            "frames_total": 1,
            "frames_skipped": 0,
            "mean_score": 0.95,
            "detections": {"frame_00000.png": []},
        },
    )
    return session, labels


def test_failed_label_replacement_keeps_previous_file(tmp_path, monkeypatch):
    session, labels = setup_session(tmp_path, monkeypatch)

    def fail_replace(_self, _target):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        dataset_report.analyze_real_sessions(limit=None)

    assert labels.read_text(encoding="utf-8") == '{"previous": true}'
    assert list(session.glob(".detections.json.*")) == []


def test_partial_label_write_keeps_previous_file(tmp_path, monkeypatch):
    session, labels = setup_session(tmp_path, monkeypatch)
    original_write_text = Path.write_text

    def partial_write(path, data, *args, **kwargs):
        if path.name.startswith(".detections.json."):
            original_write_text(path, data[:10], *args, **kwargs)
            raise OSError("disk full")
        return original_write_text(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", partial_write)
    with pytest.raises(OSError, match="disk full"):
        dataset_report.analyze_real_sessions(limit=None)

    assert labels.read_text(encoding="utf-8") == '{"previous": true}'
    assert list(session.glob(".detections.json.*")) == []


def test_successful_label_refresh_replaces_previous_file(tmp_path, monkeypatch):
    _session, labels = setup_session(tmp_path, monkeypatch)

    dataset_report.analyze_real_sessions(limit=None)

    assert json.loads(labels.read_text(encoding="utf-8"))["frames_valid"] == 1


def test_limited_preview_preserves_full_session_labels_and_report(tmp_path, monkeypatch):
    _session, labels = setup_session(tmp_path, monkeypatch)
    report_path = tmp_path / "data" / "REPORT.md"
    report_path.parent.mkdir()
    report_path.write_text("previous report", encoding="utf-8")
    monkeypatch.setattr(dataset_report, "REPO", tmp_path)
    monkeypatch.setattr(sys, "argv", ["dataset_report.py", "--limit", "1"])

    dataset_report.main()

    assert labels.read_text(encoding="utf-8") == '{"previous": true}'
    assert report_path.read_text(encoding="utf-8") == "previous report"


@pytest.mark.parametrize("limit", ["0", "-1", "not-a-number"])
def test_invalid_frame_limit_does_not_replace_session_labels(tmp_path, monkeypatch, limit):
    _session, labels = setup_session(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["dataset_report.py", "--limit", limit])
    monkeypatch.setattr(
        dataset_report, "analyze_session", lambda *_args, **_kwargs: pytest.fail("analyzed")
    )

    with pytest.raises(SystemExit) as exc:
        dataset_report.main()

    assert exc.value.code == 2
    assert labels.read_text(encoding="utf-8") == '{"previous": true}'


def test_aggregate_uses_only_frames_exported_to_val_and_test(tmp_path):
    session = tmp_path / "session_one"
    session.mkdir()
    frames = {
        "frame_00000.png": [[0, 100, 400, 0.99]],
        "frame_00001.png": [[1, 100, 400, 0.99], [2, 300, 400, 0.99]],
        "frame_00002.png": [[3, 100, 400, 0.99]],
    }
    (session / "session_meta.json").write_text(
        json.dumps({"region": [0, 0, 960, 676]}), encoding="utf-8"
    )
    (session / "detections.json").write_text(
        json.dumps({"scale": 1.0, "detections": frames}), encoding="utf-8"
    )
    (session / "exclude.json").write_text(
        json.dumps({"frame_00001.png": "mid-animation"}), encoding="utf-8"
    )
    for name in frames:
        (session / name).write_bytes(b"png-stub")

    valid, counts, hands = dataset_report.aggregate(iter_real_frames(tmp_path))

    assert valid == 2
    assert sum(counts.values()) == 2
    assert counts[CLASS_NAMES[0]] == 1
    assert counts[CLASS_NAMES[1]] == 0
    assert counts[CLASS_NAMES[3]] == 1
    assert hands[1] == 2
    assert hands[2] == 0
