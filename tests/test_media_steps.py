import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from video_reader.config import Settings
from video_reader.paths import TaskPaths
from video_reader.steps import asr, downsample, frames


def test_downsample_invokes_ffmpeg_and_streams_logs(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"input")
    calls = []

    def fake_run(cmd, check=False, **kwargs):
        calls.append((cmd, kwargs))
        paths.downsampled_video.write_bytes(b"output")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(downsample.subprocess, "run", fake_run)

    downsample.run(paths, input_video)

    cmd, kwargs = calls[0]
    assert cmd[0] == "ffmpeg"
    assert str(input_video) in cmd
    assert str(paths.downsampled_video) in cmd
    assert kwargs == {}


def test_extract_frames_invokes_ffmpeg(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.downsampled_video.write_bytes(b"video")
    calls = []

    def fake_run(cmd, check, capture_output, text):
        calls.append(cmd)
        output_pattern = Path(cmd[-1])
        output_pattern.parent.mkdir(parents=True, exist_ok=True)
        (output_pattern.parent / "000001.jpg").write_bytes(b"jpg")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(frames.subprocess, "run", fake_run)

    frames.run(paths, frame_interval_seconds=5)

    assert calls[0][0] == "ffmpeg"
    assert "fps=1/5" in calls[0]
    assert (paths.frames_dir / "000000000.jpg").exists()


def test_asr_writes_segments(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.downsampled_video.write_bytes(b"video")

    fake_model = Mock()
    fake_model.transcribe.return_value = (
        [SimpleNamespace(start=0.0, end=1.25, text=" hello ")],
        SimpleNamespace(language="en"),
    )
    model_cls = Mock(return_value=fake_model)
    monkeypatch.setattr(asr, "WhisperModel", model_cls)

    settings = Settings(model_name="tiny", device="cpu", compute_type="int8")
    asr.run(paths, settings)

    model_cls.assert_called_once_with("tiny", device="cpu", compute_type="int8")
    data = json.loads(paths.segments.read_text(encoding="utf-8"))
    assert data == [{"start": 0.0, "end": 1.25, "text": "hello"}]


def test_asr_prints_segment_progress(tmp_path, monkeypatch, capsys):
    paths = TaskPaths(tmp_path)
    paths.downsampled_video.write_bytes(b"video")

    fake_model = Mock()
    fake_model.transcribe.return_value = (
        [
            SimpleNamespace(start=0.0, end=1.25, text=" hello "),
            SimpleNamespace(start=1.25, end=2.5, text=" world "),
        ],
        SimpleNamespace(duration=10.0),
    )
    monkeypatch.setattr(asr, "WhisperModel", Mock(return_value=fake_model))

    settings = Settings(model_name="tiny", device="cpu", compute_type="int8")
    asr.run(paths, settings)

    output = capsys.readouterr().out
    assert "已识别 segment 1" in output
    assert "已识别 segment 2" in output
    assert "12%" in output
    assert "25%" in output
