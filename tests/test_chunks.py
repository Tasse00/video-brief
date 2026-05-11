import json

from video_reader.models import AsrSegment
from video_reader.paths import TaskPaths
from video_reader.steps.chunks import (
    assign_segments_to_window,
    discover_frame_timestamp_ms,
    format_timestamp,
    make_chunk_files,
)


def test_format_timestamp():
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(65.2) == "00:01:05"
    assert format_timestamp(3661.9) == "01:01:01"


def test_discover_frame_timestamp_ms():
    assert discover_frame_timestamp_ms("000005000.jpg") == 5000


def test_assign_segments_to_window_includes_overlaps():
    segments = [
        AsrSegment(start=0.0, end=1.0, text="a"),
        AsrSegment(start=119.0, end=121.0, text="b"),
        AsrSegment(start=130.0, end=131.0, text="c"),
    ]

    assigned = assign_segments_to_window(segments, 0.0, 120.0)

    assert [segment.text for segment in assigned] == ["a", "b"]


def test_make_chunk_files_cover_full_video_duration(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.frames_dir.mkdir(parents=True)
    paths.chunks_dir.mkdir(parents=True)
    (paths.frames_dir / "000000000.jpg").write_bytes(b"x")
    (paths.frames_dir / "000125000.jpg").write_bytes(b"x")
    paths.segments.write_text(
        json.dumps([{"start": 121.0, "end": 122.0, "text": "late"}]),
        encoding="utf-8",
    )

    make_chunk_files(paths, video_duration_seconds=250.0, chunk_duration_seconds=120)

    chunk_files = sorted(paths.chunks_dir.glob("*.json"))
    assert [path.name for path in chunk_files] == ["000001.json", "000002.json", "000003.json"]

    first = json.loads(chunk_files[0].read_text(encoding="utf-8"))
    second = json.loads(chunk_files[1].read_text(encoding="utf-8"))
    third = json.loads(chunk_files[2].read_text(encoding="utf-8"))

    assert first["ts_start"] == "00:00:00"
    assert first["ts_end"] == "00:02:00"
    assert first["frames"] == ["000000000.jpg"]
    assert second["frames"] == ["000125000.jpg"]
    assert second["asr_segments"][0]["text"] == "late"
    assert third["ts_start"] == "00:04:00"
    assert third["ts_end"] == "00:04:10"
