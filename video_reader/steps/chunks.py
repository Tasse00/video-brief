"""
@file chunks.py
@description Builds fixed-duration chunk JSON files from video metadata, frames, and ASR segments.

Dependencies:
- Depends on `video_reader.models` for chunk and ASR segment data models.
- Depends on `video_reader.paths` for task artifact locations.
"""

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from video_reader.models import AsrSegment, Chunk
from video_reader.paths import TaskPaths

FRAME_RE = re.compile(r"^(?P<timestamp_ms>\d{9})\.jpg$")


def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def discover_frame_timestamp_ms(filename: str) -> int:
    match = FRAME_RE.match(filename)
    if match is None:
        raise ValueError(f"Invalid frame filename: {filename}")
    return int(match.group("timestamp_ms"))


def assign_segments_to_window(
    segments: list[AsrSegment],
    start_seconds: float,
    end_seconds: float,
) -> list[AsrSegment]:
    return [
        segment
        for segment in segments
        if segment.start < end_seconds and segment.end > start_seconds
    ]


def get_video_duration_seconds(video_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_segments(path: Path) -> list[AsrSegment]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [AsrSegment.model_validate(item) for item in data]


def make_chunk_files(
    paths: TaskPaths,
    video_duration_seconds: float,
    chunk_duration_seconds: int,
) -> None:
    if paths.chunks_dir.exists():
        shutil.rmtree(paths.chunks_dir)
    paths.chunks_dir.mkdir(parents=True, exist_ok=True)

    segments = _load_segments(paths.segments)
    frame_names = sorted(path.name for path in paths.frames_dir.glob("*.jpg"))
    chunk_count = max(1, math.ceil(video_duration_seconds / chunk_duration_seconds))

    for zero_based_idx in range(chunk_count):
        idx = zero_based_idx + 1
        start = zero_based_idx * chunk_duration_seconds
        end = min((zero_based_idx + 1) * chunk_duration_seconds, video_duration_seconds)
        frames = [
            name
            for name in frame_names
            if start <= discover_frame_timestamp_ms(name) / 1000 < end
        ]
        chunk = Chunk(
            idx=idx,
            ts_start=format_timestamp(start),
            ts_end=format_timestamp(end),
            frames=frames,
            asr_segments=assign_segments_to_window(segments, start, end),
        )
        _write_json_atomic(paths.chunks_dir / f"{idx:06d}.json", chunk.model_dump(mode="json"))


def run(paths: TaskPaths, chunk_duration_seconds: int) -> None:
    duration = get_video_duration_seconds(paths.downsampled_video)
    make_chunk_files(paths, duration, chunk_duration_seconds)
    if not any(paths.chunks_dir.glob("*.json")):
        raise RuntimeError("make_chunks produced no chunk files")
