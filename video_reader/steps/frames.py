"""
@file frames.py
@description Extracts timestamp-named JPEG frames from the downsampled task video.

Dependencies:
- Depends on `video_reader.paths` for task artifact locations.
"""

import shutil
import subprocess

from video_reader.paths import TaskPaths


def run(paths: TaskPaths, frame_interval_seconds: int) -> None:
    if paths.frames_dir.exists():
        shutil.rmtree(paths.frames_dir)
    paths.frames_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = paths.frames_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(raw_dir / "%06d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(paths.downsampled_video),
        "-vf",
        f"fps=1/{frame_interval_seconds}",
        output_pattern,
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {result.stderr.strip()}")

    raw_frame_paths = sorted(raw_dir.glob("*.jpg"))
    if not raw_frame_paths:
        raise RuntimeError("ffmpeg frame extraction produced no frames")

    for index, raw_frame_path in enumerate(raw_frame_paths):
        timestamp_ms = index * frame_interval_seconds * 1000
        raw_frame_path.replace(paths.frames_dir / f"{timestamp_ms:09d}.jpg")
    shutil.rmtree(raw_dir)
