"""
@file downsample.py
@description Downsamples the input video with ffmpeg into the task directory.

Dependencies:
- Depends on `video_reader.paths` for task artifact locations.
"""

import subprocess
from pathlib import Path

from video_reader.paths import TaskPaths


def run(paths: TaskPaths, input_video: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        r"select=gt(scene\,0.2)+not(mod(n\,24)),scale=1280:-2",
        "-c:v",
        "libx264",
        "-crf",
        "28",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        str(paths.downsampled_video),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg downsample failed: {result.stderr.strip()}")
    if not paths.downsampled_video.exists() or paths.downsampled_video.stat().st_size == 0:
        raise RuntimeError("ffmpeg downsample produced no output file")
