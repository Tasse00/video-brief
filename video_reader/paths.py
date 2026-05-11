"""
@file paths.py
@description Centralizes file and directory paths inside a video understanding task directory.

Dependencies: none
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskPaths:
    task_dir: Path

    @property
    def state(self) -> Path:
        return self.task_dir / "state.json"

    @property
    def downsampled_video(self) -> Path:
        return self.task_dir / "downsampled.mp4"

    @property
    def segments(self) -> Path:
        return self.task_dir / "segments.json"

    @property
    def frames_dir(self) -> Path:
        return self.task_dir / "frames"

    @property
    def chunks_dir(self) -> Path:
        return self.task_dir / "chunks"

    @property
    def summary(self) -> Path:
        return self.task_dir / "video_summary.md"
