"""
@file asr.py
@description Transcribes the downsampled task video into timestamped ASR segments.

Dependencies:
- Depends on `video_reader.config` for faster-whisper runtime settings.
- Depends on `video_reader.models` for ASR segment serialization.
- Depends on `video_reader.paths` for task artifact locations.
"""

import json
import os

from faster_whisper import WhisperModel

from video_reader.config import Settings
from video_reader.models import AsrSegment
from video_reader.paths import TaskPaths


def run(paths: TaskPaths, settings: Settings) -> None:
    model = WhisperModel(
        settings.model_name,
        device=settings.device,
        compute_type=settings.compute_type,
    )
    segments, _info = model.transcribe(str(paths.downsampled_video))
    data = [
        AsrSegment(start=float(segment.start), end=float(segment.end), text=segment.text.strip()).model_dump(
            mode="json"
        )
        for segment in segments
    ]
    tmp_path = paths.segments.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, paths.segments)
