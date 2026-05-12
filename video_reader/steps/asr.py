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


def _format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def run(paths: TaskPaths, settings: Settings) -> None:
    model = WhisperModel(
        settings.model_name,
        device=settings.device,
        compute_type=settings.compute_type,
    )
    segments, info = model.transcribe(str(paths.downsampled_video))
    duration = getattr(info, "duration", None)
    data = []
    for idx, segment in enumerate(segments, start=1):
        segment_model = AsrSegment(
            start=float(segment.start),
            end=float(segment.end),
            text=segment.text.strip(),
        )
        data.append(segment_model.model_dump(mode="json"))
        if isinstance(duration, int | float) and duration > 0:
            progress = min(100, int(segment_model.end / float(duration) * 100))
            print(
                f"[asr] 已识别 segment {idx}，进度约 {progress}% "
                f"({_format_timestamp(segment_model.end)} / {_format_timestamp(float(duration))})",
                flush=True,
            )
        else:
            print(
                f"[asr] 已识别 segment {idx} ({_format_timestamp(segment_model.start)}"
                f" -> {_format_timestamp(segment_model.end)})",
                flush=True,
            )
    tmp_path = paths.segments.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, paths.segments)
