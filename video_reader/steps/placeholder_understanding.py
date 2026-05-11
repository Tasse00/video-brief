"""
@file placeholder_understanding.py
@description Writes transparent placeholder descriptions into chunk files before VLM integration exists.

Dependencies:
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk file locations.
"""

import json
import os
from pathlib import Path

from video_reader.models import Chunk
from video_reader.paths import TaskPaths


def _write_chunk_atomic(path: Path, chunk: Chunk) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def run(paths: TaskPaths) -> None:
    chunk_paths = sorted(paths.chunks_dir.glob("*.json"))
    if not chunk_paths:
        raise RuntimeError("process_chunks found no chunk files")

    for path in chunk_paths:
        chunk = Chunk.model_validate_json(path.read_text(encoding="utf-8"))
        chunk.processed = True
        chunk.chunk_description = (
            f"未接入 VLM，本段包含 {len(chunk.frames)} 帧、{len(chunk.asr_segments)} 条字幕。"
        )
        _write_chunk_atomic(path, chunk)
