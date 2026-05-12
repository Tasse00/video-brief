"""
@file vlm_understanding.py
@description Processes chunk files sequentially with a remote VLM and rewrites tail chunks from the first unfinished gap.

Dependencies:
- Depends on `video_reader.config` for VLM runtime settings.
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk and frame locations.
- Depends on `video_reader.vlm_client` for remote VLM requests.
- Depends on `video_reader.vlm_prompt` for multimodal prompt construction.
"""

import json
import os
from pathlib import Path

from video_reader.config import Settings
from video_reader.models import Chunk
from video_reader.paths import TaskPaths
from video_reader.vlm_client import VlmClient
from video_reader.vlm_prompt import build_messages


def _write_chunk_atomic(path: Path, chunk: Chunk) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _load_chunk(path: Path) -> Chunk:
    return Chunk.model_validate_json(path.read_text(encoding="utf-8"))


def _completed_prefix_length(chunk_paths: list[Path]) -> int:
    prefix = 0
    for path in chunk_paths:
        chunk = _load_chunk(path)
        if not chunk.processed or not chunk.chunk_description:
            break
        prefix += 1
    return prefix


def _reset_chunk(path: Path) -> None:
    chunk = _load_chunk(path)
    chunk.processed = False
    chunk.chunk_description = None
    _write_chunk_atomic(path, chunk)


def _previous_chunks(chunk_paths: list[Path], current_index: int, count: int) -> list[Chunk]:
    if count == 0:
        return []
    start = max(0, current_index - count)
    return [_load_chunk(path) for path in chunk_paths[start:current_index]]


def run(paths: TaskPaths, settings: Settings) -> None:
    chunk_paths = sorted(paths.chunks_dir.glob("*.json"))
    if not chunk_paths:
        raise RuntimeError("process_chunks found no chunk files")

    prefix_length = _completed_prefix_length(chunk_paths)
    for path in chunk_paths[prefix_length:]:
        _reset_chunk(path)

    client = VlmClient(
        base_url=settings.vlm_base_url,
        model=settings.vlm_model,
        timeout_seconds=settings.vlm_timeout_seconds,
        api_key=settings.vlm_api_key,
    )

    total_chunks = len(chunk_paths)
    for index, path in enumerate(chunk_paths):
        chunk = _load_chunk(path)
        if index < prefix_length:
            print(f"[process_chunks] 跳过已完成 chunk {index + 1}/{total_chunks}: {path.stem}", flush=True)
            continue

        print(f"[process_chunks] 处理 chunk {index + 1}/{total_chunks}: {path.stem}", flush=True)
        previous_chunks = _previous_chunks(chunk_paths, index, settings.vlm_previous_chunk_count)
        messages = build_messages(
            frames_dir=paths.frames_dir,
            previous_chunks=previous_chunks,
            current_chunk=chunk,
        )

        try:
            chunk.chunk_description = client.describe_chunk(messages)
        except Exception as exc:
            raise RuntimeError(f"chunk {chunk.idx} failed: {exc}") from exc

        chunk.processed = True
        _write_chunk_atomic(path, chunk)
