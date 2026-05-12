"""
@file summary.py
@description Generates a Markdown video summary by calling a configured summary model on processed chunks.

Dependencies:
- Depends on `video_reader.config` for summary model settings.
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk and report file locations.
- Depends on `video_reader.summary_prompt` for summary prompt construction.
- Depends on `video_reader.vlm_client` for OpenAI-compatible chat completions.
"""

import os

from video_reader.config import Settings
from video_reader.models import Chunk
from video_reader.paths import TaskPaths
from video_reader.summary_prompt import build_summary_messages
from video_reader.vlm_client import VlmClient


def run(paths: TaskPaths, input_video: str, settings: Settings) -> None:
    chunks = [
        Chunk.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(paths.chunks_dir.glob("*.json"))
    ]
    if not chunks:
        raise RuntimeError("summary found no chunk files")
    if any(not chunk.processed or not chunk.chunk_description for chunk in chunks):
        raise RuntimeError("summary requires all chunks to be processed")

    messages = build_summary_messages(chunks=chunks, input_video=input_video)
    client = VlmClient(
        base_url=settings.summary_base_url,
        model=settings.summary_model,
        timeout_seconds=settings.summary_timeout_seconds,
        api_key=settings.summary_api_key,
    )
    body = client.complete(messages)
    if not body.strip():
        raise RuntimeError("summary returned empty text")

    lines = ["# 视频总结报告", "", body]
    tmp_path = paths.summary.with_suffix(".md.tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_path, paths.summary)
