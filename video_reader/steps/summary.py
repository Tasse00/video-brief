"""
@file summary.py
@description Generates a Markdown video summary from processed chunk files.

Dependencies:
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk and report file locations.
"""

import os

from video_reader.models import Chunk
from video_reader.paths import TaskPaths


def run(paths: TaskPaths, input_video: str) -> None:
    chunks = [
        Chunk.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(paths.chunks_dir.glob("*.json"))
    ]
    if not chunks:
        raise RuntimeError("summary found no chunk files")
    if any(not chunk.processed or not chunk.chunk_description for chunk in chunks):
        raise RuntimeError("summary requires all chunks to be processed")

    lines = [
        "# 视频理解报告",
        "",
        f"输入视频: `{input_video}`",
        f"Chunk 数量: {len(chunks)}",
        "",
        "## Chunk 概览",
        "",
    ]
    for chunk in chunks:
        lines.extend(
            [
                f"### Chunk {chunk.idx:06d}",
                "",
                f"时间范围: {chunk.ts_start} - {chunk.ts_end}",
                "",
                chunk.chunk_description or "",
                "",
            ]
        )

    tmp_path = paths.summary.with_suffix(".md.tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_path, paths.summary)
