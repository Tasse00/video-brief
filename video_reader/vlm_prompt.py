"""
@file vlm_prompt.py
@description Builds OpenAI-compatible multimodal messages for chunk-level VLM understanding.

Dependencies:
- Depends on `video_reader.models` for chunk and ASR segment data.
"""

import base64
from pathlib import Path
from typing import Any

from video_reader.models import AsrSegment, Chunk

SYSTEM_PROMPT = """你是一个视频理解助手。

你的任务是根据当前 chunk 的图片、语音字幕和前文上下文，生成当前 chunk 的内容理解。

输出必须严格使用下面的半结构化中文格式：
画面主体:
- 使用一条或多条中文短句描述主体人物、场景或界面。

关键视觉事件:
- 使用一条或多条中文短句描述这段画面发生的关键动作或变化。

画面文字与界面:
- 写出画面中可读的文字、代码、标题、按钮或界面元素；如果没有则写无明显可读文字。

与语音关系:
- 说明当前画面是在演示、补充还是仅作为语音背景。

上下文衔接:
- 说明这段内容与前文的延续关系；如果没有明显变化则直接说明延续上一段内容。

要求：
1. 重点描述画面中实际可见的人物、场景、操作、界面、物体和变化。
2. 不要大段重复字幕原文。
3. 不要输出 JSON。
4. 不要增加格式之外的前言、结尾或解释。
"""


def _format_hhmmss(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_asr_segments(segments: list[AsrSegment]) -> str:
    if not segments:
        return "无语音字幕。"
    return "\n".join(
        f"- [{_format_hhmmss(segment.start)} - {_format_hhmmss(segment.end)}] {segment.text}"
        for segment in segments
    )


def _format_previous_chunks(previous_chunks: list[Chunk]) -> str:
    if not previous_chunks:
        return "暂无前文上下文。"

    blocks: list[str] = []
    for chunk in previous_chunks:
        blocks.extend(
            [
                f"### Chunk {chunk.idx:03d}",
                f"时间范围: {chunk.ts_start} - {chunk.ts_end}",
                "内容理解:",
                chunk.chunk_description or "",
                "",
            ]
        )
    return "\n".join(blocks).strip()


def _image_data_url(frame_path: Path) -> str:
    encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_messages(
    frames_dir: Path,
    previous_chunks: list[Chunk],
    current_chunk: Chunk,
) -> list[dict[str, Any]]:
    text_block = "\n".join(
        [
            "## 前文上下文",
            _format_previous_chunks(previous_chunks),
            "",
            "## 当前处理目标",
            f"Chunk {current_chunk.idx:03d}",
            f"时间范围: {current_chunk.ts_start} - {current_chunk.ts_end}",
            "",
            "音频字幕:",
            _format_asr_segments(current_chunk.asr_segments),
            "",
            "请基于下面图片和上述上下文，输出当前 chunk 的内容理解。",
            "重点描述视觉信息，不要重复字幕原文。",
        ]
    )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": text_block}]
    for frame_name in current_chunk.frames:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(frames_dir / frame_name)},
            }
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
