"""
@file summary_prompt.py
@description Builds summary-model prompt messages from processed chunks.

Dependencies:
- Depends on `video_reader.models` for chunk and ASR segment data.
"""

from video_reader.models import AsrSegment, Chunk


def _format_seconds(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_asr_segment(segment: AsrSegment) -> str:
    start = _format_seconds(segment.start)
    end = _format_seconds(segment.end)
    return f"- [{start} - {end}] {segment.text}"


def _format_chunk(chunk: Chunk) -> str:
    if chunk.asr_segments:
        asr_lines = "\n".join(_format_asr_segment(segment) for segment in chunk.asr_segments)
    else:
        asr_lines = "- 无"

    return (
        f"## Chunk {chunk.idx:03d}\n"
        f"时间范围: {chunk.ts_start} - {chunk.ts_end}\n\n"
        f"ASR:\n{asr_lines}\n\n"
        f"内容理解:\n{chunk.chunk_description}\n"
    )


def build_summary_messages(chunks: list[Chunk], input_video: str) -> list[dict[str, str]]:
    system = (
        "你是一个视频内容总结助手。你的任务是总结整段视频的内容，而不是重写原始 chunk 数据。"
        "请聚焦视频讲了什么，按主题或叙事推进归并章节，不要按 chunk 顺序机械拆章。"
        "输出必须是干净的 Markdown，不要输出 JSON，不要解释你的思考过程。"
    )

    chunk_blocks = "\n\n".join(_format_chunk(chunk) for chunk in chunks)
    user = (
        f"输入视频: {input_video}\n\n"
        "以下内容来自同一个视频的顺序化 chunk 理解结果。"
        "请基于这些内容输出一个最终总结，要求包含以下 Markdown 结构：\n\n"
        "## 总体摘要\n"
        "- 用 2-4 段概括整个视频的核心内容、主线和结论。\n\n"
        "## 关键主题\n"
        "- 输出 3-6 条关键主题。\n\n"
        "## 分章节内容\n"
        "- 输出 3-8 个章节。\n"
        "- 每章只回答这一部分主要讲了什么。\n\n"
        f"{chunk_blocks}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
