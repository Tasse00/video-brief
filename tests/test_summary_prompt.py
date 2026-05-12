from video_reader.models import AsrSegment, Chunk
from video_reader.summary_prompt import build_summary_messages


def test_build_summary_messages_formats_chunks_in_order():
    chunks = [
        Chunk(
            idx=1,
            ts_start="00:00:00",
            ts_end="00:02:00",
            frames=[],
            asr_segments=[
                AsrSegment(start=0.0, end=5.0, text="这是开场介绍。"),
                AsrSegment(start=5.0, end=9.0, text="接着说明今天会讲什么。"),
            ],
            processed=True,
            chunk_description="介绍视频背景和接下来的主题。",
        ),
        Chunk(
            idx=2,
            ts_start="00:02:00",
            ts_end="00:04:00",
            frames=[],
            asr_segments=[AsrSegment(start=120.0, end=126.0, text="这一段开始解释核心方法。")],
            processed=True,
            chunk_description="进入主要方法说明，并开始展开步骤。",
        ),
    ]

    messages = build_summary_messages(chunks=chunks, input_video="/tmp/demo.mp4")

    assert messages[0]["role"] == "system"
    assert "总结整段视频的内容" in messages[0]["content"]
    assert "不要按 chunk 顺序机械拆章" in messages[0]["content"]

    assert messages[1]["role"] == "user"
    user_text = messages[1]["content"]
    assert "输入视频: /tmp/demo.mp4" in user_text
    assert "## Chunk 001" in user_text
    assert "时间范围: 00:00:00 - 00:02:00" in user_text
    assert "- [00:00:00 - 00:00:05] 这是开场介绍。" in user_text
    assert "- [00:00:05 - 00:00:09] 接着说明今天会讲什么。" in user_text
    assert "内容理解:\n介绍视频背景和接下来的主题。" in user_text
    assert "## Chunk 002" in user_text
    assert "## 总体摘要" in user_text
    assert "## 关键主题" in user_text
    assert "## 分章节内容" in user_text


def test_build_summary_messages_handles_empty_asr_segments():
    chunks = [
        Chunk(
            idx=3,
            ts_start="00:04:00",
            ts_end="00:06:00",
            frames=[],
            asr_segments=[],
            processed=True,
            chunk_description="这一段主要是承接前文，没有新的口播内容。",
        )
    ]

    messages = build_summary_messages(chunks=chunks, input_video="/tmp/demo.mp4")

    user_text = messages[1]["content"]
    assert "ASR:\n- 无" in user_text
    assert "内容理解:\n这一段主要是承接前文，没有新的口播内容。" in user_text
