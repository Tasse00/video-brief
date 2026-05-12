import base64
from pathlib import Path

from video_reader.models import AsrSegment, Chunk
from video_reader.vlm_prompt import build_messages


def test_build_messages_includes_context_asr_and_images(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "000000000.jpg").write_bytes(b"frame-0")
    (frames_dir / "000005000.jpg").write_bytes(b"frame-5")

    previous_chunk = Chunk(
        idx=1,
        ts_start="00:00:00",
        ts_end="00:02:00",
        frames=["000000000.jpg"],
        asr_segments=[],
        processed=True,
        chunk_description="画面主体:\n- 讲师正对镜头。\n",
    )
    current_chunk = Chunk(
        idx=2,
        ts_start="00:02:00",
        ts_end="00:04:00",
        frames=["000000000.jpg", "000005000.jpg"],
        asr_segments=[
            AsrSegment(start=120.0, end=126.0, text="大家现在看到的是编辑器界面"),
            AsrSegment(start=126.0, end=132.0, text="这里开始演示异步函数调用"),
        ],
    )

    messages = build_messages(
        frames_dir=frames_dir,
        previous_chunks=[previous_chunk],
        current_chunk=current_chunk,
    )

    assert messages[0]["role"] == "system"
    assert "重点描述画面" in messages[0]["content"]

    user_content = messages[1]["content"]
    assert user_content[0]["type"] == "text"
    assert "## 前文上下文" in user_content[0]["text"]
    assert "Chunk 001" in user_content[0]["text"]
    assert "画面主体:" in user_content[0]["text"]
    assert "## 当前处理目标" in user_content[0]["text"]
    assert "[00:02:00 - 00:02:06] 大家现在看到的是编辑器界面" in user_content[0]["text"]
    assert "[00:02:06 - 00:02:12] 这里开始演示异步函数调用" in user_content[0]["text"]
    assert len(user_content) == 3

    encoded_first = base64.b64encode(b"frame-0").decode("ascii")
    encoded_second = base64.b64encode(b"frame-5").decode("ascii")
    assert user_content[1]["image_url"]["url"] == f"data:image/jpeg;base64,{encoded_first}"
    assert user_content[2]["image_url"]["url"] == f"data:image/jpeg;base64,{encoded_second}"


def test_build_messages_without_previous_chunks_uses_empty_context(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "000000000.jpg").write_bytes(b"frame-0")

    current_chunk = Chunk(
        idx=1,
        ts_start="00:00:00",
        ts_end="00:02:00",
        frames=["000000000.jpg"],
        asr_segments=[],
    )

    messages = build_messages(frames_dir=frames_dir, previous_chunks=[], current_chunk=current_chunk)

    text_block = messages[1]["content"][0]["text"]
    assert "暂无前文上下文。" in text_block
    assert "无语音字幕。" in text_block
