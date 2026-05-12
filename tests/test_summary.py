import json

import pytest

from video_reader.config import Settings
from video_reader.paths import TaskPaths
from video_reader.steps.summary import run


def _write_chunk(path, *, idx, processed, chunk_description, asr_segments):
    path.write_text(
        json.dumps(
            {
                "idx": idx,
                "ts_start": "00:00:00",
                "ts_end": "00:02:00",
                "frames": [],
                "asr_segments": asr_segments,
                "processed": processed,
                "chunk_description": chunk_description,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_summary_calls_model_and_writes_markdown_report(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    _write_chunk(
        paths.chunks_dir / "000001.json",
        idx=1,
        processed=True,
        chunk_description="介绍视频主题。",
        asr_segments=[{"start": 0.0, "end": 4.0, "text": "这段视频主要介绍项目目标。"}],
    )

    built = {}

    def fake_build_summary_messages(chunks, input_video):
        built["chunk_count"] = len(chunks)
        built["input_video"] = input_video
        return [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}]

    class FakeClient:
        def __init__(self, **kwargs):
            built["client"] = kwargs

        def complete(self, messages):
            built["messages"] = messages
            return "## 总体摘要\n这是总结正文。\n\n## 关键主题\n- 主题 A\n\n## 分章节内容\n### 章节 1：开场\n内容。"

    monkeypatch.setattr("video_reader.steps.summary.build_summary_messages", fake_build_summary_messages)
    monkeypatch.setattr("video_reader.steps.summary.VlmClient", FakeClient)

    run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))

    content = paths.summary.read_text(encoding="utf-8")
    assert content.startswith("# 视频总结报告\n\n## 总体摘要")
    assert "这是总结正文。" in content
    assert built["chunk_count"] == 1
    assert built["input_video"] == "/tmp/input.mp4"
    assert built["client"]["model"] == "gpt-4.1-mini"
    assert built["messages"] == [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}]


def test_summary_requires_all_chunks_processed(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    _write_chunk(
        paths.chunks_dir / "000001.json",
        idx=1,
        processed=False,
        chunk_description=None,
        asr_segments=[],
    )

    with pytest.raises(RuntimeError, match="all chunks to be processed"):
        run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))


def test_summary_requires_chunk_files(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="found no chunk files"):
        run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))


def test_summary_rejects_empty_model_output(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    _write_chunk(
        paths.chunks_dir / "000001.json",
        idx=1,
        processed=True,
        chunk_description="介绍视频主题。",
        asr_segments=[],
    )

    monkeypatch.setattr(
        "video_reader.steps.summary.build_summary_messages",
        lambda chunks, input_video: [{"role": "system", "content": "system"}],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def complete(self, messages):
            return "   "

    monkeypatch.setattr("video_reader.steps.summary.VlmClient", FakeClient)

    with pytest.raises(RuntimeError, match="empty text"):
        run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))
