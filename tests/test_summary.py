import json

from video_reader.paths import TaskPaths
from video_reader.steps.summary import run


def test_summary_writes_markdown_report(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    (paths.chunks_dir / "000001.json").write_text(
        json.dumps(
            {
                "idx": 1,
                "ts_start": "00:00:00",
                "ts_end": "00:02:00",
                "frames": [],
                "asr_segments": [],
                "processed": True,
                "chunk_description": "未接入 VLM，本段包含 0 帧、0 条字幕。",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    run(paths, input_video="/tmp/input.mp4")

    content = paths.summary.read_text(encoding="utf-8")
    assert "# 视频理解报告" in content
    assert "输入视频: `/tmp/input.mp4`" in content
    assert "Chunk 数量: 1" in content
    assert "00:00:00 - 00:02:00" in content
