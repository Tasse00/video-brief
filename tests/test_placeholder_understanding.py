import json

from video_reader.paths import TaskPaths
from video_reader.steps.placeholder_understanding import run


def test_placeholder_understanding_marks_chunks_processed(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    chunk_path = paths.chunks_dir / "000001.json"
    chunk_path.write_text(
        json.dumps(
            {
                "idx": 1,
                "ts_start": "00:00:00",
                "ts_end": "00:02:00",
                "frames": ["000000000.jpg", "000005000.jpg"],
                "asr_segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
                "processed": False,
                "chunk_description": None,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    run(paths)

    data = json.loads(chunk_path.read_text(encoding="utf-8"))
    assert data["processed"] is True
    assert data["chunk_description"] == "未接入 VLM，本段包含 2 帧、1 条字幕。"
