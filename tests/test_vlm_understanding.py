import json
from pathlib import Path

import pytest

from video_reader.config import Settings
from video_reader.paths import TaskPaths
from video_reader.steps.vlm_understanding import run


def _write_chunk(path: Path, *, idx: int, processed: bool, chunk_description: str | None) -> None:
    path.write_text(
        json.dumps(
            {
                "idx": idx,
                "ts_start": f"00:0{idx - 1}:00",
                "ts_end": f"00:0{idx}:00",
                "frames": [f"{(idx - 1) * 5000:09d}.jpg"],
                "asr_segments": [{"start": float((idx - 1) * 60), "end": float(idx * 60), "text": f"segment-{idx}"}],
                "processed": processed,
                "chunk_description": chunk_description,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_run_resets_non_contiguous_tail_and_reprocesses_from_first_gap(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.frames_dir.mkdir(parents=True)
    (paths.frames_dir / "000000000.jpg").write_bytes(b"frame-1")
    (paths.frames_dir / "000005000.jpg").write_bytes(b"frame-2")
    (paths.frames_dir / "000010000.jpg").write_bytes(b"frame-3")
    paths.chunks_dir.mkdir(parents=True)

    _write_chunk(paths.chunks_dir / "000001.json", idx=1, processed=True, chunk_description="desc-1")
    _write_chunk(paths.chunks_dir / "000002.json", idx=2, processed=False, chunk_description=None)
    _write_chunk(paths.chunks_dir / "000003.json", idx=3, processed=True, chunk_description="stale-3")

    built_contexts = []
    described = []

    def fake_build_messages(frames_dir, previous_chunks, current_chunk):
        built_contexts.append([chunk.idx for chunk in previous_chunks])
        return [{"role": "system", "content": f"chunk-{current_chunk.idx}"}]

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def describe_chunk(self, messages):
            described.append(messages[0]["content"])
            return f"generated-{len(described)}"

    monkeypatch.setattr("video_reader.steps.vlm_understanding.build_messages", fake_build_messages)
    monkeypatch.setattr("video_reader.steps.vlm_understanding.VlmClient", FakeClient)

    run(paths, Settings(_env_file=None))

    chunk_1 = json.loads((paths.chunks_dir / "000001.json").read_text(encoding="utf-8"))
    chunk_2 = json.loads((paths.chunks_dir / "000002.json").read_text(encoding="utf-8"))
    chunk_3 = json.loads((paths.chunks_dir / "000003.json").read_text(encoding="utf-8"))

    assert chunk_1["processed"] is True
    assert chunk_1["chunk_description"] == "desc-1"
    assert chunk_2["processed"] is True
    assert chunk_2["chunk_description"] == "generated-1"
    assert chunk_3["processed"] is True
    assert chunk_3["chunk_description"] == "generated-2"
    assert built_contexts == [[1], [1, 2]]
    assert described == ["chunk-2", "chunk-3"]


def test_run_stops_after_first_failed_chunk(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.frames_dir.mkdir(parents=True)
    (paths.frames_dir / "000000000.jpg").write_bytes(b"frame-1")
    (paths.frames_dir / "000005000.jpg").write_bytes(b"frame-2")
    paths.chunks_dir.mkdir(parents=True)

    _write_chunk(paths.chunks_dir / "000001.json", idx=1, processed=False, chunk_description=None)
    _write_chunk(paths.chunks_dir / "000002.json", idx=2, processed=False, chunk_description=None)

    def fake_build_messages(frames_dir, previous_chunks, current_chunk):
        return [{"role": "system", "content": f"chunk-{current_chunk.idx}"}]

    class FailingClient:
        def __init__(self, **kwargs):
            pass

        def describe_chunk(self, messages):
            raise RuntimeError(f"boom {messages[0]['content']}")

    monkeypatch.setattr("video_reader.steps.vlm_understanding.build_messages", fake_build_messages)
    monkeypatch.setattr("video_reader.steps.vlm_understanding.VlmClient", FailingClient)

    with pytest.raises(RuntimeError, match="chunk 1"):
        run(paths, Settings(_env_file=None))

    chunk_1 = json.loads((paths.chunks_dir / "000001.json").read_text(encoding="utf-8"))
    chunk_2 = json.loads((paths.chunks_dir / "000002.json").read_text(encoding="utf-8"))
    assert chunk_1["processed"] is False
    assert chunk_1["chunk_description"] is None
    assert chunk_2["processed"] is False
    assert chunk_2["chunk_description"] is None


def test_run_requires_chunk_files(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="found no chunk files"):
        run(paths, Settings(_env_file=None))
