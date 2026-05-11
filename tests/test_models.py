from pathlib import Path

from video_reader.models import AsrSegment, Chunk, ProcessingState, StepName, TaskState


def test_task_state_defaults():
    state = TaskState.create(input_video=Path("/tmp/input.mp4"))

    assert state.input_video == Path("/tmp/input.mp4")
    assert state.status == ProcessingState.PENDING
    assert state.current_step is None
    assert state.stop_reason is None
    assert state.steps[StepName.DOWNSAMPLE] is False
    assert state.steps[StepName.SUMMARY] is False


def test_chunk_serializes_as_expected():
    chunk = Chunk(
        idx=1,
        ts_start="00:00:00",
        ts_end="00:02:00",
        frames=["000000000.jpg"],
        asr_segments=[AsrSegment(start=0.0, end=1.25, text="hello")],
    )

    data = chunk.model_dump(mode="json")

    assert data["processed"] is False
    assert data["chunk_description"] is None
    assert data["asr_segments"][0]["start"] == 0.0
