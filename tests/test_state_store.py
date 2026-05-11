from pathlib import Path

from video_reader.models import ProcessingState, StepName, TaskState
from video_reader.state_store import StateStore


def test_state_store_round_trips_json(tmp_path):
    store = StateStore(tmp_path)
    state = TaskState.create(input_video=Path("/tmp/input.mp4"))

    store.write(state)
    loaded = store.read()

    assert loaded.input_video == Path("/tmp/input.mp4")
    assert loaded.status == ProcessingState.PENDING


def test_mark_step_running_and_complete(tmp_path):
    store = StateStore(tmp_path)
    store.write(TaskState.create(input_video=Path("/tmp/input.mp4")))

    store.mark_step_running(StepName.DOWNSAMPLE)
    running = store.read()
    assert running.status == ProcessingState.PROCESSING
    assert running.current_step == StepName.DOWNSAMPLE

    store.mark_step_complete(StepName.DOWNSAMPLE)
    complete = store.read()
    assert complete.status == ProcessingState.PENDING
    assert complete.current_step is None
    assert complete.steps[StepName.DOWNSAMPLE] is True


def test_mark_step_failed_preserves_failed_step(tmp_path):
    store = StateStore(tmp_path)
    store.write(TaskState.create(input_video=Path("/tmp/input.mp4")))

    store.mark_step_failed(StepName.ASR, "asr failed: boom")
    failed = store.read()

    assert failed.status == ProcessingState.STOPPED
    assert failed.current_step == StepName.ASR
    assert failed.stop_reason == "asr failed: boom"
    assert failed.steps[StepName.ASR] is False
