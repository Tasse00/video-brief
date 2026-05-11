from pathlib import Path

from video_reader.models import ProcessingState, StepName, TaskState
from video_reader.pipeline import Pipeline, StepDefinition
from video_reader.state_store import StateStore


def test_pipeline_runs_from_first_incomplete_step_and_persists_each_step(tmp_path):
    store = StateStore(tmp_path)
    store.write(TaskState.create(input_video=Path("/tmp/input.mp4")))
    executed = []

    def make_runner(step):
        def runner(context):
            executed.append(step)
            state = context.state_store.read()
            assert state.status == ProcessingState.PROCESSING
            assert state.current_step == step

        return runner

    pipeline = Pipeline(
        [
            StepDefinition(StepName.DOWNSAMPLE, make_runner(StepName.DOWNSAMPLE)),
            StepDefinition(StepName.EXTRACT_FRAMES, make_runner(StepName.EXTRACT_FRAMES)),
        ]
    )

    pipeline.run(tmp_path)

    state = store.read()
    assert executed == [StepName.DOWNSAMPLE, StepName.EXTRACT_FRAMES]
    assert state.steps[StepName.DOWNSAMPLE] is True
    assert state.steps[StepName.EXTRACT_FRAMES] is True


def test_pipeline_records_failure_and_stops(tmp_path):
    store = StateStore(tmp_path)
    store.write(TaskState.create(input_video=Path("/tmp/input.mp4")))

    def fail(_context):
        raise RuntimeError("boom")

    pipeline = Pipeline([StepDefinition(StepName.DOWNSAMPLE, fail)])

    pipeline.run(tmp_path)

    state = store.read()
    assert state.status == ProcessingState.STOPPED
    assert state.current_step == StepName.DOWNSAMPLE
    assert state.steps[StepName.DOWNSAMPLE] is False
    assert state.stop_reason == "downsample failed: boom"
