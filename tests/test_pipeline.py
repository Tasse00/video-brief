from pathlib import Path

from video_reader.config import Settings
from video_reader.models import ProcessingState, StepName, TaskState
from video_reader.paths import TaskPaths
from video_reader.pipeline import Pipeline, PipelineContext, StepDefinition, default_steps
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


def test_pipeline_prints_step_progress(tmp_path, capsys):
    store = StateStore(tmp_path)
    store.write(TaskState.create(input_video=Path("/tmp/input.mp4")))

    pipeline = Pipeline(
        [
            StepDefinition(StepName.DOWNSAMPLE, lambda _context: None),
            StepDefinition(StepName.EXTRACT_FRAMES, lambda _context: None),
        ]
    )

    pipeline.run(tmp_path)

    output = capsys.readouterr().out
    assert "开始步骤: downsample" in output
    assert "完成步骤: downsample" in output
    assert "开始步骤: extract_frames" in output
    assert "完成步骤: extract_frames" in output


def test_default_process_chunk_step_uses_vlm_understanding(tmp_path, monkeypatch):
    store = StateStore(tmp_path)
    store.write(TaskState.create(input_video=Path("/tmp/input.mp4")))
    paths = TaskPaths(tmp_path)
    context = PipelineContext(paths=paths, state_store=store, settings=Settings(_env_file=None))
    called = {}

    def fake_run(received_paths, received_settings):
        called["task_dir"] = received_paths.task_dir
        called["model"] = received_settings.vlm_model

    monkeypatch.setattr("video_reader.pipeline.vlm_understanding.run", fake_run)

    process_step = next(step for step in default_steps() if step.name == StepName.PROCESS_CHUNKS)
    process_step.runner(context)

    assert called == {"task_dir": tmp_path, "model": "qwen2.5-vl"}


def test_default_summary_step_uses_summary_settings(tmp_path, monkeypatch):
    store = StateStore(tmp_path)
    store.write(TaskState.create(input_video=Path("/tmp/input.mp4")))
    paths = TaskPaths(tmp_path)
    context = PipelineContext(paths=paths, state_store=store, settings=Settings(_env_file=None))
    called = {}

    def fake_run(received_paths, input_video, received_settings):
        called["task_dir"] = received_paths.task_dir
        called["input_video"] = input_video
        called["model"] = received_settings.summary_model

    monkeypatch.setattr("video_reader.pipeline.summary.run", fake_run)

    summary_step = next(step for step in default_steps() if step.name == StepName.SUMMARY)
    summary_step.runner(context)

    assert called == {
        "task_dir": tmp_path,
        "input_video": "/tmp/input.mp4",
        "model": "gpt-4.1-mini",
    }
