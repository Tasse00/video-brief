"""
@file pipeline.py
@description Orchestrates fixed-order task steps and persists state after each step.

Dependencies:
- Depends on `video_reader.config` for runtime settings.
- Depends on `video_reader.models` for step names and task state.
- Depends on `video_reader.paths` for task artifact locations.
- Depends on `video_reader.state_store` for state transitions.
- Depends on `video_reader.steps` modules for concrete pipeline step implementations.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from video_reader.config import Settings
from video_reader.models import ProcessingState, StepName
from video_reader.paths import TaskPaths
from video_reader.state_store import StateStore
from video_reader.steps import asr, chunks, downsample, frames, summary, vlm_understanding


@dataclass(frozen=True)
class PipelineContext:
    paths: TaskPaths
    state_store: StateStore
    settings: Settings


StepRunner = Callable[[PipelineContext], None]


@dataclass(frozen=True)
class StepDefinition:
    name: StepName
    runner: StepRunner


def default_steps() -> list[StepDefinition]:
    return [
        StepDefinition(
            StepName.DOWNSAMPLE,
            lambda context: downsample.run(context.paths, context.state_store.read().input_video),
        ),
        StepDefinition(
            StepName.EXTRACT_FRAMES,
            lambda context: frames.run(context.paths, context.settings.frame_interval_seconds),
        ),
        StepDefinition(StepName.ASR, lambda context: asr.run(context.paths, context.settings)),
        StepDefinition(
            StepName.MAKE_CHUNKS,
            lambda context: chunks.run(context.paths, context.settings.chunk_duration_seconds),
        ),
        StepDefinition(
            StepName.PROCESS_CHUNKS,
            lambda context: vlm_understanding.run(context.paths, context.settings),
        ),
        StepDefinition(
            StepName.SUMMARY,
            lambda context: summary.run(
                context.paths,
                str(context.state_store.read().input_video),
                context.settings,
            ),
        ),
    ]


class Pipeline:
    def __init__(self, steps: list[StepDefinition] | None = None, settings: Settings | None = None) -> None:
        self.steps = steps if steps is not None else default_steps()
        self.settings = settings if settings is not None else Settings()

    def run(self, task_dir: Path) -> None:
        state_store = StateStore(task_dir)
        paths = TaskPaths(task_dir)
        context = PipelineContext(paths=paths, state_store=state_store, settings=self.settings)
        state = state_store.read()

        if state.status == ProcessingState.FINISHED:
            return

        incomplete = state.first_incomplete_step()
        if incomplete is None:
            return

        should_run = False
        for definition in self.steps:
            if definition.name == incomplete:
                should_run = True
            if not should_run:
                continue

            try:
                state_store.mark_step_running(definition.name)
                print(f"[pipeline] 开始步骤: {definition.name.value}", flush=True)
                definition.runner(context)
                state_store.mark_step_complete(definition.name)
                print(f"[pipeline] 完成步骤: {definition.name.value}", flush=True)
            except KeyboardInterrupt:
                print(f"[pipeline] 步骤中断: {definition.name.value}", flush=True)
                state_store.mark_step_failed(definition.name, f"{definition.name.value} interrupted")
                return
            except Exception as exc:
                print(f"[pipeline] 步骤失败: {definition.name.value} ({exc})", flush=True)
                state_store.mark_step_failed(definition.name, f"{definition.name.value} failed: {exc}")
                return
