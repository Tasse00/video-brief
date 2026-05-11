"""
@file state_store.py
@description Reads and writes task state with atomic JSON replacement and step transitions.

Dependencies:
- Depends on `video_reader.models` for persisted task state models.
- Depends on `video_reader.paths` for task state file location.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from video_reader.models import ProcessingState, StepName, TaskState
from video_reader.paths import TaskPaths


class StateStore:
    def __init__(self, task_dir: Path) -> None:
        self.paths = TaskPaths(task_dir)

    def read(self) -> TaskState:
        return TaskState.model_validate_json(self.paths.state.read_text(encoding="utf-8"))

    def write(self, state: TaskState) -> None:
        self.paths.task_dir.mkdir(parents=True, exist_ok=True)
        state.updated_at = datetime.now().astimezone()
        data = state.model_dump(mode="json")
        tmp_path = self.paths.state.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.paths.state)

    def mark_step_running(self, step: StepName) -> None:
        state = self.read()
        state.status = ProcessingState.PROCESSING
        state.current_step = step
        state.stop_reason = None
        self.write(state)

    def mark_step_complete(self, step: StepName) -> None:
        state = self.read()
        state.steps[step] = True
        state.current_step = None
        state.stop_reason = None
        state.status = ProcessingState.FINISHED if state.all_steps_complete() else ProcessingState.PENDING
        self.write(state)

    def mark_step_failed(self, step: StepName, reason: str) -> None:
        state = self.read()
        state.status = ProcessingState.STOPPED
        state.current_step = step
        state.stop_reason = reason
        state.steps[step] = False
        self.write(state)
