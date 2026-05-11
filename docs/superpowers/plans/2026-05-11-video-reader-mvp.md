# Video Reader MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first usable Video Reader CLI that creates an explicit task directory, runs a resumable file-based pipeline, performs real local video preprocessing and ASR, and generates placeholder chunk/report output.

**Architecture:** Implement a focused `video_reader` package with Typer at the CLI boundary, Pydantic models for persisted JSON files, a `StateStore` for atomic state writes, and a fixed-order `Pipeline` for step orchestration. Each processing step lives in `video_reader/steps/` and owns its inputs, outputs, minimal validation, and overwrite behavior.

**Tech Stack:** Python 3.13, Typer, Pydantic v2, pydantic-settings, faster-whisper, ffmpeg/ffprobe subprocess calls, pytest, uv.

---

## Source Spec

Implement the approved design in:

- `docs/superpowers/specs/2026-05-11-video-reader-mvp-design.md`

The implementation must respect the repository instructions:

- User-facing communication and README documentation are Chinese.
- Production `.py` files must start with the required English file header comment.
- Root `README.md`, module `README.md`, and `.py` file headers must be checked before completion.

## Scope Check

The spec covers one cohesive MVP: task directory lifecycle, state persistence, fixed pipeline orchestration, local media steps, placeholder understanding, and docs. It does not need to be split into multiple implementation plans because every task contributes to a single working CLI and can be tested within one repo.

## File Structure

Create or modify these files:

- Modify `pyproject.toml`: project description, console script entrypoint, pytest dev dependency.
- Modify `main.py`: delegate to the Typer CLI so existing `python main.py` remains useful.
- Create `.env.example`: all runtime environment variables with Chinese comments.
- Create `video_reader/__init__.py`: package metadata.
- Create `video_reader/README.md`: module responsibilities, public interface, internal structure, dependencies.
- Create `video_reader/cli.py`: Typer command definitions for `init`, `run`, `status`, `report`.
- Create `video_reader/config.py`: `pydantic-settings` configuration.
- Create `video_reader/models.py`: persisted state, ASR segment, and chunk models.
- Create `video_reader/paths.py`: task directory path helper.
- Create `video_reader/state_store.py`: atomic JSON read/write and state transitions.
- Create `video_reader/pipeline.py`: fixed step order orchestration.
- Create `video_reader/steps/__init__.py`: step package exports.
- Create `video_reader/steps/README.md`: step inputs, outputs, dependencies.
- Create `video_reader/steps/downsample.py`: ffmpeg downsample step.
- Create `video_reader/steps/frames.py`: ffmpeg frame extraction step.
- Create `video_reader/steps/asr.py`: faster-whisper ASR step.
- Create `video_reader/steps/chunks.py`: video duration lookup and fixed-window chunk creation.
- Create `video_reader/steps/placeholder_understanding.py`: placeholder chunk descriptions.
- Create `video_reader/steps/summary.py`: Markdown summary generation.
- Create `tests/test_models.py`: model serialization tests.
- Create `tests/test_paths.py`: path helper tests.
- Create `tests/test_state_store.py`: atomic state and transition tests.
- Create `tests/test_chunks.py`: timestamp, frame assignment, ASR assignment, and video coverage tests.
- Create `tests/test_placeholder_understanding.py`: placeholder chunk processing tests.
- Create `tests/test_summary.py`: Markdown summary tests.
- Create `tests/test_pipeline.py`: orchestration and failure persistence tests.
- Create `tests/test_cli.py`: init/status/report command tests.
- Create `tests/test_media_steps.py`: subprocess command construction and ASR adapter tests using mocks.
- Modify `README.md`: Chinese project intro, quick start, module list.

## Implementation Tasks

### Task 1: Project Packaging And Test Harness

**Files:**
- Modify: `pyproject.toml`
- Modify: `main.py`
- Create: `.env.example`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write the failing CLI smoke test**

Create `tests/test_cli.py` with this content:

```python
from typer.testing import CliRunner

from video_reader.cli import app


def test_cli_help_shows_commands():
    runner = CliRunner()

    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "init" in result.output
    assert "run" in result.output
    assert "status" in result.output
    assert "report" in result.output
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
uv run pytest tests/test_cli.py::test_cli_help_shows_commands -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'video_reader'`.

- [ ] **Step 3: Add pytest and the console entrypoint**

Modify `pyproject.toml` so it contains:

```toml
[project]
name = "video-reader"
version = "0.1.0"
description = "CLI tool for understanding local video content through a resumable file-based pipeline"
readme = "README.md"
requires-python = ">=3.13"
dependencies = [
    "faster-whisper>=1.2.1",
    "pydantic>=2.13.4",
    "pydantic-settings>=2.14.1",
    "typer[all]>=0.25.1",
]

[project.scripts]
video-reader = "video_reader.cli:main"

[dependency-groups]
dev = [
    "pytest>=8.4.0",
]
```

Run:

```bash
uv sync
```

Expected: command exits with code 0 and updates `uv.lock`.

- [ ] **Step 4: Create the minimal CLI package**

Create `video_reader/__init__.py`:

```python
"""
@file __init__.py
@description Exposes package metadata for the video_reader package.

Dependencies: none
"""

__version__ = "0.1.0"
```

Create `video_reader/cli.py`:

```python
"""
@file cli.py
@description Defines the Typer command line interface for Video Reader.

Dependencies: none
"""

import typer

app = typer.Typer(help="Understand local videos with a resumable file-based pipeline.")


@app.command()
def init(input_video: str, output: str = typer.Option(..., "--output", "-o")) -> None:
    typer.echo(f"init {input_video} -> {output}")


@app.command()
def run(task_dir: str) -> None:
    typer.echo(f"run {task_dir}")


@app.command()
def status(task_dir: str) -> None:
    typer.echo(f"status {task_dir}")


@app.command()
def report(task_dir: str) -> None:
    typer.echo(f"report {task_dir}")


def main() -> None:
    app()
```

Modify `main.py`:

```python
"""
@file main.py
@description Provides a script entrypoint that delegates to the Video Reader CLI.

Dependencies:
- Depends on `video_reader.cli` for the Typer application entrypoint.
"""

from video_reader.cli import main


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Create `.env.example` with documented variables**

Create `.env.example`:

```env
# faster-whisper 模型名称。可选值包括 tiny、base、small、medium、large-v3；默认使用 large-v3 以优先保证识别质量。
MODEL_NAME=large-v3

# faster-whisper 推理设备。CPU 环境使用 cpu；NVIDIA GPU 环境可使用 cuda。
DEVICE=cpu

# faster-whisper 计算精度。Apple Silicon / CPU 推荐 int8；NVIDIA GPU 推荐 float16。
COMPUTE_TYPE=int8

# 抽帧间隔，单位为秒。默认每 5 秒抽取 1 帧。
FRAME_INTERVAL_SECONDS=5

# Chunk 固定时间窗口长度，单位为秒。默认每 120 秒生成一个 chunk。
CHUNK_DURATION_SECONDS=120
```

- [ ] **Step 6: Run the smoke test**

Run:

```bash
uv run pytest tests/test_cli.py::test_cli_help_shows_commands -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock main.py .env.example video_reader/__init__.py video_reader/cli.py tests/test_cli.py
git commit -m "feat: add cli package entrypoint"
```

### Task 2: Core Models, Paths, And State Store

**Files:**
- Create: `video_reader/models.py`
- Create: `video_reader/paths.py`
- Create: `video_reader/state_store.py`
- Create: `tests/test_models.py`
- Create: `tests/test_paths.py`
- Create: `tests/test_state_store.py`

- [ ] **Step 1: Write model tests**

Create `tests/test_models.py`:

```python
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
```

- [ ] **Step 2: Write path tests**

Create `tests/test_paths.py`:

```python
from pathlib import Path

from video_reader.paths import TaskPaths


def test_task_paths_are_under_task_dir():
    paths = TaskPaths(Path("/tmp/task"))

    assert paths.state == Path("/tmp/task/state.json")
    assert paths.downsampled_video == Path("/tmp/task/downsampled.mp4")
    assert paths.segments == Path("/tmp/task/segments.json")
    assert paths.frames_dir == Path("/tmp/task/frames")
    assert paths.chunks_dir == Path("/tmp/task/chunks")
    assert paths.summary == Path("/tmp/task/video_summary.md")
```

- [ ] **Step 3: Write state store tests**

Create `tests/test_state_store.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_models.py tests/test_paths.py tests/test_state_store.py -v
```

Expected: FAIL with missing modules or missing classes.

- [ ] **Step 5: Implement models**

Create `video_reader/models.py`:

```python
"""
@file models.py
@description Defines persisted data models for task state, ASR segments, and chunks.

Dependencies: none
"""

from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class StepName(StrEnum):
    DOWNSAMPLE = "downsample"
    EXTRACT_FRAMES = "extract_frames"
    ASR = "asr"
    MAKE_CHUNKS = "make_chunks"
    PROCESS_CHUNKS = "process_chunks"
    SUMMARY = "summary"


STEP_ORDER: tuple[StepName, ...] = (
    StepName.DOWNSAMPLE,
    StepName.EXTRACT_FRAMES,
    StepName.ASR,
    StepName.MAKE_CHUNKS,
    StepName.PROCESS_CHUNKS,
    StepName.SUMMARY,
)


class ProcessingState(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    STOPPED = "stopped"
    FINISHED = "finished"


class TaskState(BaseModel):
    model_config = ConfigDict(use_enum_values=False)

    input_video: Path
    status: ProcessingState
    created_at: datetime
    updated_at: datetime
    current_step: StepName | None = None
    stop_reason: str | None = None
    steps: dict[StepName, bool] = Field(default_factory=dict)

    @classmethod
    def create(cls, input_video: Path) -> "TaskState":
        now = datetime.now().astimezone()
        return cls(
            input_video=input_video,
            status=ProcessingState.PENDING,
            created_at=now,
            updated_at=now,
            steps={step: False for step in STEP_ORDER},
        )

    def first_incomplete_step(self) -> StepName | None:
        for step in STEP_ORDER:
            if not self.steps.get(step, False):
                return step
        return None

    def all_steps_complete(self) -> bool:
        return self.first_incomplete_step() is None


class AsrSegment(BaseModel):
    start: float
    end: float
    text: str


class Chunk(BaseModel):
    idx: int
    ts_start: str
    ts_end: str
    frames: list[str]
    asr_segments: list[AsrSegment]
    processed: bool = False
    chunk_description: str | None = None
```

- [ ] **Step 6: Implement paths**

Create `video_reader/paths.py`:

```python
"""
@file paths.py
@description Centralizes file and directory paths inside a video understanding task directory.

Dependencies: none
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskPaths:
    task_dir: Path

    @property
    def state(self) -> Path:
        return self.task_dir / "state.json"

    @property
    def downsampled_video(self) -> Path:
        return self.task_dir / "downsampled.mp4"

    @property
    def segments(self) -> Path:
        return self.task_dir / "segments.json"

    @property
    def frames_dir(self) -> Path:
        return self.task_dir / "frames"

    @property
    def chunks_dir(self) -> Path:
        return self.task_dir / "chunks"

    @property
    def summary(self) -> Path:
        return self.task_dir / "video_summary.md"
```

- [ ] **Step 7: Implement state store**

Create `video_reader/state_store.py`:

```python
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
```

- [ ] **Step 8: Run tests**

Run:

```bash
uv run pytest tests/test_models.py tests/test_paths.py tests/test_state_store.py -v
```

Expected: PASS.

- [ ] **Step 9: Commit**

```bash
git add video_reader/models.py video_reader/paths.py video_reader/state_store.py tests/test_models.py tests/test_paths.py tests/test_state_store.py
git commit -m "feat: add task state persistence"
```

### Task 3: Configuration And Task Initialization

**Files:**
- Create: `video_reader/config.py`
- Modify: `video_reader/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Extend CLI tests for init and status**

Append to `tests/test_cli.py`:

```python
from pathlib import Path


def test_init_creates_task_state(tmp_path):
    runner = CliRunner()
    input_video = tmp_path / "input.mp4"
    task_dir = tmp_path / "task"
    input_video.write_bytes(b"video")

    result = runner.invoke(app, ["init", str(input_video), "-o", str(task_dir)])

    assert result.exit_code == 0
    assert (task_dir / "state.json").exists()
    assert "任务已创建" in result.output


def test_init_rejects_non_empty_task_dir(tmp_path):
    runner = CliRunner()
    input_video = tmp_path / "input.mp4"
    task_dir = tmp_path / "task"
    input_video.write_bytes(b"video")
    task_dir.mkdir()
    (task_dir / "existing.txt").write_text("x", encoding="utf-8")

    result = runner.invoke(app, ["init", str(input_video), "-o", str(task_dir)])

    assert result.exit_code != 0
    assert "任务目录已存在且非空" in result.output


def test_status_shows_next_step(tmp_path):
    runner = CliRunner()
    input_video = tmp_path / "input.mp4"
    task_dir = tmp_path / "task"
    input_video.write_bytes(b"video")
    runner.invoke(app, ["init", str(input_video), "-o", str(task_dir)])

    result = runner.invoke(app, ["status", str(task_dir)])

    assert result.exit_code == 0
    assert "状态: pending" in result.output
    assert "下一个步骤: downsample" in result.output
```

- [ ] **Step 2: Write config test**

Create `tests/test_config.py`:

```python
from video_reader.config import Settings


def test_settings_defaults():
    settings = Settings()

    assert settings.model_name == "large-v3"
    assert settings.device == "cpu"
    assert settings.compute_type == "int8"
    assert settings.frame_interval_seconds == 5
    assert settings.chunk_duration_seconds == 120
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_cli.py tests/test_config.py -v
```

Expected: FAIL because `config.py` and real init/status behavior are missing.

- [ ] **Step 4: Implement settings**

Create `video_reader/config.py`:

```python
"""
@file config.py
@description Loads runtime settings for local video processing and ASR from environment variables.

Dependencies: none
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    model_name: str = Field(default="large-v3", alias="MODEL_NAME")
    device: str = Field(default="cpu", alias="DEVICE")
    compute_type: str = Field(default="int8", alias="COMPUTE_TYPE")
    frame_interval_seconds: int = Field(default=5, alias="FRAME_INTERVAL_SECONDS", gt=0)
    chunk_duration_seconds: int = Field(default=120, alias="CHUNK_DURATION_SECONDS", gt=0)
```

- [ ] **Step 5: Replace CLI stubs with real init/status/report skeletons**

Modify `video_reader/cli.py`:

```python
"""
@file cli.py
@description Defines the Typer command line interface for Video Reader.

Dependencies:
- Depends on `video_reader.models` for state values displayed by commands.
- Depends on `video_reader.state_store` for reading and writing task state.
"""

from pathlib import Path

import typer

from video_reader.models import STEP_ORDER, TaskState
from video_reader.state_store import StateStore

app = typer.Typer(help="Understand local videos with a resumable file-based pipeline.")


@app.command()
def init(input_video: Path, output: Path = typer.Option(..., "--output", "-o")) -> None:
    if not input_video.exists():
        raise typer.BadParameter(f"输入视频不存在: {input_video}")
    if output.exists() and any(output.iterdir()):
        typer.echo("任务目录已存在且非空")
        raise typer.Exit(code=1)

    output.mkdir(parents=True, exist_ok=True)
    StateStore(output).write(TaskState.create(input_video=input_video.resolve()))
    typer.echo(f"任务已创建: {output}")


@app.command()
def run(task_dir: Path) -> None:
    typer.echo(f"run {task_dir}")


@app.command()
def status(task_dir: Path) -> None:
    store = StateStore(task_dir)
    state = store.read()
    next_step = state.first_incomplete_step()

    typer.echo(f"状态: {state.status.value}")
    typer.echo(f"当前步骤: {state.current_step.value if state.current_step else '-'}")
    typer.echo(f"下一个步骤: {next_step.value if next_step else '-'}")
    if state.stop_reason:
        typer.echo(f"停止原因: {state.stop_reason}")
    typer.echo("步骤:")
    for step in STEP_ORDER:
        marker = "完成" if state.steps.get(step, False) else "未完成"
        typer.echo(f"- {step.value}: {marker}")


@app.command()
def report(task_dir: Path) -> None:
    report_path = task_dir / "video_summary.md"
    if not report_path.exists():
        typer.echo("报告尚未生成，请先完成 summary 步骤。")
        raise typer.Exit(code=1)
    typer.echo(report_path.read_text(encoding="utf-8"))


def main() -> None:
    app()
```

- [ ] **Step 6: Run tests**

Run:

```bash
uv run pytest tests/test_cli.py tests/test_config.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add video_reader/config.py video_reader/cli.py tests/test_cli.py tests/test_config.py
git commit -m "feat: add task initialization commands"
```

### Task 4: Chunk Creation Helpers

**Files:**
- Create: `video_reader/steps/__init__.py`
- Create: `video_reader/steps/chunks.py`
- Create: `tests/test_chunks.py`

- [ ] **Step 1: Write chunk helper tests**

Create `tests/test_chunks.py`:

```python
import json

from video_reader.models import AsrSegment
from video_reader.paths import TaskPaths
from video_reader.steps.chunks import (
    assign_segments_to_window,
    discover_frame_timestamp_ms,
    format_timestamp,
    make_chunk_files,
)


def test_format_timestamp():
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(65.2) == "00:01:05"
    assert format_timestamp(3661.9) == "01:01:01"


def test_discover_frame_timestamp_ms():
    assert discover_frame_timestamp_ms("000005000.jpg") == 5000


def test_assign_segments_to_window_includes_overlaps():
    segments = [
        AsrSegment(start=0.0, end=1.0, text="a"),
        AsrSegment(start=119.0, end=121.0, text="b"),
        AsrSegment(start=130.0, end=131.0, text="c"),
    ]

    assigned = assign_segments_to_window(segments, 0.0, 120.0)

    assert [segment.text for segment in assigned] == ["a", "b"]


def test_make_chunk_files_cover_full_video_duration(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.frames_dir.mkdir(parents=True)
    paths.chunks_dir.mkdir(parents=True)
    (paths.frames_dir / "000000000.jpg").write_bytes(b"x")
    (paths.frames_dir / "000125000.jpg").write_bytes(b"x")
    paths.segments.write_text(
        json.dumps([{"start": 121.0, "end": 122.0, "text": "late"}]),
        encoding="utf-8",
    )

    make_chunk_files(paths, video_duration_seconds=250.0, chunk_duration_seconds=120)

    chunk_files = sorted(paths.chunks_dir.glob("*.json"))
    assert [path.name for path in chunk_files] == ["000001.json", "000002.json", "000003.json"]

    first = json.loads(chunk_files[0].read_text(encoding="utf-8"))
    second = json.loads(chunk_files[1].read_text(encoding="utf-8"))
    third = json.loads(chunk_files[2].read_text(encoding="utf-8"))

    assert first["ts_start"] == "00:00:00"
    assert first["ts_end"] == "00:02:00"
    assert first["frames"] == ["000000000.jpg"]
    assert second["frames"] == ["000125000.jpg"]
    assert second["asr_segments"][0]["text"] == "late"
    assert third["ts_start"] == "00:04:00"
    assert third["ts_end"] == "00:04:10"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_chunks.py -v
```

Expected: FAIL because `video_reader.steps.chunks` does not exist.

- [ ] **Step 3: Implement chunk helpers**

Create `video_reader/steps/__init__.py`:

```python
"""
@file __init__.py
@description Marks the processing steps directory as a Python package.

Dependencies: none
"""
```

Create `video_reader/steps/chunks.py`:

```python
"""
@file chunks.py
@description Builds fixed-duration chunk JSON files from video metadata, frames, and ASR segments.

Dependencies:
- Depends on `video_reader.models` for chunk and ASR segment data models.
- Depends on `video_reader.paths` for task artifact locations.
"""

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from video_reader.models import AsrSegment, Chunk
from video_reader.paths import TaskPaths

FRAME_RE = re.compile(r"^(?P<timestamp_ms>\d{9})\.jpg$")


def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def discover_frame_timestamp_ms(filename: str) -> int:
    match = FRAME_RE.match(filename)
    if match is None:
        raise ValueError(f"Invalid frame filename: {filename}")
    return int(match.group("timestamp_ms"))


def assign_segments_to_window(
    segments: list[AsrSegment],
    start_seconds: float,
    end_seconds: float,
) -> list[AsrSegment]:
    return [
        segment
        for segment in segments
        if segment.start < end_seconds and segment.end > start_seconds
    ]


def get_video_duration_seconds(video_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_segments(path: Path) -> list[AsrSegment]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [AsrSegment.model_validate(item) for item in data]


def make_chunk_files(
    paths: TaskPaths,
    video_duration_seconds: float,
    chunk_duration_seconds: int,
) -> None:
    if paths.chunks_dir.exists():
        shutil.rmtree(paths.chunks_dir)
    paths.chunks_dir.mkdir(parents=True, exist_ok=True)

    segments = _load_segments(paths.segments)
    frame_names = sorted(path.name for path in paths.frames_dir.glob("*.jpg"))
    chunk_count = max(1, math.ceil(video_duration_seconds / chunk_duration_seconds))

    for zero_based_idx in range(chunk_count):
        idx = zero_based_idx + 1
        start = zero_based_idx * chunk_duration_seconds
        end = min((zero_based_idx + 1) * chunk_duration_seconds, video_duration_seconds)
        frames = [
            name
            for name in frame_names
            if start <= discover_frame_timestamp_ms(name) / 1000 < end
        ]
        chunk = Chunk(
            idx=idx,
            ts_start=format_timestamp(start),
            ts_end=format_timestamp(end),
            frames=frames,
            asr_segments=assign_segments_to_window(segments, start, end),
        )
        _write_json_atomic(paths.chunks_dir / f"{idx:06d}.json", chunk.model_dump(mode="json"))


def run(paths: TaskPaths, chunk_duration_seconds: int) -> None:
    duration = get_video_duration_seconds(paths.downsampled_video)
    make_chunk_files(paths, duration, chunk_duration_seconds)
    if not any(paths.chunks_dir.glob("*.json")):
        raise RuntimeError("make_chunks produced no chunk files")
```

- [ ] **Step 4: Run tests**

Run:

```bash
uv run pytest tests/test_chunks.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add video_reader/steps/__init__.py video_reader/steps/chunks.py tests/test_chunks.py
git commit -m "feat: add fixed window chunk creation"
```

### Task 5: Placeholder Understanding And Summary

**Files:**
- Create: `video_reader/steps/placeholder_understanding.py`
- Create: `video_reader/steps/summary.py`
- Create: `tests/test_placeholder_understanding.py`
- Create: `tests/test_summary.py`

- [ ] **Step 1: Write placeholder understanding test**

Create `tests/test_placeholder_understanding.py`:

```python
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
```

- [ ] **Step 2: Write summary test**

Create `tests/test_summary.py`:

```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_placeholder_understanding.py tests/test_summary.py -v
```

Expected: FAIL because the step modules are missing.

- [ ] **Step 4: Implement placeholder understanding**

Create `video_reader/steps/placeholder_understanding.py`:

```python
"""
@file placeholder_understanding.py
@description Writes transparent placeholder descriptions into chunk files before VLM integration exists.

Dependencies:
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk file locations.
"""

import json
import os

from video_reader.models import Chunk
from video_reader.paths import TaskPaths


def _write_chunk_atomic(path, chunk: Chunk) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def run(paths: TaskPaths) -> None:
    chunk_paths = sorted(paths.chunks_dir.glob("*.json"))
    if not chunk_paths:
        raise RuntimeError("process_chunks found no chunk files")

    for path in chunk_paths:
        chunk = Chunk.model_validate_json(path.read_text(encoding="utf-8"))
        chunk.processed = True
        chunk.chunk_description = (
            f"未接入 VLM，本段包含 {len(chunk.frames)} 帧、{len(chunk.asr_segments)} 条字幕。"
        )
        _write_chunk_atomic(path, chunk)
```

- [ ] **Step 5: Implement summary**

Create `video_reader/steps/summary.py`:

```python
"""
@file summary.py
@description Generates a Markdown video summary from processed chunk files.

Dependencies:
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk and report file locations.
"""

import os

from video_reader.models import Chunk
from video_reader.paths import TaskPaths


def run(paths: TaskPaths, input_video: str) -> None:
    chunks = [
        Chunk.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(paths.chunks_dir.glob("*.json"))
    ]
    if not chunks:
        raise RuntimeError("summary found no chunk files")
    if any(not chunk.processed or not chunk.chunk_description for chunk in chunks):
        raise RuntimeError("summary requires all chunks to be processed")

    lines = [
        "# 视频理解报告",
        "",
        f"输入视频: `{input_video}`",
        f"Chunk 数量: {len(chunks)}",
        "",
        "## Chunk 概览",
        "",
    ]
    for chunk in chunks:
        lines.extend(
            [
                f"### Chunk {chunk.idx:06d}",
                "",
                f"时间范围: {chunk.ts_start} - {chunk.ts_end}",
                "",
                chunk.chunk_description or "",
                "",
            ]
        )

    tmp_path = paths.summary.with_suffix(".md.tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_path, paths.summary)
```

- [ ] **Step 6: Run tests**

Run:

```bash
uv run pytest tests/test_placeholder_understanding.py tests/test_summary.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add video_reader/steps/placeholder_understanding.py video_reader/steps/summary.py tests/test_placeholder_understanding.py tests/test_summary.py
git commit -m "feat: add placeholder understanding report"
```

### Task 6: Local Media Steps

**Files:**
- Create: `video_reader/steps/downsample.py`
- Create: `video_reader/steps/frames.py`
- Create: `video_reader/steps/asr.py`
- Create: `tests/test_media_steps.py`

- [ ] **Step 1: Write media step tests with mocks**

Create `tests/test_media_steps.py`:

```python
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from video_reader.config import Settings
from video_reader.paths import TaskPaths
from video_reader.steps import asr, downsample, frames


def test_downsample_invokes_ffmpeg(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"input")
    calls = []

    def fake_run(cmd, check, capture_output, text):
        calls.append(cmd)
        paths.downsampled_video.write_bytes(b"output")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(downsample.subprocess, "run", fake_run)

    downsample.run(paths, input_video)

    assert calls[0][0] == "ffmpeg"
    assert str(input_video) in calls[0]
    assert str(paths.downsampled_video) in calls[0]


def test_extract_frames_invokes_ffmpeg(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.downsampled_video.write_bytes(b"video")
    calls = []

    def fake_run(cmd, check, capture_output, text):
        calls.append(cmd)
        output_pattern = Path(cmd[-1])
        output_pattern.parent.mkdir(parents=True, exist_ok=True)
        (output_pattern.parent / "000001.jpg").write_bytes(b"jpg")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(frames.subprocess, "run", fake_run)

    frames.run(paths, frame_interval_seconds=5)

    assert calls[0][0] == "ffmpeg"
    assert "fps=1/5" in calls[0]
    assert (paths.frames_dir / "000000000.jpg").exists()


def test_asr_writes_segments(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.downsampled_video.write_bytes(b"video")

    fake_model = Mock()
    fake_model.transcribe.return_value = (
        [SimpleNamespace(start=0.0, end=1.25, text=" hello ")],
        SimpleNamespace(language="en"),
    )
    model_cls = Mock(return_value=fake_model)
    monkeypatch.setattr(asr, "WhisperModel", model_cls)

    settings = Settings(model_name="tiny", device="cpu", compute_type="int8")
    asr.run(paths, settings)

    model_cls.assert_called_once_with("tiny", device="cpu", compute_type="int8")
    data = json.loads(paths.segments.read_text(encoding="utf-8"))
    assert data == [{"start": 0.0, "end": 1.25, "text": "hello"}]
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_media_steps.py -v
```

Expected: FAIL because media step modules are missing.

- [ ] **Step 3: Implement downsample**

Create `video_reader/steps/downsample.py`:

```python
"""
@file downsample.py
@description Downsamples the input video with ffmpeg into the task directory.

Dependencies:
- Depends on `video_reader.paths` for task artifact locations.
"""

import subprocess
from pathlib import Path

from video_reader.paths import TaskPaths


def run(paths: TaskPaths, input_video: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        "select='gt(scene,0.2)+not(mod(n,24))',scale=1280:-2",
        "-c:v",
        "libx264",
        "-crf",
        "28",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        str(paths.downsampled_video),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg downsample failed: {result.stderr.strip()}")
    if not paths.downsampled_video.exists() or paths.downsampled_video.stat().st_size == 0:
        raise RuntimeError("ffmpeg downsample produced no output file")
```

- [ ] **Step 4: Implement frame extraction**

Create `video_reader/steps/frames.py`:

```python
"""
@file frames.py
@description Extracts timestamp-named JPEG frames from the downsampled task video.

Dependencies:
- Depends on `video_reader.paths` for task artifact locations.
"""

from pathlib import Path
import shutil
import subprocess

from video_reader.paths import TaskPaths


def run(paths: TaskPaths, frame_interval_seconds: int) -> None:
    if paths.frames_dir.exists():
        shutil.rmtree(paths.frames_dir)
    paths.frames_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = paths.frames_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(raw_dir / "%06d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(paths.downsampled_video),
        "-vf",
        f"fps=1/{frame_interval_seconds}",
        output_pattern,
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {result.stderr.strip()}")

    raw_frame_paths = sorted(raw_dir.glob("*.jpg"))
    if not raw_frame_paths:
        raise RuntimeError("ffmpeg frame extraction produced no frames")

    for index, raw_frame_path in enumerate(raw_frame_paths):
        timestamp_ms = index * frame_interval_seconds * 1000
        raw_frame_path.replace(paths.frames_dir / f"{timestamp_ms:09d}.jpg")
    shutil.rmtree(raw_dir)
```

- [ ] **Step 5: Implement ASR**

Create `video_reader/steps/asr.py`:

```python
"""
@file asr.py
@description Transcribes the downsampled task video into timestamped ASR segments.

Dependencies:
- Depends on `video_reader.config` for faster-whisper runtime settings.
- Depends on `video_reader.models` for ASR segment serialization.
- Depends on `video_reader.paths` for task artifact locations.
"""

import json
import os

from faster_whisper import WhisperModel

from video_reader.config import Settings
from video_reader.models import AsrSegment
from video_reader.paths import TaskPaths


def run(paths: TaskPaths, settings: Settings) -> None:
    model = WhisperModel(
        settings.model_name,
        device=settings.device,
        compute_type=settings.compute_type,
    )
    segments, _info = model.transcribe(str(paths.downsampled_video))
    data = [
        AsrSegment(start=float(segment.start), end=float(segment.end), text=segment.text.strip()).model_dump(
            mode="json"
        )
        for segment in segments
    ]
    tmp_path = paths.segments.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, paths.segments)
```

- [ ] **Step 6: Run media tests**

Run:

```bash
uv run pytest tests/test_media_steps.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add video_reader/steps/downsample.py video_reader/steps/frames.py video_reader/steps/asr.py tests/test_media_steps.py
git commit -m "feat: add local media processing steps"
```

### Task 7: Pipeline Orchestration

**Files:**
- Create: `video_reader/pipeline.py`
- Modify: `video_reader/cli.py`
- Create: `tests/test_pipeline.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write pipeline tests**

Create `tests/test_pipeline.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_pipeline.py -v
```

Expected: FAIL because `video_reader.pipeline` is missing.

- [ ] **Step 3: Implement pipeline**

Create `video_reader/pipeline.py`:

```python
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
from video_reader.models import STEP_ORDER, ProcessingState, StepName
from video_reader.paths import TaskPaths
from video_reader.state_store import StateStore
from video_reader.steps import asr, chunks, downsample, frames, placeholder_understanding, summary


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
        StepDefinition(StepName.PROCESS_CHUNKS, lambda context: placeholder_understanding.run(context.paths)),
        StepDefinition(
            StepName.SUMMARY,
            lambda context: summary.run(context.paths, str(context.state_store.read().input_video)),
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
                definition.runner(context)
                state_store.mark_step_complete(definition.name)
            except KeyboardInterrupt:
                state_store.mark_step_failed(definition.name, f"{definition.name.value} interrupted")
                return
            except Exception as exc:
                state_store.mark_step_failed(definition.name, f"{definition.name.value} failed: {exc}")
                return
```

- [ ] **Step 4: Wire CLI `run` to pipeline**

Modify only the imports and `run` function in `video_reader/cli.py`:

```python
from video_reader.models import ProcessingState, STEP_ORDER, TaskState
from video_reader.pipeline import Pipeline
```

Replace the `run` command with:

```python
@app.command()
def run(task_dir: Path) -> None:
    state = StateStore(task_dir).read()
    if state.status == ProcessingState.FINISHED:
        typer.echo("任务已完成。")
        return
    if state.status == ProcessingState.PROCESSING:
        typer.echo("检测到上次可能异常退出，将按 state.json 继续执行。")

    Pipeline().run(task_dir)
    final_state = StateStore(task_dir).read()
    typer.echo(f"状态: {final_state.status.value}")
    if final_state.stop_reason:
        typer.echo(f"停止原因: {final_state.stop_reason}")
```

- [ ] **Step 5: Extend CLI tests for finished report behavior**

Append to `tests/test_cli.py`:

```python
def test_report_prints_existing_summary(tmp_path):
    runner = CliRunner()
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "video_summary.md").write_text("# 视频理解报告\n", encoding="utf-8")

    result = runner.invoke(app, ["report", str(task_dir)])

    assert result.exit_code == 0
    assert "# 视频理解报告" in result.output
```

- [ ] **Step 6: Run orchestration and CLI tests**

Run:

```bash
uv run pytest tests/test_pipeline.py tests/test_cli.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add video_reader/pipeline.py video_reader/cli.py tests/test_pipeline.py tests/test_cli.py
git commit -m "feat: add resumable pipeline orchestration"
```

### Task 8: Documentation Maintenance

**Files:**
- Modify: `README.md`
- Create: `video_reader/README.md`
- Create: `video_reader/steps/README.md`

- [ ] **Step 1: Update root README**

Replace `README.md` with:

```markdown
# Video Reader

Video Reader 是一个 Python CLI 工具，用于把本地视频处理成可阅读的视频理解报告。第一版采用显式任务目录保存 `state.json`、中间产物、处理进度和最终报告，支持失败后按状态继续执行。

## 快速开始

准备环境变量：

```bash
cp .env.example .env
```

创建任务：

```bash
video-reader init /path/to/input.mp4 -o understand-video-260511171040
```

查看状态：

```bash
video-reader status understand-video-260511171040
```

运行处理：

```bash
video-reader run understand-video-260511171040
```

查看报告：

```bash
video-reader report understand-video-260511171040
```

## 任务目录

```text
task_dir/
  state.json
  downsampled.mp4
  segments.json
  frames/
  chunks/
  video_summary.md
```

`state.json` 是唯一进度事实来源。`run` 不根据已有产物自动修复状态；如果某一步是未完成状态，就执行该步骤并覆盖自己的产物。

## 模块列表

| 模块 | 职责 |
| --- | --- |
| `video_reader` | CLI、配置、状态模型、任务路径、状态持久化和 pipeline 调度 |
| `video_reader.steps` | 下采样、抽帧、ASR、chunk 生成、占位理解和报告生成步骤 |
```

- [ ] **Step 2: Add package README**

Create `video_reader/README.md`:

```markdown
# video_reader

## 模块职责

`video_reader` 是 Video Reader 的核心 Python 包，负责 CLI 入口、运行配置、任务状态模型、任务目录路径、状态持久化和固定顺序 pipeline 调度。

## 对外接口

- `video_reader.cli:app`：Typer 应用对象。
- `video_reader.cli:main`：console script 入口。
- `video_reader.pipeline.Pipeline`：按 `state.json` 续跑任务。
- `video_reader.state_store.StateStore`：读取和更新任务状态。

## 内部结构

- `cli.py`：命令行入口。
- `config.py`：环境变量配置。
- `models.py`：持久化数据模型。
- `paths.py`：任务目录路径。
- `state_store.py`：状态文件读写和状态转换。
- `pipeline.py`：固定步骤调度。
- `steps/`：具体处理步骤。

## 依赖模块

- 依赖 `video_reader.steps` 执行具体视频处理步骤。
```

- [ ] **Step 3: Add steps README**

Create `video_reader/steps/README.md`:

```markdown
# video_reader.steps

## 模块职责

`video_reader.steps` 保存 Video Reader pipeline 的具体处理步骤。每个步骤只负责自己的输入、输出、覆盖行为和最小校验。

## 对外接口

- `downsample.run(paths, input_video)`：生成 `downsampled.mp4`。
- `frames.run(paths, frame_interval_seconds)`：生成 `frames/*.jpg`。
- `asr.run(paths, settings)`：生成 `segments.json`。
- `chunks.run(paths, chunk_duration_seconds)`：生成 `chunks/*.json`。
- `placeholder_understanding.run(paths)`：更新 chunk 的占位描述。
- `summary.run(paths, input_video)`：生成 `video_summary.md`。

## 内部结构

- `downsample.py`：调用 ffmpeg 下采样。
- `frames.py`：调用 ffmpeg 抽帧。
- `asr.py`：调用 faster-whisper 生成字幕片段。
- `chunks.py`：读取视频时长并按固定窗口组织 chunk。
- `placeholder_understanding.py`：写入透明占位理解结果。
- `summary.py`：汇总 chunk 生成 Markdown 报告。

## 依赖模块

- 依赖 `video_reader.config` 获取运行配置。
- 依赖 `video_reader.models` 读写结构化 JSON 数据。
- 依赖 `video_reader.paths` 定位任务目录产物。
```

- [ ] **Step 4: Verify documentation rules**

Run:

```bash
find video_reader -name '*.py' -not -path '*/__pycache__/*' -print
```

Expected: output lists every production Python file. Manually confirm each file starts with the required `@file` header and has a `Dependencies` section.

Run:

```bash
test -f README.md && test -f video_reader/README.md && test -f video_reader/steps/README.md && test -f .env.example
```

Expected: command exits with code 0.

- [ ] **Step 5: Commit**

```bash
git add README.md video_reader/README.md video_reader/steps/README.md
git commit -m "docs: document video reader modules"
```

### Task 9: Full Verification And Smoke Test

**Files:**
- Modify only if verification exposes a bug in files created by earlier tasks.

- [ ] **Step 1: Run full automated test suite**

Run:

```bash
uv run pytest -v
```

Expected: PASS for all tests.

- [ ] **Step 2: Verify CLI help through console script**

Run:

```bash
uv run video-reader --help
```

Expected: output includes `init`, `run`, `status`, and `report`.

- [ ] **Step 3: Run a minimal init/status/report-not-ready smoke test**

Run:

```bash
mkdir -p /tmp/video-reader-smoke
printf 'not a real video' > /tmp/video-reader-smoke/input.mp4
rm -rf /tmp/video-reader-smoke/task
uv run video-reader init /tmp/video-reader-smoke/input.mp4 -o /tmp/video-reader-smoke/task
uv run video-reader status /tmp/video-reader-smoke/task
uv run video-reader report /tmp/video-reader-smoke/task
```

Expected:

- `init` exits 0 and prints `任务已创建`.
- `status` exits 0 and prints `状态: pending` plus `下一个步骤: downsample`.
- `report` exits non-zero and prints `报告尚未生成，请先完成 summary 步骤。`

- [ ] **Step 4: Inspect git status**

Run:

```bash
git status --short
```

Expected: only intentional changes remain. Existing unrelated local changes such as `.gitignore` or `.DS_Store` must not be reverted.

## Plan Self-Review

Spec coverage:

- CLI commands `init`, `run`, `status`, `report`: covered by Tasks 1, 3, 7, and 9.
- `state.json` as唯一进度事实来源: covered by Tasks 2 and 7.
- Per-step persistence after success and stopped state on failure: covered by Task 7.
- Real ffmpeg downsample and frame extraction: covered by Task 6.
- faster-whisper ASR with `.env` settings and automatic language detection: covered by Tasks 3 and 6.
- `.env.example` with Chinese comments for every variable: covered by Task 1.
- `make_chunks` reads `downsampled.mp4` metadata and covers full duration: covered by Task 4.
- Placeholder chunk descriptions and Markdown summary: covered by Task 5.
- Root README and module README maintenance: covered by Task 8.
- Production file headers: included in every code file creation step and verified in Task 8.

Placeholder scan:

- The only use of `placeholder` is the approved module name `placeholder_understanding.py` and the feature name for transparent non-VLM descriptions.
- No unresolved work markers remain in this plan.

Type consistency:

- Step names consistently use `StepName` values from `video_reader.models`.
- Path access consistently uses `TaskPaths`.
- The pipeline passes `PipelineContext` into all runners.
- Chunk and ASR JSON consistently use `Chunk` and `AsrSegment`.
