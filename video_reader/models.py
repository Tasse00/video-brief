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
