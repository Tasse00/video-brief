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
