"""
@file config.py
@description Loads runtime settings for local video processing, ASR, and VLM requests from environment variables.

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
    vlm_base_url: str = Field(default="http://127.0.0.1:8080/v1", alias="VLM_BASE_URL")
    vlm_model: str = Field(default="qwen2.5-vl", alias="VLM_MODEL")
    vlm_timeout_seconds: int = Field(default=300, alias="VLM_TIMEOUT_SECONDS", gt=0)
    vlm_previous_chunk_count: int = Field(default=2, alias="VLM_PREVIOUS_CHUNK_COUNT", ge=0)
    vlm_api_key: str | None = Field(default=None, alias="VLM_API_KEY")
    summary_base_url: str = Field(default="http://127.0.0.1:8080/v1", alias="SUMMARY_BASE_URL")
    summary_model: str = Field(default="gpt-4.1-mini", alias="SUMMARY_MODEL")
    summary_timeout_seconds: int = Field(default=300, alias="SUMMARY_TIMEOUT_SECONDS", gt=0)
    summary_api_key: str | None = Field(default=None, alias="SUMMARY_API_KEY")
