# Video Reader Summary Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the placeholder `summary` step with a real LLM-backed final report generator that reads per-chunk ASR and `chunk_description`, uses its own model configuration, and writes a readable Markdown summary for the whole video.

**Architecture:** Keep the fixed pipeline and file-based task state unchanged, but split summary work into focused units: `config.py` for dedicated summary settings, `vlm_client.py` as a shared OpenAI-compatible chat completion transport, `summary_prompt.py` for building stable chunk-based text prompts, and `steps/summary.py` for validation, orchestration, and atomic report writes. The final report keeps a code-owned top-level title while the model returns only the Markdown body.

**Tech Stack:** Python 3.13, Typer, Pydantic v2, pydantic-settings, stdlib `urllib.request`, pytest, uv.

---

## Source Spec

Implement the approved design in:

- `docs/superpowers/specs/2026-05-12-video-reader-summary-design.md`

Repository constraints that must remain true:

- 用户沟通和 README 文档使用中文。
- 生产 `.py` 文件必须保留英文顶部注释。
- 根 `README.md`、模块 `README.md`、步骤目录 `README.md` 和生产代码顶部注释在收尾时必须检查。

## Scope Check

This is one cohesive feature slice. It does not need to be split into multiple plans because all required changes contribute to one working `summary` pipeline step and share the same verification path.

## File Structure

Create or modify these files:

- Modify `.env.example`: add dedicated `SUMMARY_*` variables with Chinese comments.
- Modify `README.md`: explain summary model configuration and final summary behavior.
- Modify `video_reader/README.md`: mention shared chat client and summary prompt/report flow.
- Modify `video_reader/steps/README.md`: describe the real summary step instead of the placeholder Markdown join.
- Modify `video_reader/config.py`: add `summary_base_url`, `summary_model`, `summary_timeout_seconds`, `summary_api_key`.
- Modify `video_reader/vlm_client.py`: generalize the request method from chunk-specific naming to a shared chat completion API.
- Create `video_reader/summary_prompt.py`: build `system` and `user` messages from ordered chunks.
- Modify `video_reader/pipeline.py`: pass `settings` into the summary step.
- Modify `video_reader/steps/summary.py`: validate chunk readiness, call the summary model, and atomically write `video_summary.md`.
- Modify `tests/test_config.py`: cover `SUMMARY_*` defaults and env parsing.
- Modify `tests/test_vlm_client.py`: cover the shared `complete()` interface.
- Create `tests/test_summary_prompt.py`: verify prompt structure and chunk formatting.
- Modify `tests/test_summary.py`: replace placeholder report tests with LLM-backed summary step tests.
- Modify `tests/test_pipeline.py`: verify the default summary step passes `settings` through.

## Implementation Tasks

### Task 1: Add Summary Runtime Settings

**Files:**
- Modify: `.env.example`
- Modify: `video_reader/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Extend config tests with summary defaults and env overrides**

Update `tests/test_config.py` to:

```python
from video_reader.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)

    assert settings.model_name == "large-v3"
    assert settings.device == "cpu"
    assert settings.compute_type == "int8"
    assert settings.frame_interval_seconds == 5
    assert settings.chunk_duration_seconds == 120
    assert settings.vlm_base_url == "http://127.0.0.1:8080/v1"
    assert settings.vlm_model == "qwen2.5-vl"
    assert settings.vlm_timeout_seconds == 300
    assert settings.vlm_previous_chunk_count == 2
    assert settings.vlm_api_key is None
    assert settings.summary_base_url == "http://127.0.0.1:8080/v1"
    assert settings.summary_model == "gpt-4.1-mini"
    assert settings.summary_timeout_seconds == 300
    assert settings.summary_api_key is None


def test_settings_read_vlm_env_values(monkeypatch):
    monkeypatch.setenv("VLM_BASE_URL", "http://10.0.0.8:8080/v1")
    monkeypatch.setenv("VLM_MODEL", "llava-next")
    monkeypatch.setenv("VLM_TIMEOUT_SECONDS", "450")
    monkeypatch.setenv("VLM_PREVIOUS_CHUNK_COUNT", "3")
    monkeypatch.setenv("VLM_API_KEY", "secret-key")

    settings = Settings(_env_file=None)

    assert settings.vlm_base_url == "http://10.0.0.8:8080/v1"
    assert settings.vlm_model == "llava-next"
    assert settings.vlm_timeout_seconds == 450
    assert settings.vlm_previous_chunk_count == 3
    assert settings.vlm_api_key == "secret-key"


def test_settings_read_summary_env_values(monkeypatch):
    monkeypatch.setenv("SUMMARY_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("SUMMARY_MODEL", "deepseek-chat")
    monkeypatch.setenv("SUMMARY_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("SUMMARY_API_KEY", "summary-key")

    settings = Settings(_env_file=None)

    assert settings.summary_base_url == "https://api.example.com/v1"
    assert settings.summary_model == "deepseek-chat"
    assert settings.summary_timeout_seconds == 120
    assert settings.summary_api_key == "summary-key"
```

- [ ] **Step 2: Run the config tests to confirm the new summary assertions fail**

Run:

```bash
uv run pytest tests/test_config.py -v
```

Expected: FAIL with missing `summary_*` attributes on `Settings`.

- [ ] **Step 3: Add the dedicated summary settings to `video_reader/config.py`**

Update `video_reader/config.py` to:

```python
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
```

- [ ] **Step 4: Document the new summary variables in `.env.example`**

Update `.env.example` to:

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

# 远端 llama-server 的 OpenAI 风格 API 基础地址，代码会请求 ${VLM_BASE_URL}/chat/completions。
VLM_BASE_URL=http://127.0.0.1:8080/v1

# 发送到远端 VLM 服务的模型名称。
VLM_MODEL=qwen2.5-vl

# 单次 VLM 请求超时时间，单位为秒。默认 300 秒。
VLM_TIMEOUT_SECONDS=300

# 处理当前 chunk 时，附带多少个前序 chunk 的理解结果作为上下文。
VLM_PREVIOUS_CHUNK_COUNT=2

# 远端 VLM 服务的可选 Bearer Token；如果不需要鉴权则留空。
VLM_API_KEY=

# 最终 summary 使用的 OpenAI 风格 API 基础地址，代码会请求 ${SUMMARY_BASE_URL}/chat/completions。
SUMMARY_BASE_URL=http://127.0.0.1:8080/v1

# 最终 summary 使用的模型名称，可与 VLM 模型不同。
SUMMARY_MODEL=gpt-4.1-mini

# 单次 summary 请求超时时间，单位为秒。默认 300 秒。
SUMMARY_TIMEOUT_SECONDS=300

# summary 模型服务的可选 Bearer Token；如果不需要鉴权则留空。
SUMMARY_API_KEY=
```

- [ ] **Step 5: Re-run the config tests**

Run:

```bash
uv run pytest tests/test_config.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add .env.example video_reader/config.py tests/test_config.py
git commit -m "feat: add summary runtime settings"
```

### Task 2: Generalize The Shared Chat Completion Client

**Files:**
- Modify: `video_reader/vlm_client.py`
- Modify: `tests/test_vlm_client.py`

- [ ] **Step 1: Update the client tests to use a shared `complete()` API**

Replace `tests/test_vlm_client.py` with:

```python
import io
import json
import socket
import urllib.error

import pytest

from video_reader.vlm_client import VlmClient


class FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_vlm_client_complete_returns_first_message_text(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["auth"] = request.headers.get("Authorization")
        body = json.loads(request.data.decode("utf-8"))
        captured["model"] = body["model"]
        captured["messages"] = body["messages"]
        return FakeResponse({"choices": [{"message": {"content": "## 总体摘要\n内容。"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = VlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="gpt-4.1-mini",
        timeout_seconds=300,
        api_key="secret",
    )
    text = client.complete([{"role": "system", "content": "prompt"}])

    assert text == "## 总体摘要\n内容。"
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["timeout"] == 300
    assert captured["auth"] == "Bearer secret"
    assert captured["model"] == "gpt-4.1-mini"
    assert captured["messages"] == [{"role": "system", "content": "prompt"}]


def test_vlm_client_complete_raises_on_http_error(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            url=request.full_url,
            code=500,
            msg="boom",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"internal"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = VlmClient(base_url="http://127.0.0.1:8080/v1", model="gpt-4.1-mini", timeout_seconds=300)

    with pytest.raises(RuntimeError, match="HTTP 500"):
        client.complete([{"role": "system", "content": "prompt"}])


def test_vlm_client_complete_raises_on_timeout(monkeypatch):
    def fake_urlopen(request, timeout):
        raise socket.timeout("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = VlmClient(base_url="http://127.0.0.1:8080/v1", model="gpt-4.1-mini", timeout_seconds=300)

    with pytest.raises(RuntimeError, match="timed out"):
        client.complete([{"role": "system", "content": "prompt"}])


def test_vlm_client_complete_raises_when_content_is_empty(monkeypatch):
    def fake_urlopen(request, timeout):
        return FakeResponse({"choices": [{"message": {"content": "   "}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = VlmClient(base_url="http://127.0.0.1:8080/v1", model="gpt-4.1-mini", timeout_seconds=300)

    with pytest.raises(RuntimeError, match="empty text"):
        client.complete([{"role": "system", "content": "prompt"}])
```

- [ ] **Step 2: Run the client tests to confirm they fail on the old method name**

Run:

```bash
uv run pytest tests/test_vlm_client.py -v
```

Expected: FAIL because `VlmClient` does not define `complete()`.

- [ ] **Step 3: Generalize `video_reader/vlm_client.py`**

Update `video_reader/vlm_client.py` to:

```python
"""
@file vlm_client.py
@description Sends OpenAI-compatible chat completion requests to configured remote model services.

Dependencies: none
"""

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VlmClient:
    base_url: str
    model: str
    timeout_seconds: int
    api_key: str | None = None

    def complete(self, messages: list[dict[str, Any]]) -> str:
        payload = json.dumps({"model": self.model, "messages": messages}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM request failed with HTTP {exc.code}: {body}") from exc
        except socket.timeout as exc:
            raise RuntimeError(f"VLM request timed out: {exc}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"VLM request failed: {exc}") from exc

        data = json.loads(raw)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"VLM response missing message content: {raw}") from exc

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("VLM response returned empty text")
        return content.strip()
```

- [ ] **Step 4: Update current VLM callers to the shared API**

Change the `process_chunks` call site in `video_reader/steps/vlm_understanding.py` from:

```python
description = client.describe_chunk(messages)
```

to:

```python
description = client.complete(messages)
```

- [ ] **Step 5: Re-run the client and existing VLM step tests**

Run:

```bash
uv run pytest tests/test_vlm_client.py tests/test_vlm_understanding.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add video_reader/vlm_client.py video_reader/steps/vlm_understanding.py tests/test_vlm_client.py
git commit -m "refactor: share chat completion client"
```

### Task 3: Build The Summary Prompt Module

**Files:**
- Create: `video_reader/summary_prompt.py`
- Test: `tests/test_summary_prompt.py`

- [ ] **Step 1: Write the prompt-builder tests first**

Create `tests/test_summary_prompt.py`:

```python
from video_reader.models import AsrSegment, Chunk
from video_reader.summary_prompt import build_summary_messages


def test_build_summary_messages_formats_chunks_in_order():
    chunks = [
        Chunk(
            idx=1,
            ts_start="00:00:00",
            ts_end="00:02:00",
            frames=[],
            asr_segments=[
                AsrSegment(start=0.0, end=5.0, text="这是开场介绍。"),
                AsrSegment(start=5.0, end=9.0, text="接着说明今天会讲什么。"),
            ],
            processed=True,
            chunk_description="介绍视频背景和接下来的主题。",
        ),
        Chunk(
            idx=2,
            ts_start="00:02:00",
            ts_end="00:04:00",
            frames=[],
            asr_segments=[AsrSegment(start=120.0, end=126.0, text="这一段开始解释核心方法。")],
            processed=True,
            chunk_description="进入主要方法说明，并开始展开步骤。",
        ),
    ]

    messages = build_summary_messages(chunks=chunks, input_video="/tmp/demo.mp4")

    assert messages[0]["role"] == "system"
    assert "总结整段视频的内容" in messages[0]["content"]
    assert "不要按 chunk 顺序机械拆章" in messages[0]["content"]

    assert messages[1]["role"] == "user"
    user_text = messages[1]["content"]
    assert "输入视频: /tmp/demo.mp4" in user_text
    assert "## Chunk 001" in user_text
    assert "时间范围: 00:00:00 - 00:02:00" in user_text
    assert "- [00:00:00 - 00:00:05] 这是开场介绍。" in user_text
    assert "- [00:00:05 - 00:00:09] 接着说明今天会讲什么。" in user_text
    assert "内容理解:\n介绍视频背景和接下来的主题。" in user_text
    assert "## Chunk 002" in user_text
    assert "## 总体摘要" in user_text
    assert "## 关键主题" in user_text
    assert "## 分章节内容" in user_text


def test_build_summary_messages_handles_empty_asr_segments():
    chunks = [
        Chunk(
            idx=3,
            ts_start="00:04:00",
            ts_end="00:06:00",
            frames=[],
            asr_segments=[],
            processed=True,
            chunk_description="这一段主要是承接前文，没有新的口播内容。",
        )
    ]

    messages = build_summary_messages(chunks=chunks, input_video="/tmp/demo.mp4")

    user_text = messages[1]["content"]
    assert "ASR:\n- 无" in user_text
    assert "内容理解:\n这一段主要是承接前文，没有新的口播内容。" in user_text
```

- [ ] **Step 2: Run the prompt tests to verify they fail**

Run:

```bash
uv run pytest tests/test_summary_prompt.py -v
```

Expected: FAIL because `video_reader.summary_prompt` does not exist yet.

- [ ] **Step 3: Implement `video_reader/summary_prompt.py`**

Create `video_reader/summary_prompt.py`:

```python
"""
@file summary_prompt.py
@description Builds summary-model prompt messages from processed chunks.

Dependencies:
- Depends on `video_reader.models` for chunk and ASR segment data.
"""

from video_reader.models import AsrSegment, Chunk


def _format_seconds(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_asr_segment(segment: AsrSegment) -> str:
    start = _format_seconds(segment.start)
    end = _format_seconds(segment.end)
    return f"- [{start} - {end}] {segment.text}"


def _format_chunk(chunk: Chunk) -> str:
    if chunk.asr_segments:
        asr_lines = "\n".join(_format_asr_segment(segment) for segment in chunk.asr_segments)
    else:
        asr_lines = "- 无"

    return (
        f"## Chunk {chunk.idx:03d}\n"
        f"时间范围: {chunk.ts_start} - {chunk.ts_end}\n\n"
        f"ASR:\n{asr_lines}\n\n"
        f"内容理解:\n{chunk.chunk_description}\n"
    )


def build_summary_messages(chunks: list[Chunk], input_video: str) -> list[dict[str, str]]:
    system = (
        "你是一个视频内容总结助手。你的任务是总结整段视频的内容，而不是重写原始 chunk 数据。"
        "请聚焦视频讲了什么，按主题或叙事推进归并章节，不要按 chunk 顺序机械拆章。"
        "输出必须是干净的 Markdown，不要输出 JSON，不要解释你的思考过程。"
    )

    chunk_blocks = "\n\n".join(_format_chunk(chunk) for chunk in chunks)
    user = (
        f"输入视频: {input_video}\n\n"
        "以下内容来自同一个视频的顺序化 chunk 理解结果。"
        "请基于这些内容输出一个最终总结，要求包含以下 Markdown 结构：\n\n"
        "## 总体摘要\n"
        "- 用 2-4 段概括整个视频的核心内容、主线和结论。\n\n"
        "## 关键主题\n"
        "- 输出 3-6 条关键主题。\n\n"
        "## 分章节内容\n"
        "- 输出 3-8 个章节。\n"
        "- 每章只回答这一部分主要讲了什么。\n\n"
        f"{chunk_blocks}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
```

- [ ] **Step 4: Re-run the prompt tests**

Run:

```bash
uv run pytest tests/test_summary_prompt.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add video_reader/summary_prompt.py tests/test_summary_prompt.py
git commit -m "feat: add summary prompt builder"
```

### Task 4: Rebuild The Summary Step And Pipeline Wiring

**Files:**
- Modify: `video_reader/steps/summary.py`
- Modify: `video_reader/pipeline.py`
- Test: `tests/test_summary.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Replace the placeholder summary tests with real LLM-backed step tests**

Replace `tests/test_summary.py` with:

```python
import json

import pytest

from video_reader.config import Settings
from video_reader.paths import TaskPaths
from video_reader.steps.summary import run


def _write_chunk(path, *, idx, processed, chunk_description, asr_segments):
    path.write_text(
        json.dumps(
            {
                "idx": idx,
                "ts_start": "00:00:00",
                "ts_end": "00:02:00",
                "frames": [],
                "asr_segments": asr_segments,
                "processed": processed,
                "chunk_description": chunk_description,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_summary_calls_model_and_writes_markdown_report(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    _write_chunk(
        paths.chunks_dir / "000001.json",
        idx=1,
        processed=True,
        chunk_description="介绍视频主题。",
        asr_segments=[{"start": 0.0, "end": 4.0, "text": "这段视频主要介绍项目目标。"}],
    )

    built = {}

    def fake_build_summary_messages(chunks, input_video):
        built["chunk_count"] = len(chunks)
        built["input_video"] = input_video
        return [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}]

    class FakeClient:
        def __init__(self, **kwargs):
            built["client"] = kwargs

        def complete(self, messages):
            built["messages"] = messages
            return "## 总体摘要\n这是总结正文。\n\n## 关键主题\n- 主题 A\n\n## 分章节内容\n### 章节 1：开场\n内容。"

    monkeypatch.setattr("video_reader.steps.summary.build_summary_messages", fake_build_summary_messages)
    monkeypatch.setattr("video_reader.steps.summary.VlmClient", FakeClient)

    run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))

    content = paths.summary.read_text(encoding="utf-8")
    assert content.startswith("# 视频总结报告\n\n## 总体摘要")
    assert "这是总结正文。" in content
    assert built["chunk_count"] == 1
    assert built["input_video"] == "/tmp/input.mp4"
    assert built["client"]["model"] == "gpt-4.1-mini"
    assert built["messages"] == [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}]


def test_summary_requires_all_chunks_processed(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    _write_chunk(
        paths.chunks_dir / "000001.json",
        idx=1,
        processed=False,
        chunk_description=None,
        asr_segments=[],
    )

    with pytest.raises(RuntimeError, match="all chunks to be processed"):
        run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))


def test_summary_requires_chunk_files(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="found no chunk files"):
        run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))


def test_summary_rejects_empty_model_output(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)
    _write_chunk(
        paths.chunks_dir / "000001.json",
        idx=1,
        processed=True,
        chunk_description="介绍视频主题。",
        asr_segments=[],
    )

    monkeypatch.setattr(
        "video_reader.steps.summary.build_summary_messages",
        lambda chunks, input_video: [{"role": "system", "content": "system"}],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def complete(self, messages):
            return "   "

    monkeypatch.setattr("video_reader.steps.summary.VlmClient", FakeClient)

    with pytest.raises(RuntimeError, match="empty text"):
        run(paths, input_video="/tmp/input.mp4", settings=Settings(_env_file=None))
```

- [ ] **Step 2: Add a pipeline regression test for the default summary step**

Append to `tests/test_pipeline.py`:

```python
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
```

- [ ] **Step 3: Run the summary and pipeline tests to verify they fail**

Run:

```bash
uv run pytest tests/test_summary.py tests/test_pipeline.py -v
```

Expected: FAIL because `summary.run()` does not accept `settings`, does not call a model, and the default pipeline summary runner does not pass `settings`.

- [ ] **Step 4: Rebuild `video_reader/steps/summary.py` around the summary model**

Replace `video_reader/steps/summary.py` with:

```python
"""
@file summary.py
@description Generates a Markdown video summary by calling a configured summary model on processed chunks.

Dependencies:
- Depends on `video_reader.config` for summary model settings.
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk and report file locations.
- Depends on `video_reader.summary_prompt` for summary prompt construction.
- Depends on `video_reader.vlm_client` for OpenAI-compatible chat completions.
"""

import os

from video_reader.config import Settings
from video_reader.models import Chunk
from video_reader.paths import TaskPaths
from video_reader.summary_prompt import build_summary_messages
from video_reader.vlm_client import VlmClient


def run(paths: TaskPaths, input_video: str, settings: Settings) -> None:
    chunks = [
        Chunk.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(paths.chunks_dir.glob("*.json"))
    ]
    if not chunks:
        raise RuntimeError("summary found no chunk files")
    if any(not chunk.processed or not chunk.chunk_description for chunk in chunks):
        raise RuntimeError("summary requires all chunks to be processed")

    messages = build_summary_messages(chunks=chunks, input_video=input_video)
    client = VlmClient(
        base_url=settings.summary_base_url,
        model=settings.summary_model,
        timeout_seconds=settings.summary_timeout_seconds,
        api_key=settings.summary_api_key,
    )
    body = client.complete(messages)

    lines = ["# 视频总结报告", "", body]
    tmp_path = paths.summary.with_suffix(".md.tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_path, paths.summary)
```

- [ ] **Step 5: Pass `settings` into the summary step from `video_reader/pipeline.py`**

Update the summary step definition inside `default_steps()` from:

```python
        StepDefinition(
            StepName.SUMMARY,
            lambda context: summary.run(context.paths, str(context.state_store.read().input_video)),
        ),
```

to:

```python
        StepDefinition(
            StepName.SUMMARY,
            lambda context: summary.run(
                context.paths,
                str(context.state_store.read().input_video),
                context.settings,
            ),
        ),
```

- [ ] **Step 6: Re-run the summary and pipeline tests**

Run:

```bash
uv run pytest tests/test_summary.py tests/test_pipeline.py -v
```

Expected: PASS.

- [ ] **Step 7: Run the prompt, client, summary, and pipeline suite together**

Run:

```bash
uv run pytest tests/test_config.py tests/test_vlm_client.py tests/test_summary_prompt.py tests/test_summary.py tests/test_pipeline.py -v
```

Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add video_reader/steps/summary.py video_reader/pipeline.py tests/test_summary.py tests/test_pipeline.py
git commit -m "feat: implement LLM-backed summary step"
```

### Task 5: Update User-Facing And Module Documentation

**Files:**
- Modify: `README.md`
- Modify: `video_reader/README.md`
- Modify: `video_reader/steps/README.md`

- [ ] **Step 1: Update the root README for summary configuration and behavior**

Edit `README.md` so the environment section includes:

````md
至少确认以下模型配置：

```bash
VLM_BASE_URL=http://127.0.0.1:8080/v1
VLM_MODEL=qwen2.5-vl
VLM_TIMEOUT_SECONDS=300
VLM_PREVIOUS_CHUNK_COUNT=2
SUMMARY_BASE_URL=http://127.0.0.1:8080/v1
SUMMARY_MODEL=gpt-4.1-mini
SUMMARY_TIMEOUT_SECONDS=300
```
````

and update the run/report description to:

```md
`run` 会在标准输出中实时打印当前步骤；其中 `downsample` 会直接透传 `ffmpeg` 日志，`asr` 会逐段打印识别进度，`process_chunks` 会按顺序打印跳过和处理的 chunk，`summary` 会调用独立配置的总结模型生成最终报告。

`process_chunks` 会访问远端 VLM 服务生成 chunk 理解；`summary` 会访问独立配置的总结模型，把所有 chunk 的 ASR 和内容理解整合为最终 Markdown 报告。
```

- [ ] **Step 2: Update the package README**

Edit `video_reader/README.md` so the module responsibilities become:

```md
`video_reader` 是 Video Reader 的核心 Python 包，负责 CLI 入口、运行配置、任务状态模型、任务目录路径、状态持久化、VLM 请求封装、summary prompt 构造和固定顺序 pipeline 调度。
```

and update the internal structure list to include:

```md
- `summary_prompt.py`：构造最终 summary 的文本消息。
- `vlm_client.py`：发送 OpenAI 风格聊天补全请求，供 chunk 理解和 summary 复用。
```

- [ ] **Step 3: Update the steps README**

Edit `video_reader/steps/README.md` so the summary interface line becomes:

```md
- `summary.run(paths, input_video, settings)`：校验全部 chunk 已处理完成，调用独立总结模型生成 `video_summary.md`。
```

and the internal structure line becomes:

```md
- `summary.py`：汇总全部 chunk 内容并调用总结模型生成最终 Markdown 报告。
```

- [ ] **Step 4: Run the targeted verification suite after docs are updated**

Run:

```bash
uv run pytest tests/test_config.py tests/test_vlm_client.py tests/test_summary_prompt.py tests/test_summary.py tests/test_pipeline.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md video_reader/README.md video_reader/steps/README.md
git commit -m "docs: document summary pipeline"
```

## Self-Review Checklist

Before implementation handoff, verify:

- Every spec requirement maps to at least one task:
  - Separate `SUMMARY_*` configuration: Task 1.
  - Shared OpenAI-compatible transport: Task 2.
  - Chunk-based summary prompt: Task 3.
  - Real LLM summary step and pipeline wiring: Task 4.
  - README and module docs updates: Task 5.
- No placeholders remain in the plan.
- Method names stay consistent:
  - Shared client API is `VlmClient.complete(...)`.
  - Summary prompt builder is `build_summary_messages(...)`.
  - Summary step signature is `run(paths, input_video, settings)`.
