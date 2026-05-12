# Video Reader VLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the placeholder `process_chunks` step with a real VLM-backed chunk understanding flow that calls a remote `llama-server` OpenAI-compatible `v1/chat/completions` API, preserves strict sequential chunk semantics, and keeps the existing resumable file-based pipeline intact.

**Architecture:** Keep the fixed pipeline and file-based state model unchanged, but split the VLM work into three focused units: `vlm_prompt.py` for prompt/message construction, `vlm_client.py` for HTTP transport and response parsing, and `steps/vlm_understanding.py` for sequential chunk orchestration, state cleanup, and atomic writes. Use `chunk.frames` as the exact image set, reset all non-contiguous tail chunks to unfinished before processing, and continue to use `summary.py` as the final report generator over chunk descriptions.

**Tech Stack:** Python 3.13, Typer, Pydantic v2, pydantic-settings, stdlib `urllib.request`, stdlib `base64`, pytest, uv.

---

## Source Spec

Implement the approved design in:

- `docs/superpowers/specs/2026-05-12-video-reader-vlm-design.md`

The implementation must respect the repository instructions:

- User-facing communication and README documentation are Chinese.
- Production `.py` files must include the required English file header comment.
- Root `README.md`, module `README.md`, step `README.md`, and `.py` headers must be checked before completion.

## Scope Check

This is one cohesive feature slice: introduce VLM runtime settings, construct multimodal prompts, call the OpenAI-compatible API, enforce sequential chunk cleanup/reprocessing semantics, and update docs. It should stay in one implementation plan because all tasks contribute to one working `process_chunks` replacement and share the same verification path.

## File Structure

Create, modify, or delete these files:

- Modify `.env.example`: add VLM settings and Chinese comments.
- Modify `README.md`: describe VLM configuration and remote `process_chunks` behavior.
- Modify `video_reader/README.md`: include VLM modules in package structure/dependencies.
- Modify `video_reader/config.py`: add VLM settings with defaults and aliases.
- Create `video_reader/vlm_prompt.py`: build system/user messages and base64 image payloads.
- Create `video_reader/vlm_client.py`: POST to `/chat/completions`, parse the first text response, surface transport errors.
- Modify `video_reader/pipeline.py`: route `process_chunks` to `vlm_understanding.run(paths, settings)`.
- Modify `video_reader/steps/README.md`: replace placeholder step description with VLM step behavior.
- Create `video_reader/steps/vlm_understanding.py`: pre-scan chunks, reset non-prefix tail state, process chunks sequentially, atomically write results.
- Delete `video_reader/steps/placeholder_understanding.py`: remove the unused placeholder processor.
- Modify `tests/test_config.py`: assert VLM defaults and env parsing.
- Create `tests/test_vlm_prompt.py`: verify message structure and base64 image encoding.
- Create `tests/test_vlm_client.py`: verify success, HTTP failure, timeout, and empty-content errors.
- Modify `tests/test_pipeline.py`: verify the default `process_chunks` runner delegates to `vlm_understanding`.
- Create `tests/test_vlm_understanding.py`: verify contiguous prefix detection, tail reset, sequential processing, and failure stop.
- Delete `tests/test_placeholder_understanding.py`: remove tests for deleted placeholder behavior.

## Implementation Tasks

### Task 1: Add VLM Settings And Environment Documentation

**Files:**
- Modify: `.env.example`
- Modify: `video_reader/config.py`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Extend the config test to cover VLM defaults and env overrides**

Replace `tests/test_config.py` with:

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
```

- [ ] **Step 2: Run the config tests to verify they fail**

Run:

```bash
uv run pytest tests/test_config.py -v
```

Expected: FAIL because `Settings` does not define the VLM fields yet.

- [ ] **Step 3: Add VLM settings to the runtime configuration**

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
```

- [ ] **Step 4: Document the new variables in `.env.example`**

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
git commit -m "feat: add VLM runtime settings"
```

### Task 2: Build The Multimodal Prompt Module

**Files:**
- Create: `video_reader/vlm_prompt.py`
- Create: `tests/test_vlm_prompt.py`

- [ ] **Step 1: Write prompt-builder tests for multimodal message construction**

Create `tests/test_vlm_prompt.py`:

```python
import base64
from pathlib import Path

from video_reader.models import AsrSegment, Chunk
from video_reader.vlm_prompt import build_messages


def test_build_messages_includes_context_asr_and_images(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "000000000.jpg").write_bytes(b"frame-0")
    (frames_dir / "000005000.jpg").write_bytes(b"frame-5")

    previous_chunk = Chunk(
        idx=1,
        ts_start="00:00:00",
        ts_end="00:02:00",
        frames=["000000000.jpg"],
        asr_segments=[],
        processed=True,
        chunk_description="画面主体:\n- 讲师正对镜头。\n",
    )
    current_chunk = Chunk(
        idx=2,
        ts_start="00:02:00",
        ts_end="00:04:00",
        frames=["000000000.jpg", "000005000.jpg"],
        asr_segments=[
            AsrSegment(start=120.0, end=126.0, text="大家现在看到的是编辑器界面"),
            AsrSegment(start=126.0, end=132.0, text="这里开始演示异步函数调用"),
        ],
    )

    messages = build_messages(
        frames_dir=frames_dir,
        previous_chunks=[previous_chunk],
        current_chunk=current_chunk,
    )

    assert messages[0]["role"] == "system"
    assert "重点描述画面" in messages[0]["content"]

    user_content = messages[1]["content"]
    assert user_content[0]["type"] == "text"
    assert "## 前文上下文" in user_content[0]["text"]
    assert "Chunk 001" in user_content[0]["text"]
    assert "画面主体:" in user_content[0]["text"]
    assert "## 当前处理目标" in user_content[0]["text"]
    assert "[00:02:00 - 00:02:06] 大家现在看到的是编辑器界面" in user_content[0]["text"]
    assert "[00:02:06 - 00:02:12] 这里开始演示异步函数调用" in user_content[0]["text"]
    assert len(user_content) == 3

    encoded_first = base64.b64encode(b"frame-0").decode("ascii")
    encoded_second = base64.b64encode(b"frame-5").decode("ascii")
    assert user_content[1]["image_url"]["url"] == f"data:image/jpeg;base64,{encoded_first}"
    assert user_content[2]["image_url"]["url"] == f"data:image/jpeg;base64,{encoded_second}"


def test_build_messages_without_previous_chunks_uses_empty_context(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "000000000.jpg").write_bytes(b"frame-0")

    current_chunk = Chunk(
        idx=1,
        ts_start="00:00:00",
        ts_end="00:02:00",
        frames=["000000000.jpg"],
        asr_segments=[],
    )

    messages = build_messages(frames_dir=frames_dir, previous_chunks=[], current_chunk=current_chunk)

    text_block = messages[1]["content"][0]["text"]
    assert "暂无前文上下文。" in text_block
    assert "无语音字幕。" in text_block
```

- [ ] **Step 2: Run the prompt tests to verify they fail**

Run:

```bash
uv run pytest tests/test_vlm_prompt.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'video_reader.vlm_prompt'`.

- [ ] **Step 3: Implement the prompt builder**

Create `video_reader/vlm_prompt.py`:

```python
"""
@file vlm_prompt.py
@description Builds OpenAI-compatible multimodal messages for chunk-level VLM understanding.

Dependencies:
- Depends on `video_reader.models` for chunk and ASR segment data.
"""

import base64
from pathlib import Path
from typing import Any

from video_reader.models import AsrSegment, Chunk

SYSTEM_PROMPT = """你是一个视频理解助手。

你的任务是根据当前 chunk 的图片、语音字幕和前文上下文，生成当前 chunk 的内容理解。

输出必须严格使用下面的半结构化中文格式：
画面主体:
- 使用一条或多条中文短句描述主体人物、场景或界面。

关键视觉事件:
- 使用一条或多条中文短句描述这段画面发生的关键动作或变化。

画面文字与界面:
- 写出画面中可读的文字、代码、标题、按钮或界面元素；如果没有则写无明显可读文字。

与语音关系:
- 说明当前画面是在演示、补充还是仅作为语音背景。

上下文衔接:
- 说明这段内容与前文的延续关系；如果没有明显变化则直接说明延续上一段内容。

要求：
1. 重点描述画面中实际可见的人物、场景、操作、界面、物体和变化。
2. 不要大段重复字幕原文。
3. 不要输出 JSON。
4. 不要增加格式之外的前言、结尾或解释。
"""


def _format_hhmmss(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_asr_segments(segments: list[AsrSegment]) -> str:
    if not segments:
        return "无语音字幕。"
    return "\n".join(
        f"- [{_format_hhmmss(segment.start)} - {_format_hhmmss(segment.end)}] {segment.text}"
        for segment in segments
    )


def _format_previous_chunks(previous_chunks: list[Chunk]) -> str:
    if not previous_chunks:
        return "暂无前文上下文。"
    blocks: list[str] = []
    for chunk in previous_chunks:
        blocks.extend(
            [
                f"### Chunk {chunk.idx:03d}",
                f"时间范围: {chunk.ts_start} - {chunk.ts_end}",
                "内容理解:",
                chunk.chunk_description or "",
                "",
            ]
        )
    return "\n".join(blocks).strip()


def _image_data_url(frame_path: Path) -> str:
    encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_messages(frames_dir: Path, previous_chunks: list[Chunk], current_chunk: Chunk) -> list[dict[str, Any]]:
    text_block = "\n".join(
        [
            "## 前文上下文",
            _format_previous_chunks(previous_chunks),
            "",
            "## 当前处理目标",
            f"Chunk {current_chunk.idx:03d}",
            f"时间范围: {current_chunk.ts_start} - {current_chunk.ts_end}",
            "",
            "音频字幕:",
            _format_asr_segments(current_chunk.asr_segments),
            "",
            "请基于下面图片和上述上下文，输出当前 chunk 的内容理解。",
            "重点描述视觉信息，不要重复字幕原文。",
        ]
    )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": text_block}]
    for frame_name in current_chunk.frames:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(frames_dir / frame_name)},
            }
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
```

- [ ] **Step 4: Run the prompt tests**

Run:

```bash
uv run pytest tests/test_vlm_prompt.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add video_reader/vlm_prompt.py tests/test_vlm_prompt.py
git commit -m "feat: add VLM prompt builder"
```

### Task 3: Add The OpenAI-Compatible VLM Client

**Files:**
- Create: `video_reader/vlm_client.py`
- Create: `tests/test_vlm_client.py`

- [ ] **Step 1: Write VLM client tests for success and failure cases**

Create `tests/test_vlm_client.py`:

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


def test_vlm_client_returns_first_message_text(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["auth"] = request.headers.get("Authorization")
        body = json.loads(request.data.decode("utf-8"))
        captured["model"] = body["model"]
        captured["messages"] = body["messages"]
        return FakeResponse({"choices": [{"message": {"content": "画面主体:\\n- 主持人展示幻灯片。"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = VlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen2.5-vl",
        timeout_seconds=300,
        api_key="secret",
    )
    text = client.describe_chunk([{"role": "system", "content": "prompt"}])

    assert text == "画面主体:\n- 主持人展示幻灯片。"
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["timeout"] == 300
    assert captured["auth"] == "Bearer secret"
    assert captured["model"] == "qwen2.5-vl"
    assert captured["messages"] == [{"role": "system", "content": "prompt"}]


def test_vlm_client_raises_on_http_error(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            url=request.full_url,
            code=500,
            msg="boom",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"internal"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = VlmClient(base_url="http://127.0.0.1:8080/v1", model="qwen2.5-vl", timeout_seconds=300)

    with pytest.raises(RuntimeError, match="HTTP 500"):
        client.describe_chunk([{"role": "system", "content": "prompt"}])


def test_vlm_client_raises_on_timeout(monkeypatch):
    def fake_urlopen(request, timeout):
        raise socket.timeout("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = VlmClient(base_url="http://127.0.0.1:8080/v1", model="qwen2.5-vl", timeout_seconds=300)

    with pytest.raises(RuntimeError, match="timed out"):
        client.describe_chunk([{"role": "system", "content": "prompt"}])


def test_vlm_client_raises_when_content_is_empty(monkeypatch):
    def fake_urlopen(request, timeout):
        return FakeResponse({"choices": [{"message": {"content": "   "}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = VlmClient(base_url="http://127.0.0.1:8080/v1", model="qwen2.5-vl", timeout_seconds=300)

    with pytest.raises(RuntimeError, match="empty text"):
        client.describe_chunk([{"role": "system", "content": "prompt"}])
```

- [ ] **Step 2: Run the VLM client tests to verify they fail**

Run:

```bash
uv run pytest tests/test_vlm_client.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'video_reader.vlm_client'`.

- [ ] **Step 3: Implement the VLM client**

Create `video_reader/vlm_client.py`:

```python
"""
@file vlm_client.py
@description Sends OpenAI-compatible chat completion requests to the configured remote VLM service.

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

    def describe_chunk(self, messages: list[dict[str, Any]]) -> str:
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

- [ ] **Step 4: Run the VLM client tests**

Run:

```bash
uv run pytest tests/test_vlm_client.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add video_reader/vlm_client.py tests/test_vlm_client.py
git commit -m "feat: add OpenAI-compatible VLM client"
```

### Task 4: Replace Placeholder Understanding With Sequential VLM Processing

**Files:**
- Create: `video_reader/steps/vlm_understanding.py`
- Modify: `video_reader/pipeline.py`
- Modify: `tests/test_pipeline.py`
- Create: `tests/test_vlm_understanding.py`
- Delete: `video_reader/steps/placeholder_understanding.py`
- Delete: `tests/test_placeholder_understanding.py`

- [ ] **Step 1: Write step tests for contiguous-prefix reuse, tail reset, and failure stop**

Create `tests/test_vlm_understanding.py`:

```python
import json
from pathlib import Path

import pytest

from video_reader.config import Settings
from video_reader.paths import TaskPaths
from video_reader.steps.vlm_understanding import run


def _write_chunk(path: Path, *, idx: int, processed: bool, chunk_description: str | None) -> None:
    path.write_text(
        json.dumps(
            {
                "idx": idx,
                "ts_start": f"00:0{idx - 1}:00",
                "ts_end": f"00:0{idx}:00",
                "frames": [f"{(idx - 1) * 5000:09d}.jpg"],
                "asr_segments": [{"start": float((idx - 1) * 60), "end": float(idx * 60), "text": f"segment-{idx}"}],
                "processed": processed,
                "chunk_description": chunk_description,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_run_resets_non_contiguous_tail_and_reprocesses_from_first_gap(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.frames_dir.mkdir(parents=True)
    (paths.frames_dir / "000000000.jpg").write_bytes(b"frame-1")
    (paths.frames_dir / "000005000.jpg").write_bytes(b"frame-2")
    (paths.frames_dir / "000010000.jpg").write_bytes(b"frame-3")
    paths.chunks_dir.mkdir(parents=True)

    _write_chunk(paths.chunks_dir / "000001.json", idx=1, processed=True, chunk_description="desc-1")
    _write_chunk(paths.chunks_dir / "000002.json", idx=2, processed=False, chunk_description=None)
    _write_chunk(paths.chunks_dir / "000003.json", idx=3, processed=True, chunk_description="stale-3")

    built_contexts = []
    described = []

    def fake_build_messages(frames_dir, previous_chunks, current_chunk):
        built_contexts.append([chunk.idx for chunk in previous_chunks])
        return [{"role": "system", "content": f"chunk-{current_chunk.idx}"}]

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def describe_chunk(self, messages):
            described.append(messages[0]["content"])
            return f"generated-{len(described)}"

    monkeypatch.setattr("video_reader.steps.vlm_understanding.build_messages", fake_build_messages)
    monkeypatch.setattr("video_reader.steps.vlm_understanding.VlmClient", FakeClient)

    run(paths, Settings(_env_file=None))

    chunk_1 = json.loads((paths.chunks_dir / "000001.json").read_text(encoding="utf-8"))
    chunk_2 = json.loads((paths.chunks_dir / "000002.json").read_text(encoding="utf-8"))
    chunk_3 = json.loads((paths.chunks_dir / "000003.json").read_text(encoding="utf-8"))

    assert chunk_1["processed"] is True
    assert chunk_1["chunk_description"] == "desc-1"
    assert chunk_2["processed"] is True
    assert chunk_2["chunk_description"] == "generated-1"
    assert chunk_3["processed"] is True
    assert chunk_3["chunk_description"] == "generated-2"
    assert built_contexts == [[1], [1, 2]]
    assert described == ["chunk-2", "chunk-3"]


def test_run_stops_after_first_failed_chunk(tmp_path, monkeypatch):
    paths = TaskPaths(tmp_path)
    paths.frames_dir.mkdir(parents=True)
    (paths.frames_dir / "000000000.jpg").write_bytes(b"frame-1")
    (paths.frames_dir / "000005000.jpg").write_bytes(b"frame-2")
    paths.chunks_dir.mkdir(parents=True)

    _write_chunk(paths.chunks_dir / "000001.json", idx=1, processed=False, chunk_description=None)
    _write_chunk(paths.chunks_dir / "000002.json", idx=2, processed=False, chunk_description=None)

    def fake_build_messages(frames_dir, previous_chunks, current_chunk):
        return [{"role": "system", "content": f"chunk-{current_chunk.idx}"}]

    class FailingClient:
        def __init__(self, **kwargs):
            pass

        def describe_chunk(self, messages):
            raise RuntimeError(f"boom {messages[0]['content']}")

    monkeypatch.setattr("video_reader.steps.vlm_understanding.build_messages", fake_build_messages)
    monkeypatch.setattr("video_reader.steps.vlm_understanding.VlmClient", FailingClient)

    with pytest.raises(RuntimeError, match="chunk 1"):
        run(paths, Settings(_env_file=None))

    chunk_1 = json.loads((paths.chunks_dir / "000001.json").read_text(encoding="utf-8"))
    chunk_2 = json.loads((paths.chunks_dir / "000002.json").read_text(encoding="utf-8"))
    assert chunk_1["processed"] is False
    assert chunk_1["chunk_description"] is None
    assert chunk_2["processed"] is False
    assert chunk_2["chunk_description"] is None


def test_run_requires_chunk_files(tmp_path):
    paths = TaskPaths(tmp_path)
    paths.chunks_dir.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="found no chunk files"):
        run(paths, Settings(_env_file=None))
```

Append these imports and this test to `tests/test_pipeline.py`:

```python
from video_reader.config import Settings
from video_reader.paths import TaskPaths
from video_reader.pipeline import PipelineContext, default_steps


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
```

- [ ] **Step 2: Run the step and pipeline tests to verify they fail**

Run:

```bash
uv run pytest tests/test_vlm_understanding.py tests/test_pipeline.py::test_default_process_chunk_step_uses_vlm_understanding -v
```

Expected: FAIL because `vlm_understanding.py` does not exist and the pipeline still imports the placeholder step.

- [ ] **Step 3: Implement the sequential VLM understanding step**

Create `video_reader/steps/vlm_understanding.py`:

```python
"""
@file vlm_understanding.py
@description Processes chunk files sequentially with a remote VLM and rewrites tail chunks from the first unfinished gap.

Dependencies:
- Depends on `video_reader.config` for VLM runtime settings.
- Depends on `video_reader.models` for chunk data validation.
- Depends on `video_reader.paths` for chunk and frame locations.
- Depends on `video_reader.vlm_client` for remote VLM requests.
- Depends on `video_reader.vlm_prompt` for multimodal prompt construction.
"""

import json
import os
from pathlib import Path

from video_reader.config import Settings
from video_reader.models import Chunk
from video_reader.paths import TaskPaths
from video_reader.vlm_client import VlmClient
from video_reader.vlm_prompt import build_messages


def _write_chunk_atomic(path: Path, chunk: Chunk) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _load_chunk(path: Path) -> Chunk:
    return Chunk.model_validate_json(path.read_text(encoding="utf-8"))


def _completed_prefix_length(chunk_paths: list[Path]) -> int:
    prefix = 0
    for path in chunk_paths:
        chunk = _load_chunk(path)
        if not chunk.processed or not chunk.chunk_description:
            break
        prefix += 1
    return prefix


def _reset_chunk(path: Path) -> None:
    chunk = _load_chunk(path)
    chunk.processed = False
    chunk.chunk_description = None
    _write_chunk_atomic(path, chunk)


def _previous_chunks(chunk_paths: list[Path], current_index: int, count: int) -> list[Chunk]:
    if count == 0:
        return []
    start = max(0, current_index - count)
    return [_load_chunk(path) for path in chunk_paths[start:current_index]]


def run(paths: TaskPaths, settings: Settings) -> None:
    chunk_paths = sorted(paths.chunks_dir.glob("*.json"))
    if not chunk_paths:
        raise RuntimeError("process_chunks found no chunk files")

    prefix_length = _completed_prefix_length(chunk_paths)
    for path in chunk_paths[prefix_length:]:
        _reset_chunk(path)

    client = VlmClient(
        base_url=settings.vlm_base_url,
        model=settings.vlm_model,
        timeout_seconds=settings.vlm_timeout_seconds,
        api_key=settings.vlm_api_key,
    )

    total_chunks = len(chunk_paths)
    for index, path in enumerate(chunk_paths):
        chunk = _load_chunk(path)
        if index < prefix_length:
            print(f"[process_chunks] 跳过已完成 chunk {index + 1}/{total_chunks}: {path.stem}", flush=True)
            continue

        print(f"[process_chunks] 处理 chunk {index + 1}/{total_chunks}: {path.stem}", flush=True)
        previous_chunks = _previous_chunks(chunk_paths, index, settings.vlm_previous_chunk_count)
        messages = build_messages(
            frames_dir=paths.frames_dir,
            previous_chunks=previous_chunks,
            current_chunk=chunk,
        )

        try:
            chunk.chunk_description = client.describe_chunk(messages)
        except Exception as exc:
            raise RuntimeError(f"chunk {chunk.idx} failed: {exc}") from exc

        chunk.processed = True
        _write_chunk_atomic(path, chunk)
```

Modify `video_reader/pipeline.py` to:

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
```

Delete the obsolete placeholder files:

```bash
rm video_reader/steps/placeholder_understanding.py tests/test_placeholder_understanding.py
```

- [ ] **Step 4: Run the new step tests and the focused pipeline test**

Run:

```bash
uv run pytest tests/test_vlm_understanding.py tests/test_pipeline.py::test_default_process_chunk_step_uses_vlm_understanding -v
```

Expected: PASS.

- [ ] **Step 5: Run the broader pipeline-related regression tests**

Run:

```bash
uv run pytest tests/test_pipeline.py tests/test_summary.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add video_reader/steps/vlm_understanding.py video_reader/pipeline.py tests/test_vlm_understanding.py tests/test_pipeline.py
git rm video_reader/steps/placeholder_understanding.py tests/test_placeholder_understanding.py
git commit -m "feat: process chunks with remote VLM"
```

### Task 5: Update Package Documentation And Final Verification

**Files:**
- Modify: `README.md`
- Modify: `video_reader/README.md`
- Modify: `video_reader/steps/README.md`

- [ ] **Step 1: Update the root README for VLM configuration and behavior**

Edit `README.md` so the quick-start section includes the new VLM variables and the module list reflects real VLM understanding:

```markdown
# Video Reader

Video Reader 是一个 Python CLI 工具，用于把本地视频处理成可阅读的视频理解报告。任务目录保存 `state.json`、中间产物、处理进度和最终报告；`process_chunks` 步骤会调用远端 `llama-server` 提供的 OpenAI 风格 VLM API，对每个 chunk 生成视频内容理解。

## 快速开始

准备环境变量：

    cp .env.example .env

至少确认以下 VLM 配置：

    VLM_BASE_URL=http://127.0.0.1:8080/v1
    VLM_MODEL=qwen2.5-vl
    VLM_TIMEOUT_SECONDS=300
    VLM_PREVIOUS_CHUNK_COUNT=2

创建任务：

    video-reader init /path/to/input.mp4 -o understand-video-260511171040

运行处理：

    video-reader run understand-video-260511171040

`run` 会在标准输出中实时打印当前步骤；其中 `downsample` 会直接透传 `ffmpeg` 日志，`asr` 会逐段打印识别进度，`process_chunks` 会按顺序打印跳过和处理的 chunk。

## 模块列表

| 模块 | 职责 |
| --- | --- |
| `video_reader` | CLI、配置、状态模型、任务路径、VLM 调用、状态持久化和 pipeline 调度 |
| `video_reader.steps` | 下采样、抽帧、ASR、chunk 生成、VLM 理解和报告生成步骤 |
```

- [ ] **Step 2: Update the package README to include VLM modules**

Edit `video_reader/README.md` to:

```markdown
# video_reader

## 模块职责

`video_reader` 是 Video Reader 的核心 Python 包，负责 CLI 入口、运行配置、任务状态模型、任务目录路径、状态持久化、VLM 请求封装和固定顺序 pipeline 调度。

## 对外接口

- `video_reader.cli:app`：Typer 应用对象。
- `video_reader.cli:main`：console script 入口。
- `video_reader.pipeline.Pipeline`：按 `state.json` 续跑任务，并打印步骤开始/完成日志。
- `video_reader.state_store.StateStore`：读取和更新任务状态。

## 内部结构

- `cli.py`：命令行入口。
- `config.py`：环境变量配置。
- `models.py`：持久化数据模型。
- `paths.py`：任务目录路径。
- `state_store.py`：状态文件读写和状态转换。
- `pipeline.py`：固定步骤调度。
- `vlm_prompt.py`：构造 VLM 多模态消息。
- `vlm_client.py`：发送 OpenAI 风格 VLM 请求。
- `steps/`：具体处理步骤。

## 依赖模块

- 依赖 `video_reader.steps` 执行具体视频处理步骤。
```

- [ ] **Step 3: Update the step README to reflect the new processor**

Edit `video_reader/steps/README.md` to:

```markdown
# video_reader.steps

## 模块职责

`video_reader.steps` 保存 Video Reader pipeline 的具体处理步骤。每个步骤只负责自己的输入、输出、覆盖行为和最小校验。

## 对外接口

- `downsample.run(paths, input_video)`：生成 `downsampled.mp4`，并透传 `ffmpeg` 日志。
- `frames.run(paths, frame_interval_seconds)`：生成 `frames/*.jpg`。
- `asr.run(paths, settings)`：生成 `segments.json`，并逐段打印识别进度。
- `chunks.run(paths, chunk_duration_seconds)`：生成 `chunks/*.json`。
- `vlm_understanding.run(paths, settings)`：重置非连续完成 tail chunk，按顺序调用 VLM 更新 chunk 描述，并打印 chunk 处理进度。
- `summary.run(paths, input_video)`：生成 `video_summary.md`。

## 内部结构

- `downsample.py`：调用 ffmpeg 下采样。
- `frames.py`：调用 ffmpeg 抽帧。
- `asr.py`：调用 faster-whisper 生成字幕片段。
- `chunks.py`：读取视频时长并按固定窗口组织 chunk。
- `vlm_understanding.py`：调用远端 VLM 顺序理解 chunk。
- `summary.py`：汇总 chunk 生成 Markdown 报告。

## 依赖模块

- 依赖 `video_reader.config` 获取运行配置。
- 依赖 `video_reader.models` 读写结构化 JSON 数据。
- 依赖 `video_reader.paths` 定位任务目录产物。
```

- [ ] **Step 4: Run the full focused verification suite**

Run:

```bash
uv run pytest \
  tests/test_config.py \
  tests/test_vlm_prompt.py \
  tests/test_vlm_client.py \
  tests/test_vlm_understanding.py \
  tests/test_pipeline.py \
  tests/test_summary.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md video_reader/README.md video_reader/steps/README.md
git commit -m "docs: document VLM chunk understanding"
```

## Self-Review

- Spec coverage:
  - VLM settings and `300` second default are covered in Task 1.
  - OpenAI-compatible multimodal request construction with base64 images is covered in Task 2 and Task 3.
  - Strict sequential chunk cleanup, reset, and processing semantics are covered in Task 4.
  - Root/module/step documentation updates are covered in Task 5.
- Placeholder scan:
  - No `TODO`, `TBD`, or deferred implementation markers remain.
  - Every task includes concrete file paths, code, commands, and expected results.
- Type consistency:
  - `Settings.vlm_previous_chunk_count`, `VlmClient.describe_chunk`, and `vlm_understanding.run(paths, settings)` are named consistently across all tasks.
