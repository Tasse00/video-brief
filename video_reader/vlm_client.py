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
