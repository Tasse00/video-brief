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
        return FakeResponse({"choices": [{"message": {"content": "画面主体:\n- 主持人展示幻灯片。"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = VlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="gpt-4.1-mini",
        timeout_seconds=300,
        api_key="secret",
    )
    text = client.complete([{"role": "system", "content": "prompt"}])

    assert text == "画面主体:\n- 主持人展示幻灯片。"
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
