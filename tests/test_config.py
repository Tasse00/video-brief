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
