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
