from video_reader.config import Settings


def test_settings_defaults():
    settings = Settings()

    assert settings.model_name == "large-v3"
    assert settings.device == "cpu"
    assert settings.compute_type == "int8"
    assert settings.frame_interval_seconds == 5
    assert settings.chunk_duration_seconds == 120
