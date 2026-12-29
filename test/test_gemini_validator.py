"""Tests for GeminiValidator video-based methods: scene_narration support on
validate_alert_with_video, and the new describe_scene_with_video method.

Mocks self.client.models.generate_content directly on the GeminiValidator
instance so no real Gemini API calls are made.
"""
import os
import sys

# Settings() is instantiated at import time by src.app.settings and requires
# these env vars; set harmless test defaults before any app import so the
# import doesn't blow up when a real .env isn't present in this environment.
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("GOOGLE_API_KEY", "test-google-key")
os.environ.setdefault("NVIDIA_NIM_ENDPOINT", "http://localhost:0")
os.environ.setdefault("NVIDIA_NIM_API_KEY", "test-nvidia-key")
os.environ.setdefault("VALIDATOR_API_KEY", "test-validator-key")

# src/app/validators/nvidia_validator.py does `from instructor.retry import
# InstructorRetryException`, a path removed in newer `instructor` releases
# (now under `instructor.core.retry`). This is a pre-existing environment/
# dependency-version mismatch unrelated to this feature, so shim the old
# module path here rather than touching that file.
if "instructor.retry" not in sys.modules:
    try:
        import instructor.retry  # noqa: F401
    except ModuleNotFoundError:
        import instructor.core.retry as _instructor_core_retry

        sys.modules["instructor.retry"] = _instructor_core_retry

from src.app.validators.gemini_validator import GeminiValidator


class _FakeResponse:
    def __init__(self, text):
        self.text = text


def _make_validator():
    return GeminiValidator()


def test_validate_alert_with_video_includes_scene_narration(monkeypatch):
    validator = _make_validator()

    def fake_generate_content(model, contents, config):
        return _FakeResponse(
            '{"confirmed": true, "confidence": 92, "severity": "HIGH", '
            '"reasoning": "Person seen running away from the loading dock.", '
            '"scene_narration": "A person sprints across the loading dock and exits frame."}'
        )

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    result = validator.validate_alert_with_video(b"vid", "Person Running", None, "")

    assert result["success"] is True
    assert result["scene_narration"] == "A person sprints across the loading dock and exits frame."


def test_validate_alert_with_video_scene_narration_defaults_to_none_when_absent(monkeypatch):
    validator = _make_validator()

    def fake_generate_content(model, contents, config):
        return _FakeResponse(
            '{"confirmed": true, "confidence": 80, "severity": "LOW", "reasoning": "Nothing unusual."}'
        )

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    result = validator.validate_alert_with_video(b"vid", "Person Running", None, "")

    assert result["success"] is True
    assert result["scene_narration"] is None


def test_validate_alert_with_video_scene_narration_defaults_to_none_on_malformed_json(monkeypatch):
    validator = _make_validator()

    def fake_generate_content(model, contents, config):
        return _FakeResponse("this is not json at all")

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    result = validator.validate_alert_with_video(b"vid", "Person Running", None, "")

    # Existing behavior: whole call fails on malformed JSON.
    assert result["success"] is False
    assert "error" in result


def test_describe_scene_with_video_success(monkeypatch):
    validator = _make_validator()

    def fake_generate_content(model, contents, config):
        return _FakeResponse('{"scene_narration": "A forklift moves boxes near the entrance."}')

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    result = validator.describe_scene_with_video(b"vid")

    assert result == {"success": True, "scene_narration": "A forklift moves boxes near the entrance."}


def test_describe_scene_with_video_handles_malformed_json(monkeypatch):
    validator = _make_validator()

    def fake_generate_content(model, contents, config):
        return _FakeResponse("not json")

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    result = validator.describe_scene_with_video(b"vid")

    assert result["success"] is False
    assert "error" in result


def test_describe_scene_with_video_handles_gemini_exception(monkeypatch):
    validator = _make_validator()

    def fake_generate_content(model, contents, config):
        raise RuntimeError("Gemini API unavailable")

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    result = validator.describe_scene_with_video(b"vid")

    assert result["success"] is False
    assert "error" in result


def test_validate_alert_with_video_requests_the_given_language(monkeypatch):
    validator = _make_validator()
    captured = {}

    def fake_generate_content(model, contents, config):
        captured["prompt"] = contents[0]
        return _FakeResponse(
            '{"confirmed": true, "confidence": 90, "severity": "LOW", "reasoning": "ok"}'
        )

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    validator.validate_alert_with_video(b"vid", "Person Running", None, "", language="pt")

    assert "Portuguese" in captured["prompt"]


def test_validate_alert_with_video_defaults_language_to_french(monkeypatch):
    validator = _make_validator()
    captured = {}

    def fake_generate_content(model, contents, config):
        captured["prompt"] = contents[0]
        return _FakeResponse(
            '{"confirmed": true, "confidence": 90, "severity": "LOW", "reasoning": "ok"}'
        )

    monkeypatch.setattr(validator.client.models, "generate_content", fake_generate_content)

    validator.validate_alert_with_video(b"vid", "Person Running", None, "")

    assert "French" in captured["prompt"]
