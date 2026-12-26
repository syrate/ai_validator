"""Tests for POST /describe/scene.

Covers: the happy-path wiring (decode -> call GeminiValidator.describe_scene_with_video
-> response), the >25MB payload -> 413 guard, and missing auth -> 401/403.
"""
import base64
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
# dependency-version mismatch unrelated to this feature (nvidia_validator.py
# is out of scope for this task), so shim the old module path here rather
# than touching that file.
if "instructor.retry" not in sys.modules:
    try:
        import instructor.retry  # noqa: F401
    except ModuleNotFoundError:
        import instructor.core.retry as _instructor_core_retry

        sys.modules["instructor.retry"] = _instructor_core_retry

from fastapi.testclient import TestClient

from main import app
from src.app.settings import settings
from src.app.routers import validate as validate_router

client = TestClient(app)

AUTH_HEADERS = {"X-API-Key": settings.validator_api_key}


def _video_b64(size_bytes: int = 16) -> str:
    return base64.b64encode(b"\x00" * size_bytes).decode("utf-8")


def test_describe_scene_success(monkeypatch):
    def fake_describe_scene_with_video(video_bytes):
        return {"success": True, "scene_narration": "A delivery truck backs into the loading dock."}

    monkeypatch.setattr(
        validate_router._gemini_validator,
        "describe_scene_with_video",
        fake_describe_scene_with_video,
    )

    payload = {"video_base64": _video_b64()}

    response = client.post("/describe/scene", json=payload, headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert response.json()["scene_narration"] == "A delivery truck backs into the loading dock."


def test_describe_scene_rejects_oversized_video():
    oversized = base64.b64encode(b"0" * (26 * 1024 * 1024)).decode()
    response = client.post("/describe/scene", json={"video_base64": oversized}, headers=AUTH_HEADERS)
    assert response.status_code == 413


def test_describe_scene_requires_auth():
    # api_key_auth's X-API-Key header is required, so FastAPI's own request
    # validation rejects a request missing it entirely with 422, before the
    # dependency's own 401 check ever runs (same behavior as every other
    # api_key_auth-gated endpoint in this app, e.g. /validate/alert). Sending
    # a present-but-wrong key exercises that dependency's 401 path instead.
    response = client.post(
        "/describe/scene",
        json={"video_base64": "Zm9v"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert response.status_code in (401, 403)


def test_describe_scene_validator_error_returns_500(monkeypatch):
    def fake_describe_scene_with_video(video_bytes):
        return {"success": False, "error": "Gemini response 'scene_narration' field is not a string"}

    monkeypatch.setattr(
        validate_router._gemini_validator,
        "describe_scene_with_video",
        fake_describe_scene_with_video,
    )

    payload = {"video_base64": _video_b64()}

    response = client.post("/describe/scene", json=payload, headers=AUTH_HEADERS)

    assert response.status_code == 500
