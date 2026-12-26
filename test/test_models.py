"""Tests for the Pydantic models in src.app.models.

Covers the scene_narration field on AlertValidationResponse and the new
SceneDescriptionRequest / SceneDescriptionResponse models.
"""
from src.app.models import (
    AlertValidationResponse,
    SceneDescriptionRequest,
    SceneDescriptionResponse,
)


def test_alert_validation_response_accepts_scene_narration():
    resp = AlertValidationResponse(
        confirmed=True, confidence=80, severity="LOW",
        reasoning="r", scene_narration="a person walks by",
    )
    assert resp.scene_narration == "a person walks by"


def test_alert_validation_response_scene_narration_optional():
    resp = AlertValidationResponse(confirmed=True, confidence=80, severity="LOW", reasoning="r")
    assert resp.scene_narration is None


def test_scene_description_request_response_roundtrip():
    req = SceneDescriptionRequest(video_base64="Zm9v")
    assert req.video_base64 == "Zm9v"
    resp = SceneDescriptionResponse(scene_narration=None)
    assert resp.scene_narration is None
