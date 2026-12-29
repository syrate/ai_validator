from pydantic import BaseModel, Field ,RootModel
from typing import Any, List, Literal, Optional, Dict

class BBox(BaseModel):
    x: int
    y: int
    width: int
    height: int

class ValidateRequest(BaseModel):
    image_base64: str
    # bbox: BBox
    bbox: Optional[BBox] = None   # <-- bbox is now optional
    task: Literal["lpr", "lpd", "age", "gender"]   #restrict to only these options
    validator: Literal["openai", "gemini", "nvidia"]   #restrict to only these options


class NvidiaAttributesRequest(BaseModel):
    image_base64: str
    bbox: Optional[BBox] = None
    detection_type: Literal["car", "body", "face"]
    # optional: the validator string isn't necessary here since this endpoint
    # is dedicated to NVIDIA attributes extraction.

class ValidatorResult(BaseModel):
    label: str
    confidence: int = Field(..., ge=1, le=100)
    detail: Optional[str] = None  # Additional info if needed

class ValidateResponse(RootModel[Dict[str, ValidatorResult]]):
    root: Dict[str, ValidatorResult]


class SafetyPerformanceCategoryMetric(BaseModel):
    category: str
    label: str
    currentScore: int
    previousScore: int
    currentViolations: int
    previousViolations: int


class SafetyRecommendationsRequest(BaseModel):
    period: str
    overallScore: int
    previousOverallScore: int
    categories: List[SafetyPerformanceCategoryMetric]


class SafetyRecommendation(BaseModel):
    title: str
    description: str


class SafetyRecommendationsResponse(BaseModel):
    recommendations: List[SafetyRecommendation]


class AlertValidationRequest(BaseModel):
    video_base64: str
    detection_label: str          # e.g. "Person Running" — what the box/rule claims happened
    detection_metadata: Optional[Any] = None   # raw dynamic_data (list or dict), passed through as context
    system_prompt: str            # the tenancy's configured validation_system_prompt (may be empty)
    language: Literal["en", "fr", "pt"] = "fr"


class AlertValidationResponse(BaseModel):
    confirmed: bool
    confidence: int = Field(..., ge=1, le=100)
    severity: Literal["UNKNOWN", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    reasoning: str
    scene_narration: Optional[str] = None


class SceneDescriptionRequest(BaseModel):
    video_base64: str


class SceneDescriptionResponse(BaseModel):
    scene_narration: Optional[str] = None
