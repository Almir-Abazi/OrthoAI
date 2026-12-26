from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

Verdict = Literal["fracture", "no_fracture", "needs_review"]
Assessment = Literal["correct", "wrong"]


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


UtcDatetime = Annotated[datetime, AfterValidator(_as_utc)]


class UploadOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: UtcDatetime
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str
    image_width: int
    image_height: int
    duplicate_of: str | None = Field(
        None, description="id of an earlier upload with identical bytes, if any")
    looks_like_xray: bool = True
    input_warning: str | None = None


class AnalyzeIn(BaseModel):
    upload_id: str = Field(..., description="id returned by POST /upload")


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: UtcDatetime
    assessment: Assessment
    corrected_verdict: Verdict | None = None
    note: str | None = None


class DetectionOut(BaseModel):
    x0: float = Field(..., ge=0.0, le=1.0)
    y0: float = Field(..., ge=0.0, le=1.0)
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: UtcDatetime
    upload_id: str
    original_filename: str

    probability: float = Field(..., description="calibrated P(fracture), 0..1")
    logit: float = Field(..., description="raw network output, before calibration")
    verdict: Verdict
    needs_review: bool

    calibration_method: str
    review_lo: float
    review_hi: float
    model_checkpoint: str
    checkpoint_epoch: int | None = None
    provisional_model: bool
    inference_ms: int

    gradcam_url: str | None = None
    image_url: str | None = None
    looks_like_xray: bool = True
    input_warning: str | None = Field(
        None, description="set when the upload does not look like a radiograph at all")
    detections: list[DetectionOut] = Field(
        default_factory=list,
        description="detector boxes in unit coordinates, highest confidence first; "
                    "empty when no detector is loaded or nothing was found")
    detector_checkpoint: str | None = None
    detection_ms: int | None = None
    feedback: list[FeedbackOut] = []
    disclaimer: str


class HistoryOut(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[AnalysisOut]


class FeedbackIn(BaseModel):
    analysis_id: str
    assessment: Assessment = Field(..., description="'correct' or 'wrong'")
    corrected_verdict: Verdict | None = Field(
        None, description="what the doctor says it really is; only for 'wrong'")
    note: str | None = Field(None, max_length=2000)


class HealthOut(BaseModel):
    status: str
    database: str
    model_loaded: bool
    checkpoint: str
    checkpoint_epoch: int | None = None
    input_size: int
    provisional_model: bool
    calibration: dict
    torch_threads: int
    error: str | None = None
