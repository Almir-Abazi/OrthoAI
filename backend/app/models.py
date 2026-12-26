from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, Integer, String,
                        Text, func, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Upload(Base):
    __tablename__ = "uploads"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now(), index=True)

    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(80))
    content_type: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    image_width: Mapped[int] = mapped_column(Integer)
    image_height: Mapped[int] = mapped_column(Integer)

    looks_like_xray: Mapped[bool] = mapped_column(Boolean, default=True,
                                                  server_default=text("true"))
    input_warning: Mapped[str | None] = mapped_column(Text, nullable=True)

    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="upload", cascade="all, delete-orphan")


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now(), index=True)
    upload_id: Mapped[str] = mapped_column(
        ForeignKey("uploads.id", ondelete="CASCADE"), index=True)

    logit: Mapped[float] = mapped_column(Float)
    probability: Mapped[float] = mapped_column(Float)
    verdict: Mapped[str] = mapped_column(String(16), index=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, index=True)

    model_checkpoint: Mapped[str] = mapped_column(String(255))
    checkpoint_epoch: Mapped[int | None] = mapped_column(Integer, nullable=True)
    calibration_method: Mapped[str] = mapped_column(String(32))
    review_lo: Mapped[float] = mapped_column(Float)
    review_hi: Mapped[float] = mapped_column(Float)
    provisional_model: Mapped[bool] = mapped_column(Boolean, default=False)

    gradcam_filename: Mapped[str | None] = mapped_column(String(80), nullable=True)

    detections_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    detector_checkpoint: Mapped[str | None] = mapped_column(String(120), nullable=True)
    detection_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inference_ms: Mapped[int] = mapped_column(Integer)

    upload: Mapped[Upload] = relationship(back_populates="analyses")
    feedback: Mapped[list["Feedback"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan",
        order_by="Feedback.created_at")


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now())
    analysis_id: Mapped[str] = mapped_column(
        ForeignKey("analyses.id", ondelete="CASCADE"), index=True)

    assessment: Mapped[str] = mapped_column(String(16), index=True)
    corrected_verdict: Mapped[str | None] = mapped_column(String(16), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    analysis: Mapped[Analysis] = relationship(back_populates="feedback")
