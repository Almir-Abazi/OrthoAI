from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import (APIRouter, Depends, File, HTTPException, Query, Request,
                     UploadFile)
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from image_io import to_rgb8
from . import config, storage
from .db import get_session
from .detection import detector
from .inference import ModelUnavailable, service
from .models import Analysis, Feedback, Upload
from .schemas import (AnalysisOut, AnalyzeIn, DetectionOut, FeedbackIn,
                      FeedbackOut, HealthOut, HistoryOut, UploadOut)

router = APIRouter()
log = logging.getLogger("orthoai")


def _to_out(analysis: Analysis) -> AnalysisOut:
    return AnalysisOut(
        id=analysis.id,
        created_at=analysis.created_at,
        upload_id=analysis.upload_id,
        original_filename=analysis.upload.original_filename,
        probability=analysis.probability,
        logit=analysis.logit,
        verdict=analysis.verdict,
        needs_review=analysis.needs_review,
        calibration_method=analysis.calibration_method,
        review_lo=analysis.review_lo,
        review_hi=analysis.review_hi,
        model_checkpoint=analysis.model_checkpoint,
        checkpoint_epoch=analysis.checkpoint_epoch,
        provisional_model=analysis.provisional_model,
        inference_ms=analysis.inference_ms,
        gradcam_url=(f"/analyses/{analysis.id}/gradcam"
                     if analysis.gradcam_filename else None),
        image_url=f"/analyses/{analysis.id}/image",
        feedback=[FeedbackOut.model_validate(f) for f in analysis.feedback],
        looks_like_xray=analysis.upload.looks_like_xray,
        input_warning=analysis.upload.input_warning,
        detections=[DetectionOut(**b) for b in json.loads(analysis.detections_json or "[]")],
        detector_checkpoint=analysis.detector_checkpoint,
        detection_ms=analysis.detection_ms,
        disclaimer=config.DISCLAIMER,
    )


def _get_analysis(session: Session, analysis_id: str) -> Analysis:
    stmt = (select(Analysis)
            .options(selectinload(Analysis.feedback), selectinload(Analysis.upload))
            .where(Analysis.id == analysis_id))
    analysis = session.scalars(stmt).one_or_none()
    if analysis is None:
        raise HTTPException(404, f"No analysis with id {analysis_id}")
    return analysis


def _serve(filename: str | None, media_type: str, missing: str) -> FileResponse:
    if not filename:
        raise HTTPException(404, missing)
    path: Path = config.UPLOAD_DIR / filename
    if not path.exists():
        raise HTTPException(404, f"{missing} (the stored file is gone)")
    return FileResponse(path, media_type=media_type)


def backfill_xray_flags(log=None, limit: int = 5000) -> int:
    from PIL import Image

    from .db import SessionLocal

    filled = 0
    with SessionLocal() as session:
        rows = session.scalars(
            select(Upload).where(Upload.input_warning.is_(None)).limit(limit)).all()
        for row in rows:
            path = config.UPLOAD_DIR / row.stored_filename
            if not path.exists():
                continue
            try:
                with Image.open(path) as im:
                    plausible, warning = storage.xray_plausibility(to_rgb8(im))
            except Exception as exc:
                if log:
                    log.warning("backfill skipped %s: %s", row.id, exc)
                continue
            if not plausible:
                row.looks_like_xray = False
                row.input_warning = warning
                filled += 1
        session.commit()
    return filled


@router.get("/health", response_model=HealthOut, tags=["meta"])
def health(session: Session = Depends(get_session)) -> HealthOut:
    """Reports the two things that can be broken independently: the database and the model. The API stays up without a checkpoint - history and feedback keep working - so 'degraded' is a real state, not a synonym for down."""
    try:
        session.execute(select(1))
        database = "ok"
    except Exception as exc:
        database = f"error: {type(exc).__name__}"

    st = service.status()
    ok = st["model_loaded"] and database == "ok"
    return HealthOut(status="ok" if ok else "degraded", database=database, **st)


@router.post("/upload", response_model=UploadOut, tags=["analysis"])
def upload(request: Request, file: UploadFile = File(...),
           session: Session = Depends(get_session)) -> UploadOut:
    """Validate an X-ray and store it. Returns the id that /analyze consumes."""
    raw = b""
    try:
        storage.check_declared_size(request.headers.get("content-length"))
        ext = storage.check_extension(file.filename or "")
        raw = storage.read_limited(file.file)
        decoded = storage.decode_upload(raw, ext)
        plausible, warning = storage.xray_plausibility(decoded.image)
    except storage.UploadRejected as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        file.file.close()
        raw = b""

    data = decoded.data
    digest = storage.sha256(data)
    earlier = session.scalars(
        select(Upload.id).where(Upload.sha256 == digest)
        .order_by(Upload.created_at).limit(1)).one_or_none()

    row = Upload(
        original_filename=(decoded.filename or file.filename or "upload")[:255],
        stored_filename=storage.store(data, decoded.ext),
        content_type=decoded.content_type,
        size_bytes=len(data),
        sha256=digest,
        image_width=decoded.width,
        image_height=decoded.height,
        looks_like_xray=plausible,
        input_warning=warning,
    )
    session.add(row)
    session.commit()
    out = UploadOut.model_validate(row)
    out.duplicate_of = earlier
    return out


@router.post("/analyze", response_model=AnalysisOut, tags=["analysis"])
def analyze(body: AnalyzeIn, session: Session = Depends(get_session)) -> AnalysisOut:
    """Run the classifier on a stored upload and record the decision."""
    up = session.get(Upload, body.upload_id)
    if up is None:
        raise HTTPException(404, f"No upload with id {body.upload_id}")

    path = config.UPLOAD_DIR / up.stored_filename
    if not path.exists():
        raise HTTPException(410, "The uploaded file is no longer on disk; upload it again.")

    from PIL import Image

    with Image.open(path) as im:
        image = to_rgb8(storage.upright(im))

    detected = detector.available
    boxes, detect_ms = [], 0
    if detected:
        try:
            boxes, detect_ms = detector.detect(image)
        except Exception as exc:
            log.warning("detection failed for upload %s: %s", up.id, exc)
            detected = False

    try:
        result = service.analyze(image)
    except ModelUnavailable as exc:
        raise HTTPException(503, f"The model is not loaded: {exc}") from exc

    analysis = Analysis(
        upload_id=up.id,
        logit=result["logit"],
        probability=result["probability"],
        verdict=result["verdict"],
        needs_review=result["needs_review"],
        model_checkpoint=str(service.checkpoint),
        checkpoint_epoch=service.epoch,
        calibration_method=service.calibration["method"],
        review_lo=service.calibration["review_lo"],
        review_hi=service.calibration["review_hi"],
        provisional_model=service.provisional,
        inference_ms=result["inference_ms"],
        detections_json=json.dumps([b.as_dict() for b in boxes]) if boxes else None,
        detector_checkpoint=detector.checkpoint.name if detected else None,
        detection_ms=detect_ms if detected else None,
    )
    session.add(analysis)
    session.flush()
    analysis.gradcam_filename = storage.store_bytes(
        result["gradcam_png"], f"{analysis.id}_gradcam.png")
    session.commit()

    session.refresh(analysis)
    return _to_out(analysis)


@router.get("/history", response_model=HistoryOut, tags=["analysis"])
def history(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    needs_review: bool | None = Query(None, description="filter to deferred cases only"),
    session: Session = Depends(get_session),
) -> HistoryOut:
    """Most recent first, paginated. Unpaginated history is a demo that gets slower every time it is used."""
    where = [] if needs_review is None else [Analysis.needs_review == needs_review]
    total = session.scalar(select(func.count()).select_from(Analysis).where(*where)) or 0
    stmt = (select(Analysis)
            .options(selectinload(Analysis.feedback), selectinload(Analysis.upload))
            .where(*where)
            .order_by(Analysis.created_at.desc(), Analysis.id)
            .limit(limit).offset(offset))
    items = [_to_out(a) for a in session.scalars(stmt).all()]
    return HistoryOut(total=total, limit=limit, offset=offset, items=items)


@router.get("/analyses/{analysis_id}", response_model=AnalysisOut, tags=["analysis"])
def get_analysis(analysis_id: str, session: Session = Depends(get_session)) -> AnalysisOut:
    return _to_out(_get_analysis(session, analysis_id))


@router.get("/analyses/{analysis_id}/gradcam", tags=["analysis"])
def get_gradcam(analysis_id: str, session: Session = Depends(get_session)) -> FileResponse:
    analysis = _get_analysis(session, analysis_id)
    return _serve(analysis.gradcam_filename, "image/png", "No Grad-CAM for this analysis")


@router.get("/analyses/{analysis_id}/image", tags=["analysis"])
def get_image(analysis_id: str, session: Session = Depends(get_session)) -> FileResponse:
    analysis = _get_analysis(session, analysis_id)
    return _serve(analysis.upload.stored_filename, analysis.upload.content_type,
                  "The original image is not available")


@router.post("/feedback", response_model=FeedbackOut, status_code=201, tags=["feedback"])
def post_feedback(body: FeedbackIn, session: Session = Depends(get_session)) -> FeedbackOut:
    """Record a doctor's verdict on one analysis. Appended, never overwritten."""
    if session.get(Analysis, body.analysis_id) is None:
        raise HTTPException(404, f"No analysis with id {body.analysis_id}")
    if body.assessment == "wrong" and body.corrected_verdict is None:
        raise HTTPException(
            422, "Marking an analysis wrong needs corrected_verdict: what is it really?")

    row = Feedback(
        analysis_id=body.analysis_id,
        assessment=body.assessment,
        corrected_verdict=body.corrected_verdict,
        note=body.note,
    )
    session.add(row)
    session.commit()
    return FeedbackOut.model_validate(row)
