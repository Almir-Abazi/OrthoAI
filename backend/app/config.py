from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _flag(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


def _path(name: str, default: str) -> Path:
    raw = Path(_env(name, default))
    return raw if raw.is_absolute() else (ROOT / raw)


def database_url() -> str:
    explicit = os.environ.get("DATABASE_URL")
    if explicit:
        return explicit
    return URL.create(
        "postgresql+psycopg",
        username=_env("POSTGRES_USER", "orthoai"),
        password=_env("POSTGRES_PASSWORD", "orthoai"),
        host=_env("POSTGRES_HOST", "localhost"),
        port=int(_env("POSTGRES_PORT", "5432")),
        database=_env("POSTGRES_DB", "orthoai"),
    ).render_as_string(hide_password=False)


DATABASE_URL = database_url()

MODEL_PATH = _path("MODEL_PATH", "ml/models/best.pt")
CALIBRATION_PATH = _path("CALIBRATION_PATH", "ml/models/calibration.json")

DETECTOR_PATH = _path("DETECTOR_PATH", "ml/models/yolo/yolo11n-640/weights/best.pt")
DETECTOR_IMGSZ = int(os.environ.get("DETECTOR_IMGSZ", "640"))
DETECTOR_CONF = float(os.environ.get("DETECTOR_CONF", "0.364"))
DETECTOR_ALLOW_UNFINISHED = _flag("DETECTOR_ALLOW_UNFINISHED", False)
UPLOAD_DIR = _path("UPLOAD_DIR", "data/uploads")

MAX_IMAGE_PIXELS = int(_env("MAX_IMAGE_PIXELS", str(50_000_000)))

MAX_UPLOAD_MB = int(_env("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {
    e.strip().lower().lstrip(".")
    for e in _env("ALLOWED_EXTENSIONS", "jpg,jpeg,png,dcm,dicom").split(",")
    if e.strip()
}

TORCH_NUM_THREADS = int(_env("TORCH_NUM_THREADS", "2"))

CORS_ORIGINS = [o.strip() for o in _env(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]

DISCLAIMER = (
    "Research prototype for decision support. This output is not a medical "
    "diagnosis and must be reviewed by a qualified health professional."
)
