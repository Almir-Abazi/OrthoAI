from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from image_io import to_rgb8
from . import config
from .dicom_io import DicomRejected, looks_like_dicom
from .dicom_io import to_png as dicom_to_png

_FORMAT_FOR_EXT = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG"}

DICOM_EXTENSIONS = {"dcm", "dicom"}

NEUTRAL_DICOM_NAME = "dicom-upload.dcm"


class UploadRejected(ValueError):
    pass


def allowed_formats() -> set[str]:
    return {_FORMAT_FOR_EXT[e] for e in config.ALLOWED_EXTENSIONS if e in _FORMAT_FOR_EXT}


def check_declared_size(content_length: str | None) -> None:
    if not content_length:
        return
    try:
        declared = int(content_length)
    except ValueError:
        return
    if declared > config.MAX_UPLOAD_BYTES:
        raise UploadRejected(
            f"File is larger than the {config.MAX_UPLOAD_MB} MB limit "
            f"({declared / (1024 * 1024):.1f} MB declared).")


def check_extension(filename: str) -> str:
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if not ext:
        raise UploadRejected("The file has no extension, so its type cannot be checked.")
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise UploadRejected(f"Extension '.{ext}' is not accepted. Allowed: {allowed}.")
    return ext


def read_limited(stream, limit: int = config.MAX_UPLOAD_BYTES, chunk: int = 1 << 20) -> bytes:
    buf = io.BytesIO()
    read = 0
    while True:
        block = stream.read(chunk)
        if not block:
            break
        read += len(block)
        if read > limit:
            raise UploadRejected(
                f"File is larger than the {config.MAX_UPLOAD_MB} MB limit.")
        buf.write(block)
    if read == 0:
        raise UploadRejected("The file is empty.")
    return buf.getvalue()


def upright(image: Image.Image) -> Image.Image:
    image.load()
    try:
        return ImageOps.exif_transpose(image)
    except Exception:
        return image


def decode_image(data: bytes) -> tuple[Image.Image, str, int, int]:
    try:
        with Image.open(io.BytesIO(data)) as probe:
            size = probe.size
            probe.verify()
            fmt = (probe.format or "").upper()
    except Image.DecompressionBombError as exc:
        raise UploadRejected(
            "This file declares an enormous image size and was refused before "
            "being decoded.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadRejected(
            "The file is not a readable image, whatever its extension says."
        ) from exc

    if size[0] * size[1] > config.MAX_IMAGE_PIXELS:
        raise UploadRejected(
            f"This image declares {size[0]} x {size[1]} pixels, over the "
            f"{config.MAX_IMAGE_PIXELS // 1_000_000} megapixel limit.")

    if fmt not in allowed_formats():
        allowed = ", ".join(sorted(allowed_formats()))
        raise UploadRejected(f"The file decodes as {fmt or 'an unknown format'}, "
                             f"not as one of: {allowed}.")

    try:
        with Image.open(io.BytesIO(data)) as im:
            turned = upright(im)
            image = to_rgb8(turned)
            width, height = turned.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadRejected(
            "The file could not be decoded, although its header looked valid."
        ) from exc
    return image, fmt, width, height


@dataclass(frozen=True)
class Decoded:
    image: Image.Image
    fmt: str
    width: int
    height: int
    data: bytes
    ext: str
    content_type: str
    filename: str | None


def decode_upload(data: bytes, ext: str) -> Decoded:
    if looks_like_dicom(data):
        try:
            image, png, width, height = dicom_to_png(data)
        except DicomRejected as exc:
            raise UploadRejected(str(exc)) from None
        return Decoded(image=image, fmt="DICOM", width=width, height=height,
                       data=png, ext="png", content_type="image/png",
                       filename=NEUTRAL_DICOM_NAME)

    if ext in DICOM_EXTENSIONS:
        raise UploadRejected(
            f"This file is named '.{ext}' but is not a DICOM file: it has no "
            "DICM header.")

    image, fmt, width, height = decode_image(data)
    return Decoded(image=image, fmt=fmt, width=width, height=height,
                   data=data, ext=ext, content_type=f"image/{fmt.lower()}",
                   filename=None)


def store(data: bytes, ext: str) -> str:
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored = f"{uuid.uuid4()}.{ext}"
    (config.UPLOAD_DIR / stored).write_bytes(data)
    return stored


def store_bytes(data: bytes, name: str) -> str:
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    (config.UPLOAD_DIR / name).write_bytes(data)
    return name


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


XRAY_MAX_SATURATION = 0.05


def mean_saturation(image: "Image.Image") -> float:
    import numpy as np

    arr = np.asarray(to_rgb8(image).resize((128, 128)), dtype=np.float32)
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    return float(np.mean(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)))


def xray_plausibility(image: "Image.Image") -> tuple[bool, str | None]:
    sat = mean_saturation(image)
    if sat > XRAY_MAX_SATURATION:
        return False, (
            f"This looks like a colour photograph (saturation {sat:.2f}), not a "
            "radiograph. The result below is almost certainly meaningless."
        )
    return True, None
