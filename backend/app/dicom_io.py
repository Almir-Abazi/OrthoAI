from __future__ import annotations

import io

import numpy as np
from PIL import Image

from image_io import array_to_rgb8
from . import config

MAGIC_OFFSET = 128
MAGIC = b"DICM"


_UNCOMPRESSED = {
    "1.2.840.10008.1.2",
    "1.2.840.10008.1.2.1",
    "1.2.840.10008.1.2.1.99",
    "1.2.840.10008.1.2.2",
}

_GREYSCALE = {"MONOCHROME1", "MONOCHROME2"}


class DicomRejected(ValueError):
    pass


def looks_like_dicom(data: bytes) -> bool:
    return data[MAGIC_OFFSET:MAGIC_OFFSET + len(MAGIC)] == MAGIC


def _int(value, default: int = 1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _check_header(data: bytes):
    try:
        from pydicom import dcmread
        from pydicom.errors import InvalidDicomError
    except ImportError:
        raise DicomRejected(
            "This server was built without DICOM support. Upload the image as "
            "PNG or JPG instead.") from None

    try:
        ds = dcmread(io.BytesIO(data), stop_before_pixels=True)
    except InvalidDicomError:
        raise DicomRejected(
            "The file starts like a DICOM but its header cannot be read.") from None
    except Exception as exc:
        raise DicomRejected(
            "The file starts like a DICOM but could not be parsed "
            f"({type(exc).__name__}).") from None

    syntax = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", "") or "")
    if syntax and syntax not in _UNCOMPRESSED:
        raise DicomRejected(
            "This DICOM uses a compressed transfer syntax, which this prototype "
            "does not decode. Export it as uncompressed DICOM, or as PNG.")

    frames = _int(getattr(ds, "NumberOfFrames", 1))
    if frames > 1:
        raise DicomRejected(
            f"This DICOM holds {frames} frames. Only a single-frame image is "
            "accepted; export the one frame you want analysed.")

    samples = _int(getattr(ds, "SamplesPerPixel", 1))
    photometric = str(getattr(ds, "PhotometricInterpretation", "") or "").upper()
    if samples > 1 or (photometric and photometric not in _GREYSCALE):
        shown = photometric or f"{samples} samples per pixel"
        raise DicomRejected(
            f"This DICOM is not greyscale ({shown}). The model is trained on "
            "greyscale radiographs, so colour DICOM is not accepted.")

    rows, cols = _int(getattr(ds, "Rows", 0), 0), _int(getattr(ds, "Columns", 0), 0)
    if rows <= 0 or cols <= 0:
        raise DicomRejected("This DICOM declares no image size.")
    if rows * cols > config.MAX_IMAGE_PIXELS:
        raise DicomRejected(
            f"This DICOM declares {rows} x {cols} pixels, over the "
            f"{config.MAX_IMAGE_PIXELS // 1_000_000} megapixel limit.")
    return ds


def _pixels(data: bytes) -> "np.ndarray":
    from pydicom import dcmread
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    try:
        ds = dcmread(io.BytesIO(data))
        arr = ds.pixel_array
    except Exception as exc:
        raise DicomRejected(
            "This DICOM has no readable pixel data "
            f"({type(exc).__name__}).") from None

    if arr is None or getattr(arr, "ndim", 0) != 2:
        raise DicomRejected(
            "This DICOM does not contain a single two-dimensional image.")

    try:
        arr = apply_modality_lut(arr, ds)
    except Exception:
        pass

    try:
        arr = apply_voi_lut(arr, ds)
    except Exception:
        pass

    if str(getattr(ds, "PhotometricInterpretation", "") or "").upper() == "MONOCHROME1":
        arr = np.asarray(arr, dtype=np.float32)
        arr = float(arr.max()) - arr

    return np.asarray(arr)


def to_png(data: bytes) -> tuple[Image.Image, bytes, int, int]:
    _check_header(data)
    image = array_to_rgb8(_pixels(data))
    buf = io.BytesIO()
    image.convert("L").save(buf, format="PNG")
    width, height = image.size
    return image, buf.getvalue(), width, height
