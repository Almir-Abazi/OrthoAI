from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

failures: list[str] = []
skipped: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'ok  ' if ok else 'FAIL'}] {name}{('  - ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)
    return ok


def skip(name: str, why: str) -> None:
    print(f"  [skip] {name}  - {why}")
    skipped.append(name)


def png_bytes(size=(64, 64), colour=(120, 120, 120)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


SECRET_NAME = "ZZSECRET^PATIENT"
SECRET_ID = "ZZSECRET-ID-4242"


def make_dicom(arr, *, photometric="MONOCHROME2", bits=16, samples=1,
               frames=None, window=None, rescale=None, pixels=True,
               rows=None, columns=None, compressed=False) -> bytes:
    import numpy as np
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import (ExplicitVRLittleEndian, JPEGBaseline8Bit,
                             SecondaryCaptureImageStorage, generate_uid)

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = (JPEGBaseline8Bit if compressed
                                      else ExplicitVRLittleEndian)
    ds.file_meta.ImplementationClassUID = generate_uid()
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID

    ds.PatientName = SECRET_NAME
    ds.PatientID = SECRET_ID
    ds.PatientBirthDate = "19870514"
    ds.PatientSex = "M"
    ds.InstitutionName = "ZZSECRET General Hospital"
    ds.ReferringPhysicianName = "ZZSECRET^Doctor"
    ds.AccessionNumber = "ZZSECRET-ACC-1"
    ds.StudyDate = "20260101"
    ds.Modality = "CR"
    ds.BodyPartExamined = "HAND"

    ds.Rows = rows if rows is not None else arr.shape[0]
    ds.Columns = columns if columns is not None else arr.shape[1]
    ds.SamplesPerPixel = samples
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = bits
    ds.BitsStored = bits
    ds.HighBit = bits - 1
    ds.PixelRepresentation = 0
    if samples > 1:
        ds.PlanarConfiguration = 0
    if frames is not None:
        ds.NumberOfFrames = frames
    if window is not None:
        ds.WindowCenter, ds.WindowWidth = window
    if rescale is not None:
        ds.RescaleIntercept, ds.RescaleSlope = rescale

    if pixels:
        raw = np.ascontiguousarray(arr).tobytes()
        if len(raw) % 2:
            raw += b"\x00"
        if compressed:
            from pydicom.encaps import encapsulate
            ds.PixelData = encapsulate([raw])
        else:
            ds.PixelData = raw

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None,
                    help="weights to load; without it /analyze is skipped")
    ap.add_argument("--image", default=None, help="a real X-ray to analyse")
    ap.add_argument("--database-url", default=None,
                    help="run against this database instead of a throwaway SQLite file; "
                         "point it at a scratch database, the test writes rows")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="orthoai-smoke-"))
    os.environ["DATABASE_URL"] = (args.database_url
                                  or f"sqlite:///{(tmp / 'smoke.db').as_posix()}")
    os.environ["UPLOAD_DIR"] = str(tmp / "uploads")
    os.environ["TORCH_NUM_THREADS"] = os.environ.get("TORCH_NUM_THREADS", "1")
    if args.checkpoint:
        os.environ["MODEL_PATH"] = str(args.checkpoint)
    else:
        os.environ["MODEL_PATH"] = str(tmp / "no-such-checkpoint.pt")
    print(f"scratch: {tmp}")
    print(f"database: {os.environ['DATABASE_URL'].split('@')[-1]}")

    sys.path.insert(0, str(ROOT / "backend"))
    from fastapi.testclient import TestClient

    from app.main import app
    from image_io import to_rgb8

    with TestClient(app) as client:
        print("\n-- health --")
        r = client.get("/health")
        h = r.json()
        check("GET /health answers 200", r.status_code == 200, str(r.status_code))
        check("health reports the database as ok", h.get("database") == "ok",
              str(h.get("database")))
        expect_model = bool(args.checkpoint)
        check(f"model_loaded is {expect_model}", h.get("model_loaded") == expect_model,
              str(h.get("error")))

        print("\n-- database address --")
        from sqlalchemy.engine import make_url as _make_url
        from app import config as _config
        _names = ("DATABASE_URL", "POSTGRES_PASSWORD", "POSTGRES_HOST")
        _saved = {n: os.environ.pop(n, None) for n in _names}
        os.environ.update(POSTGRES_PASSWORD="a@b:c/d#e%f", POSTGRES_HOST="db")
        _url = _make_url(_config.database_url())
        for _n, _v in _saved.items():
            os.environ.pop(_n, None)
            if _v is not None:
                os.environ[_n] = _v
        check("a password with @ : / # % keeps the host and password intact",
              _url.host == "db" and _url.password == "a@b:c/d#e%f", str(_url.host))

        print("\n-- upload validation (the rejection paths) --")
        r = client.post("/upload", files={"file": ("x.txt", b"hello", "text/plain")})
        check("a .txt extension is rejected", r.status_code == 400, r.text[:90])

        r = client.post("/upload", files={"file": ("evil.png", b"MZ\x90not-an-image",
                                                   "image/png")})
        check("a non-image renamed .png is rejected by decoding it",
              r.status_code == 400, r.text[:90])

        r = client.post("/upload", files={"file": ("empty.png", b"", "image/png")})
        check("an empty file is rejected", r.status_code == 400, r.text[:90])

        over = b"\x89PNG\r\n\x1a\n" + b"\x00" * (11 * 1024 * 1024)
        r = client.post("/upload", files={"file": ("big.png", over, "image/png")})
        check("a file over MAX_UPLOAD_MB is rejected", r.status_code == 400, r.text[:90])

        from app import config as cfg
        from app import storage
        try:
            storage.read_limited(io.BytesIO(b"x" * (cfg.MAX_UPLOAD_BYTES + 1)))
            check("read_limited stops at the limit without a Content-Length", False)
        except storage.UploadRejected:
            check("read_limited stops at the limit without a Content-Length", True)

        from PIL import Image as _PILImage
        import numpy as _npj
        _jb = io.BytesIO()
        _noise = (_npj.random.default_rng(3).random((480, 480)) * 255).astype("uint8")
        _PILImage.fromarray(_noise, mode="L").save(_jb, format="JPEG", quality=95)
        _jpeg = _jb.getvalue()
        r = client.post("/upload", files={"file": ("cut.jpg", _jpeg[:-24], "image/jpeg")})
        check("a truncated JPEG is accepted, model loaded or not",
              r.status_code == 200, r.text[:110])
        r = client.post("/upload", files={"file": ("stub.jpg", _jpeg[:120], "image/jpeg")})
        check("a JPEG cut past saving is a 400, not a 500", r.status_code == 400,
              r.text[:110])

        print("\n-- photos that carry a rotation tag --")
        _scene = _npj.zeros((60, 100), dtype="uint8")
        _scene[:, :50] = 200
        _upright = _PILImage.fromarray(_scene, mode="L")
        _exif = _PILImage.Exif()
        _exif[0x0112] = 6
        _rb = io.BytesIO()
        _upright.transpose(_PILImage.Transpose.ROTATE_90).save(
            _rb, format="JPEG", quality=95, exif=_exif)
        r = client.post("/upload", files={"file": ("phone.jpg", _rb.getvalue(), "image/jpeg")})
        check("a photo with a rotation tag is accepted", r.status_code == 200, r.text[:110])
        if r.status_code == 200:
            check("its stored size is the upright one",
                  (r.json()["image_width"], r.json()["image_height"]) == (100, 60),
                  f"{r.json()['image_width']}x{r.json()['image_height']}")
        _turned = _npj.asarray(storage.decode_image(_rb.getvalue())[0].convert("L"), dtype="float32")
        check("the model sees it upright",
              _turned.shape == _scene.shape and float(abs(_turned - _scene).mean()) < 5,
              str(_turned.shape))
        from app import routes as _routes
        _seen = {}

        def _spy(image):
            _seen["size"] = image.size
            raise _routes.ModelUnavailable("test")

        _real, _routes.service.analyze = _routes.service.analyze, _spy
        try:
            client.post("/analyze", json={"upload_id": r.json()["id"]})
        finally:
            _routes.service.analyze = _real
        check("/analyze turns the stored file upright too", _seen.get("size") == (100, 60),
              str(_seen.get("size")))

        import struct as _struct
        import zlib as _zlib

        def _png_claiming(w, h):
            def _chunk(tag, body):
                return (_struct.pack(">I", len(body)) + tag + body
                        + _struct.pack(">I", _zlib.crc32(tag + body) & 0xFFFFFFFF))
            return (b"\x89PNG\r\n\x1a\n"
                    + _chunk(b"IHDR", _struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                    + _chunk(b"IDAT", _zlib.compress(b"\x00" * 100))
                    + _chunk(b"IEND", b""))

        for label, (w, h) in (("over our megapixel limit", (9000, 9000)),
                              ("over Pillow's bomb guard", (60000, 60000))):
            r = client.post("/upload", files={"file": ("claim.png", _png_claiming(w, h),
                                                       "image/png")})
            check(f"a PNG header {label} is a 400, not a 500",
                  r.status_code == 400, r.text[:110])

        print("\n-- upload --")
        payload = Path(args.image).read_bytes() if args.image else png_bytes()
        name = Path(args.image).name if args.image else "synthetic.png"
        r = client.post("/upload", files={"file": (name, payload, "image/png")})
        if not check("a valid image is accepted", r.status_code == 200, r.text[:140]):
            return report()
        up = r.json()
        check("the upload row carries the real pixel size",
              up["image_width"] > 0 and up["image_height"] > 0,
              f"{up['image_width']}x{up['image_height']}")
        check("the client's filename is kept for display only",
              up["original_filename"] == name)
        check("the stored file exists on disk",
              any(Path(os.environ["UPLOAD_DIR"]).iterdir()))
        check("a first upload is not reported as a duplicate",
              up["duplicate_of"] is None, str(up["duplicate_of"]))

        r = client.post("/upload", files={"file": ("again.png", payload, "image/png")})
        again = r.json()
        check("the same bytes uploaded twice report the earlier upload",
              again["duplicate_of"] == up["id"], str(again["duplicate_of"]))
        check("the duplicate is still its own row", again["id"] != up["id"])

        print("\n-- analyze --")
        r = client.post("/analyze", json={"upload_id": "nope"})
        check("an unknown upload_id is a 404", r.status_code == 404, str(r.status_code))

        if not expect_model:
            r = client.post("/analyze", json={"upload_id": up["id"]})
            check("without a checkpoint /analyze is a 503, not a crash",
                  r.status_code == 503, r.text[:90])
            skip("the analysis itself", "no --checkpoint given")
            skip("Grad-CAM, history and feedback on a real analysis", "no --checkpoint given")
            return report()

        r = client.post("/analyze", json={"upload_id": up["id"]})
        if not check("POST /analyze answers 200", r.status_code == 200, r.text[:160]):
            return report()
        a = r.json()
        print(f"       -> p={a['probability']:.4f} logit={a['logit']:.3f} "
              f"verdict={a['verdict']} in {a['inference_ms']}ms")
        check("the probability is a probability", 0.0 <= a["probability"] <= 1.0)
        check("the verdict is one of the three states",
              a["verdict"] in ("fracture", "no_fracture", "needs_review"), a["verdict"])
        check("needs_review agrees with the verdict",
              a["needs_review"] == (a["verdict"] == "needs_review"))
        check("the band it was judged against is recorded on the row",
              a["review_lo"] is not None and a["review_hi"] is not None,
              f"({a['review_lo']}, {a['review_hi']})")
        check("the response carries the disclaimer", bool(a["disclaimer"]))

        in_band = a["review_lo"] <= a["probability"] <= a["review_hi"]
        check("a probability inside the band is deferred, not decided",
              (a["verdict"] == "needs_review") == in_band,
              f"p={a['probability']:.4f} band=({a['review_lo']}, {a['review_hi']})")

        print("\n-- detection --")
        from app.detection import detector

        check("the response always carries a detections list",
              isinstance(a["detections"], list), type(a["detections"]).__name__)
        if detector.available:
            print(f"       -> {len(a['detections'])} box(es) from "
                  f"{a['detector_checkpoint']} in {a['detection_ms']}ms")
            check("the checkpoint that produced them is named",
                  bool(a["detector_checkpoint"]))
            for b in a["detections"]:
                if not check("every box is in unit coordinates, x0<x1 and y0<y1",
                             0.0 <= b["x0"] < b["x1"] <= 1.0
                             and 0.0 <= b["y0"] < b["y1"] <= 1.0, str(b)):
                    break
            for b in a["detections"]:
                if not check("every confidence is a probability",
                             0.0 <= b["confidence"] <= 1.0, str(b["confidence"])):
                    break
            confs = [b["confidence"] for b in a["detections"]]
            check("boxes come back highest confidence first", confs == sorted(confs, reverse=True),
                  str(confs[:4]))
            again = client.get(f"/analyses/{a['id']}").json()
            check("reopening the analysis returns the same boxes",
                  again["detections"] == a["detections"],
                  f"{len(again['detections'])} vs {len(a['detections'])}")
        else:
            check("with no detector the list is empty, not an error",
                  a["detections"] == [] and a["detector_checkpoint"] is None)
            skip("the box geometry checks", "no detector checkpoint loaded")

        from datetime import datetime as _dt
        stamps = {"upload": up["created_at"], "analysis": a["created_at"]}
        check("every timestamp says what time zone it is in",
              all(_dt.fromisoformat(v).tzinfo is not None for v in stamps.values()),
              " ".join(f"{k}={v}" for k, v in stamps.items()))

        print("\n-- the derived images --")
        r = client.get(a["gradcam_url"])
        check("the Grad-CAM overlay is served as a PNG",
              r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n",
              f"{r.status_code}, {len(r.content)} bytes")
        r = client.get(a["image_url"])
        check("the original X-ray is served back", r.status_code == 200,
              f"{r.status_code}, {len(r.content)} bytes")

        print("\n-- re-analysing the same upload --")
        r2 = client.post("/analyze", json={"upload_id": up["id"]})
        check("the same upload can be analysed again (a second row, same file)",
              r2.status_code == 200 and r2.json()["id"] != a["id"])

        print("\n-- history --")
        r = client.get("/history", params={"limit": 10})
        hist = r.json()
        check("GET /history answers 200", r.status_code == 200)
        check("history counts both analyses", hist["total"] == 2, str(hist["total"]))
        check("history is newest first",
              hist["items"][0]["created_at"] >= hist["items"][-1]["created_at"])
        check("history carries the original filename",
              hist["items"][0]["original_filename"] == name)
        r = client.get("/history", params={"needs_review": not a["needs_review"]})
        check("the needs_review filter excludes the other state",
              all(i["needs_review"] != a["needs_review"] for i in r.json()["items"]))

        print("\n-- feedback --")
        r = client.post("/feedback", json={"analysis_id": "nope", "assessment": "correct"})
        check("feedback on an unknown analysis is a 404", r.status_code == 404)
        r = client.post("/feedback", json={"analysis_id": a["id"], "assessment": "maybe"})
        check("an assessment outside correct/wrong is a 422", r.status_code == 422)
        r = client.post("/feedback", json={"analysis_id": a["id"], "assessment": "wrong"})
        check("'wrong' without corrected_verdict is refused", r.status_code == 422,
              r.text[:90])

        r = client.post("/feedback", json={"analysis_id": a["id"], "assessment": "wrong",
                                           "corrected_verdict": "fracture",
                                           "note": "clear distal radius fracture"})
        check("a complete 'wrong' is stored", r.status_code == 201, r.text[:120])
        r = client.post("/feedback", json={"analysis_id": a["id"], "assessment": "correct"})
        check("a second opinion is appended, not an overwrite", r.status_code == 201)

        r = client.get(f"/analyses/{a['id']}")
        got = r.json()
        check("both pieces of feedback come back with the analysis",
              len(got["feedback"]) == 2, str(len(got["feedback"])))
        check("the model's own verdict is unchanged by the feedback",
              got["verdict"] == a["verdict"] and got["probability"] == a["probability"])

        print("\n-- 16-bit input --")
        import io as _io

        import numpy as _np
        from PIL import Image as _Image

        with _Image.open(args.image) as _src:
            grey = _np.asarray(_src.convert("L"), dtype=_np.uint8)
        buf8, buf16 = _io.BytesIO(), _io.BytesIO()
        _Image.fromarray(grey, mode="L").save(buf8, format="PNG")
        _Image.fromarray(grey.astype(_np.uint16) * 257).save(buf16, format="PNG")

        probs = {}
        for tag, buf in (("8-bit", buf8), ("16-bit", buf16)):
            up16 = client.post("/upload",
                               files={"file": (f"{tag}.png", buf.getvalue(), "image/png")})
            if not check(f"a {tag} PNG is accepted", up16.status_code == 200,
                         up16.text[:110]):
                continue
            uid = up16.json()["id"]
            check(f"a {tag} X-ray is not flagged as a colour photo",
                  up16.json()["looks_like_xray"] is True,
                  str(up16.json()["input_warning"]))
            res = client.post("/analyze", json={"upload_id": uid})
            if not check(f"a {tag} PNG analyses", res.status_code == 200, res.text[:110]):
                continue
            probs[tag] = res.json()["probability"]
            served = client.get(res.json()["image_url"])
            with _Image.open(_io.BytesIO(served.content)) as _got:
                arr = _np.asarray(to_rgb8(_got))
            white = (arr >= 250).all(axis=2).mean()
            check(f"the stored {tag} image still carries the picture", white < 0.10,
                  f"{white * 100:.1f}% white")
            gc = client.get(res.json()["gradcam_url"])
            check(f"Grad-CAM renders over the {tag} image",
                  gc.status_code == 200 and gc.content[:8] == b"\x89PNG\r\n\x1a\x0a"[:8],
                  str(gc.status_code))

        if len(probs) == 2:
            gap = abs(probs["8-bit"] - probs["16-bit"])
            print(f"       -> 8-bit p={probs['8-bit']:.4f}   "
                  f"16-bit p={probs['16-bit']:.4f}   gap {gap:.4f}")
            check("16-bit and 8-bit of the same picture agree", gap < 0.05, f"gap {gap:.4f}")

        print("\n-- the detector-failure path --")
        if detector.available:
            broken = client.post("/upload", files={"file": ("again.png", png_bytes(), "image/png")})
            broken_id = broken.json()["id"]
            original = detector.detect
            detector.detect = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
            try:
                bad = client.post("/analyze", json={"upload_id": broken_id})
            finally:
                detector.detect = original
            check("a detector that throws still returns the analysis",
                  bad.status_code == 200, bad.text[:90])
            if bad.status_code == 200:
                bj = bad.json()
                check("a failed detection names no checkpoint, so it cannot be read "
                      "as a clean negative",
                      bj["detector_checkpoint"] is None and bj["detections"] == []
                      and bj["detection_ms"] is None,
                      f"checkpoint={bj['detector_checkpoint']} ms={bj['detection_ms']}")
        else:
            skip("the detector-failure path", "no detector checkpoint loaded")

        print("\n-- DICOM input --")
        import logging as _logging

        if args.image:
            with _Image.open(args.image) as _src:
                dsrc = _np.asarray(_src.convert("L"), dtype=_np.uint8)
        else:
            dsrc = (_np.random.default_rng(1).random((96, 80)) * 255).astype(_np.uint8)
        d16 = dsrc.astype(_np.uint16) * 257
        full_window = (32768, 65535)

        captured = []
        ok_dcm, rda = False, None

        class _Capture(_logging.Handler):
            def emit(self, record):
                try:
                    captured.append(record.getMessage() + " " + str(record.args))
                except Exception:
                    captured.append(repr(record.msg))

        handler = _Capture(level=_logging.DEBUG)
        _logging.getLogger().addHandler(handler)
        _logging.getLogger().setLevel(_logging.DEBUG)
        try:
            dcm = make_dicom(d16, window=full_window)
            rd = client.post("/upload",
                             files={"file": ("MR_ZZSECRET_1987.dcm", dcm, "application/dicom")})
            ok_dcm = check("a single-frame greyscale DICOM is accepted",
                           rd.status_code == 200, rd.text[:140])
            if ok_dcm:
                dj = rd.json()
                rda = client.post("/analyze", json={"upload_id": dj["id"]})
                check("a DICOM analyses", rda.status_code == 200, rda.text[:140])
        finally:
            _logging.getLogger().removeHandler(handler)

        if ok_dcm and rda is not None and rda.status_code == 200:
            da = rda.json()
            from app.db import SessionLocal as _SessionLocal
            from app.models import Upload as _Upload
            with _SessionLocal() as _s:
                _row = _s.get(_Upload, dj["id"])
                stored_name = _row.stored_filename
            check("the DICOM is stored as a PNG, not as the original file",
                  dj["content_type"] == "image/png" and stored_name.endswith(".png"),
                  f"{dj['content_type']} {stored_name}")
            check("the client's filename is replaced by a neutral one",
                  dj["original_filename"] == "dicom-upload.dcm",
                  dj["original_filename"])
            check("a DICOM X-ray is not flagged as a colour photo",
                  dj["looks_like_xray"] is True, str(dj["input_warning"]))

            pbuf = _io.BytesIO()
            _Image.fromarray(dsrc, mode="L").save(pbuf, format="PNG")
            rp = client.post("/upload", files={"file": ("same.png", pbuf.getvalue(),
                                                        "image/png")})
            rpa = client.post("/analyze", json={"upload_id": rp.json()["id"]})
            if check("the same picture as PNG analyses too", rpa.status_code == 200,
                     rpa.text[:110]):
                gap = abs(da["probability"] - rpa.json()["probability"])
                print(f"       -> DICOM p={da['probability']:.4f}   "
                      f"PNG p={rpa.json()['probability']:.4f}   gap {gap:.4f}")
                check("the DICOM and the PNG of the same picture agree",
                      gap < 0.05, f"gap {gap:.4f}")

            served = client.get(da["image_url"])
            check("the stored DICOM is served as a PNG",
                  served.content[:8] == b"\x89PNG\r\n\x1a\x0a"[:8],
                  served.headers.get("content-type", ""))
            with _Image.open(_io.BytesIO(served.content)) as _got:
                darr = _np.asarray(to_rgb8(_got))
            check("the stored DICOM image still carries the picture",
                  (darr >= 250).all(axis=2).mean() < 0.10,
                  f"{(darr >= 250).all(axis=2).mean() * 100:.1f}% white")

            from sqlalchemy import inspect as _sa_inspect
            from sqlalchemy import text as _sa_text

            from app.db import engine as _engine
            dump = []
            with _engine.connect() as conn:
                for table in _sa_inspect(_engine).get_table_names():
                    for row in conn.execute(_sa_text(f'SELECT * FROM "{table}"')):
                        dump.append(" ".join(str(v) for v in row))
            hist = client.get("/history?limit=100")
            stored_file = (Path(os.environ["UPLOAD_DIR"]) / stored_name).read_bytes()

            places = {
                "the upload response": rd.text,
                "the analyze response": rda.text,
                "the history response": hist.text,
                "the database": "\n".join(dump),
                "the stored file": stored_file.decode("latin-1"),
                "the log": "\n".join(captured),
            }
            for where, haystack in places.items():
                check(f"no patient name or id in {where}",
                      "ZZSECRET" not in haystack and SECRET_ID not in haystack,
                      where)
            check("the uploaded DICOM itself did contain the name, so the "
                  "checks above mean something",
                  b"ZZSECRET" in dcm)

        inv = make_dicom((65535 - d16).astype(_np.uint16),
                         photometric="MONOCHROME1", window=full_window)
        ri = client.post("/upload", files={"file": ("inv.dcm", inv, "application/dicom")})
        if check("a MONOCHROME1 DICOM is accepted", ri.status_code == 200, ri.text[:110]):
            ria = client.post("/analyze", json={"upload_id": ri.json()["id"]})
            if check("a MONOCHROME1 DICOM analyses", ria.status_code == 200,
                     ria.text[:110]) and ok_dcm and rda is not None \
                    and rda.status_code == 200:
                igap = abs(ria.json()["probability"] - da["probability"])
                print(f"       -> MONOCHROME1 p={ria.json()['probability']:.4f}   "
                      f"gap to MONOCHROME2 {igap:.4f}")
                check("MONOCHROME1 is inverted, so it reads as the same picture",
                      igap < 0.05, f"gap {igap:.4f}")

        r8 = client.post("/upload", files={"file": ("eight.dcm",
                                                    make_dicom(dsrc, bits=8),
                                                    "application/dicom")})
        check("an 8-bit DICOM is accepted", r8.status_code == 200, r8.text[:110])

        rpn = client.post("/upload", files={"file": ("looks-like-a-png.png",
                                                     make_dicom(d16), "image/png")})
        check("a DICOM named .png is still read as a DICOM",
              rpn.status_code == 200
              and rpn.json()["original_filename"] == "dicom-upload.dcm",
              rpn.text[:110])
        rfake = client.post("/upload", files={"file": ("fake.dcm", png_bytes(),
                                                       "application/dicom")})
        check("a .dcm that is not a DICOM is rejected", rfake.status_code == 400,
              rfake.text[:110])

        print("\n-- DICOM rejection paths --")
        for label, kwargs, arr in (
                ("multi-frame", dict(frames=2), d16),
                ("colour", dict(samples=3, photometric="RGB"), d16),
                ("no pixel data", dict(pixels=False), d16),
                ("a huge declared size", dict(rows=20000, columns=20000), d16),
                ("a compressed transfer syntax", dict(compressed=True), dsrc)):
            rr = client.post("/upload", files={"file": ("case.dcm",
                                                        make_dicom(arr, **kwargs),
                                                        "application/dicom")})
            check(f"{label} is rejected with a message",
                  rr.status_code == 400 and len(rr.json().get("detail", "")) > 20,
                  rr.text[:120])

        return report()


def report() -> int:
    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        return 1
    print(f"all checks passed{f' ({len(skipped)} skipped)' if skipped else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
