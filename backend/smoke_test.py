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
