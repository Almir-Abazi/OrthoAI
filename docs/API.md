# The API

FastAPI + PostgreSQL. Run it on its own with:

```powershell
.venv\Scripts\pip install -r backend/requirements.txt
.venv\Scripts\python backend/smoke_test.py --checkpoint ml/models/best.pt   # end-to-end check
uvicorn app.main:app --app-dir backend --reload                             # http://localhost:8000/docs
```

| Method | Path | What it does |
|---|---|---|
| `POST` | `/upload` | Validates and stores one X-ray, returns an `upload_id` |
| `POST` | `/analyze` | Runs the models on a stored upload, records the decision |
| `GET` | `/history` | Past analyses, newest first, paginated, filterable by review state |
| `POST` | `/feedback` | A doctor's `correct` / `wrong` on one analysis |
| `GET` | `/analyses/{id}` | One analysis with its feedback |
| `GET` | `/analyses/{id}/gradcam` | The Grad-CAM overlay as a PNG |
| `GET` | `/analyses/{id}/image` | The stored X-ray, byte for byte as uploaded (a DICOM is served as the PNG converted from it) |
| `GET` | `/health` | Database and model state, and the live review band |

Upload and analyse are two calls on purpose: validating bytes is cheap, a CPU forward pass plus
Grad-CAM is not, and the same X-ray can be re-analysed with a retrained model without being
uploaded again.

**The model is loaded once**, in the app's lifespan handler, not per request, and warmed up
there too. A missing checkpoint does not stop the app: `/analyze` returns 503 and `/health`
reports `degraded`, while history and feedback keep working.

**Three tables**, because they change for different reasons. `uploads` is the file. `analyses`
is what one model said about one upload. It stores the raw logit as well as the calibrated
probability, plus the review band it was judged against, so an old row stays interpretable
after the thresholds change. `feedback` is what a doctor said about an analysis: appended,
never overwriting the model's verdict, since comparing the two later is the point of the loop.

**Three verdicts, not two.** `/analyze` applies `p = sigmoid(a·logit + b)` from
`ml/models/calibration.json` and compares `p` with the review band in the same file: below `lo`
no fracture, above `hi` fracture, in between **needs doctor review**. The file currently
carries `lo = 0.02, hi = 0.34`. The API reads the band from that file, so retuning it needs no
code change. Each response also carries the disclaimer, a `provisional_model` flag so a
smoke-test checkpoint can never be presented as a result, and an `input_warning` when the
upload does not look like a radiograph.

Every timestamp is returned with its time zone. SQLite stores none, so a row written with
`datetime.now(timezone.utc)` came back naive and serialised without the `Z`, and the page then
read it as local time; a shared `UtcDatetime` annotation marks it as the UTC it already was.

## Upload validation

Accepted formats are **JPG, PNG and single-frame greyscale DICOM**. The extension must be
allowed; the type is then decided by *decoding the bytes*, not by trusting the extension or the
`Content-Type` header. An executable renamed `.jpg` passes the first check and fails this one,
and a DICOM named `.png` is still read as a DICOM.

Size is checked twice: the declared `Content-Length` is refused before the body is touched, and
the read itself still stops at the limit, because a chunked upload declares no length and a
declared one can lie. Neither check undoes the fact that the ASGI server has already received
the bytes; what they guarantee is that the process never *holds* more than the limit.

The client's filename is kept for display only. On disk every file is a UUID, so
`../../etc/passwd` has nowhere to go, and identical bytes uploaded twice come back with
`duplicate_of` pointing at the earlier upload.

## DICOM is read, then thrown away

A DICOM is recognised by its `DICM` header rather than its extension. The pixels are read with
`pydicom`, the rescale slope/intercept and the recorded VOI window are applied, `MONOCHROME1`
is inverted (without that the bone arrives as a negative), and the result goes through the
same `to_rgb8` windowing as every other upload, so the model sees the same kind of picture. The
same X-ray scores 0.9936 as a PNG and 0.9929 as a 16-bit DICOM built from it; as `MONOCHROME1`
it scores 0.9929 too.

**The original file is never stored.** A DICOM header holds the patient's name, ID, birth date,
the institution and the referring physician, and the filename is often a name as well. So the
converted PNG is what lands on disk, the client's filename is replaced by a neutral
`dicom-upload.dcm`, no element value ever reaches the database, the response or the log, and
pydicom's own error text is withheld too, because it can quote the element it choked on. The
test uploads a DICOM carrying a fake patient name and then looks for that string in the upload
response, the analyze response, the history response, every row of every table, the stored file
and everything logged during the request. It must be in none of them, and it is in the uploaded
bytes, so the check means something.

Refused with a readable 400: multi-frame, colour, missing pixel data, a compressed transfer
syntax (decoding JPEG-in-DICOM needs pylibjpeg or GDCM, which are not installed), and a header
declaring more than `MAX_IMAGE_PIXELS` (50 MP), which is checked *before* any pixel buffer is
allocated.

## 16-bit images are rescaled, not clipped

Pillow's `convert("RGB")` maps modes `I;16`, `I` and `F` to 8 bits by cutting everything above
255, so a 16-bit radiograph used to reach the model as a near-white rectangle (98.6% of pixels
white, mean 39 to 252) and got a confident answer about nothing, with no error anywhere. DICOM
and PACS exports are routinely 16-bit. Every conversion in the project now goes through
`ml/src/image_io.to_rgb8`, which windows high-bit-depth data on its own 0.5-99.5 percentiles.
The same X-ray as 8-bit and as 16-bit PNG scores 0.9936 and 0.9931. Images that are already
8-bit take the old path byte for byte, checked on 79 readable test images, so the measured
results are unaffected.

## What the app does with input that is not an X-ray

It answers anyway. Nothing in the model knows what a bone looks like, so a photograph gets a
probability like anything else. There is one weak guard: radiographs are grayscale. Across 60
random FracAtlas test images mean saturation was exactly 0.0000, while colour images score
0.25-0.74. So an upload above 0.05 comes back with `looks_like_xray: false` and an
`input_warning`, and the page says so above a greyed-out answer. The flag is stored with the
upload, so the history marks the case too. The check catches a colour photograph and **nothing
else**: a grayscale picture of a face, a document or a cat passes silently and gets a number.

Everything else was tried and none of it crashes the server: a `.txt` file, an executable
renamed `.jpg`, an empty file, a JPEG cut to a third of its bytes, a 1×1 image, 4000×4000,
RGBA, CMYK, progressive JPEG and an 11 MB upload. The first three and the oversized one are
rejected with a readable 400; the rest are accepted and analysed. A 200-byte PNG header
claiming 60000×60000 is refused before anything is decoded. A truncated JPEG is accepted
deliberately: 59 FracAtlas files are truncated, so `LOAD_TRUNCATED_IMAGES` is on and the
missing rows are filled with grey; that flag is set in `ml/src/image_io.py`, where every
conversion in the project passes, so the API and the evaluation pipeline agree.

## Detection boxes come back as numbers, not as a picture

`POST /analyze` and every read of an analysis carry a `detections` list:

```json
{"detections": [{"x0": 0.492, "y0": 0.426, "x1": 0.590, "y1": 0.567, "confidence": 0.175}],
 "detector_checkpoint": "best.pt", "detection_ms": 83}
```

Coordinates are fractions of the original image, 0 to 1, highest confidence first. The API does
not draw them, for two reasons: unit coordinates survive every resize between the model and the
browser where pixel coordinates do not, and the colour then lives in exactly one place. The
page draws them in red, `#FF3B30`; changing that is a CSS edit, not a re-analysis.

Boxes are stored with the analysis rather than recomputed, so reopening one from history shows
what the model said that day, not what a newer checkpoint would say now.

There are three states and the page must tell them apart, which is why `detector_checkpoint`
exists:

| `detector_checkpoint` | `detections` | means |
|---|---|---|
| null | `[]` | no detector is loaded; say detection is unavailable |
| set | `[]` | the model looked and marked nothing; **this does not rule out a fracture** |
| set | boxes | what it found |

A detector that raises is caught, logged and reported as the first row, never the second: a
crash must not be readable as a clean negative.

**A checkpoint inside a training run is only loaded once that run has finished.** YOLO writes
`best.pt` from the first epoch, so the file exists for hours while the model is still useless;
an API started during training would have served those boxes as results. `train_yolo.py` writes
`summary.json` when the run returns, and that is the signal. A checkpoint not laid out as
`<run>/weights/*.pt` (for example, weights carried back from Colab) is taken as deliberate and
loaded. `DETECTOR_ALLOW_UNFINISHED=1` overrides the gate.

The gate was exercised for real rather than only unit-tested: through the whole 3 h 28 m run
the container logged `refusing to serve boxes from a model that is still training`, and once
the run wrote `summary.json` the rebuilt container logged the checkpoint and served a box on
the first upload, `IMG0004207`, classifier 0.832, one box at detector confidence 0.702,
detection in 81 ms.

The classifier's verdict is never affected by detection, and the detector's confidence is its
own: not calibrated, not comparable to the classifier's probability, and never mixed with it.

`ultralytics` ships in the API image, so the containerised demo draws boxes like everything
else. The import is still lazy, because the API also runs from a host virtualenv that may not
have it; there the overlay simply draws nothing rather than the server failing to start.
