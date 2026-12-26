# OrthoAI: AI-Powered Orthopedic X-Ray Analysis

> **Disclaimer.** OrthoAI is a research prototype for decision support. Its output is
> **not a medical diagnosis** and must be reviewed by a qualified health professional.

A platform that analyzes bone X-rays to detect and localize fractures, and returns
structured results, a Grad-CAM visualization, a calibrated confidence score and a
preliminary report.

## Status

Phases 1-7 of 10, dataset, split, classifier, quantified Grad-CAM, calibration with a review
state, the FastAPI + PostgreSQL backend, and the Vue page on top of it. The classifier is trained and the numbers below are
measured on the held-out test split.

**Dataset:** FracAtlas, 4,083 X-rays, 719 fractured / 3,364 non-fractured (1:4.7), 924 annotated bounding boxes with segmentation masks.

**Split:** 70/15/15 stratified on class and body part (train 2,858 / val 617 / test 608), built from `dataset.csv` and reproducible from `data/splits/`.

**Known limitation:** FracAtlas carries no patient identifiers, so the split is image-level, not patient-level, the same patient may appear in several splits. What the split does guarantee is that byte-identical images never straddle train and test: 12 such duplicate groups (27 images) exist in the dataset and are kept together. Cross-dataset validation on MURA (Phase 9) is what tests generalization here.

## What this project focuses on

- **Reliability over raw accuracy**: calibrated confidence (test ECE 0.13 → 0.04) with a
  "needs doctor review" state chosen to cap missed fractures, not to maximise accuracy.
  It defers 49% of test cases and cuts confident misses from 28 to 2.
- **Quantified Grad-CAM**: heatmaps scored against annotated bounding boxes (IoU / pointing game).
- **Cross-dataset validation**: trained on FracAtlas, tested on MURA, with the drop reported honestly.
- **Leakage-aware split**: byte-identical images never straddle train and test (FracAtlas has no patient IDs; see the limitation above).
- **Doctor feedback loop**: correct/wrong stored in PostgreSQL.
- **Reproducible pipeline**: MLflow for experiments, Docker Compose for the stack.

## Stack

PyTorch (DenseNet121, YOLO) · Grad-CAM · MLflow · FastAPI · PostgreSQL · Vue.js · Docker Compose

## Repository layout

```
ml/            training, evaluation, Grad-CAM, YOLO (notebooks + src)
ml/models/     model weights, not committed
backend/       FastAPI application (app/ + smoke_test.py)
frontend/      Vue application
data/          datasets, not committed (only data/splits/*.csv is)
```

## Getting the dataset

FracAtlas is not committed. See [docs/DATASET.md](docs/DATASET.md) for how to download it
and verify your copy.

## Training and model weights

Weights are not committed. To reproduce them:

```bash
python -m venv .venv
.venv/Scripts/pip install -r ml/requirements.txt
.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

python ml/src/build_split.py --root data/raw/FracAtlas    # deterministic, seed 42
python ml/src/train.py --epochs 12 --freeze-epochs 2 --size 320 --batch-size 8
#   the reported run stopped at epoch 7 of 12; best.pt is epoch 4
python ml/src/evaluate.py --checkpoint ml/models/best.pt
```

`ml/notebooks/colab_train.ipynb` runs the same scripts on Colab, downloads the dataset
itself and checkpoints to Google Drive after every epoch, so an interrupted session resumes
with `--resume`. A GPU is the comfortable option, not a requirement: the run reported below
was trained on a 22-core CPU at 320px, where a fine-tuning epoch takes about 13 minutes.
Inference runs on CPU in well under a second.

DenseNet121 (ImageNet weights), single logit, `BCEWithLogitsLoss` with `pos_weight = 4.67`
to counter the 1:4.7 class imbalance. Stage 1 trains the classifier head with the backbone
frozen; stage 2 unfreezes everything at a lower learning rate. Input is 384x384 rather than
the usual 224 because the median fracture covers only 0.40% of the image.

## Grad-CAM, quantified

A heatmap that looks convincing proves nothing, so every heatmap is scored against the
924 real COCO fracture boxes on the fractured test images:

- **Pointing game**: does the hottest pixel of the heatmap fall inside an annotated box?
- **IoU**: threshold the heatmap at a fraction of its peak, take the bounding box of the
  largest activated region, overlap it with the annotation.
- **Box coverage**: how much of the annotated fracture the activated region covers.

They are reported against baselines, because the raw numbers mean nothing alone: a peak
thrown uniformly at random (hit probability = the fraction of the image the boxes cover,
fractures being tiny), and a centred square the average size of the model's own regions.
Beating those is the claim; the absolute value is not.

```bash
python ml/src/gradcam.py --self-test                          # metrics on synthetic cases
python ml/src/gradcam.py --checkpoint ml/models/best.pt --image IMG0000057.jpg
python ml/src/eval_gradcam.py --checkpoint ml/models/best.pt  # JSON + example grid in reports/
```

The localisation metrics are verified on synthetic heatmaps whose answer is known by hand
(`--self-test`), so a broken metric cannot be mistaken for a bad model.

### What it actually scores

On the 106 fractured test images, at a heatmap threshold of 0.5:

| | model | baseline | verdict |
|---|---|---|---|
| Pointing game (peak inside an annotated box) | **0.113** | 0.008 random peak · 0.047 image centre | 13× chance |
| IoU, mean | **0.029** | 0.032 centred box of equal area | **loses to the baseline** |
| IoU, median | 0.016 | 0.018 | loses |
| Box coverage (annotation inside the region) | 0.618 mean, 1.000 median | - | finds it, but loosely |

**The honest reading: the heatmap points in the right direction and cannot draw a box.**
The peak beats a random pixel by thirteen times, so the attention carries real signal. The
IoU does not beat a centred square of the same area, so as a localiser it is worth nothing
over a trivial guess. No test image reaches IoU 0.25, and 85 of 106 fall below 0.05.

The cause is measurable, not mysterious: the activated region covers **11.3%** of the image
while the average annotated fracture covers **0.84%**, the heatmap is about thirteen times
too large. Grad-CAM reads the last convolutional block, which for a 320px input is a 10×10
grid, so one cell is 32×32 pixels and a tight box around a hairline fracture is physically
not expressible. Tightening the threshold confirms it: IoU climbs from 0.020 at 0.3 to 0.050
at 0.7, and the median box coverage of 1.000 says the region usually *contains* the fracture
while being far too wide.

`reports/gradcam_examples.png` shows this directly. In the best cases the hot region sits on
the correct wrist or ankle and overlaps the annotation (IoU 0.15-0.17). In the middle cases
the peak is near the right spot but the annotation is a few pixels wide, so IoU collapses
anyway, one image is a pointing-game *hit* with IoU 0.015. In the worst cases the attention
is on the wrong structure entirely: the metacarpals instead of the wrist, the elbow instead
of the forearm, the ribs instead of the shoulder.

So Grad-CAM is usable as an explanation of where the model looked, and **not** as a detector.
Drawing a box around a fracture is Phase 8's job (YOLO), and this measurement is the reason
it is a separate phase rather than a nice-to-have.

## Confidence and the review state

A probability straight out of the sigmoid is not a probability: the classifier is trained with
`pos_weight = 4.67`, which deliberately pushes its logits up, so its scores are both overconfident
and shifted. Two post-hoc fixes are fitted on **validation** and compared there:

- **Temperature scaling**: one scalar, `p = sigmoid(z / T)`. It can stretch or squash the scores
  but cannot move them, so it cannot undo the `pos_weight` shift.
- **Platt scaling**: two parameters, `p = sigmoid(a·z + b)`. The bias `b` is exactly the missing
  degree of freedom.

Whichever has the lower NLL **on validation** is the one used; both stay monotone, so AUC is
unchanged by either. Quality is reported as ECE, NLL and Brier score, with a reliability diagram.

On top of the calibrated probability sit two thresholds: below `lo` the case is reported as no
fracture, above `hi` as fracture, and in between the app declines to decide and marks the case
**needs doctor review**. The band is the narrowest one that reaches a target accuracy on
validation, so coverage stays as high as the target allows. The honest number here is not accuracy
on its own but the pair (how many cases the model decides, how often it is right on those), plus
the fractures it still confidently misses.

Two guards keep the band honest, both learned the hard way. The search covers about 5,000
candidate bands, so without a **minimum coverage** it reliably finds a tiny confident corner,
five images, all correct, "100% accuracy", which is noise wearing a result's clothes. And when
no band reaches the target, the band **decides nothing and defers everything**: the tempting
fallback of keeping the most accurate band would, on an uninformative model, mean calling every
case healthy, which scores 83% on this class balance while hiding every fracture.

Expect the band to look slightly worse on test than on val anyway. Choosing one band out of
thousands on 617 validation images is a selection, and selections are optimistic.

```bash
python ml/src/calibrate.py --self-test                          # the maths, on synthetic cases
python ml/src/calibrate.py --checkpoint ml/models/best.pt       # writes ml/models/calibration.json
```

`ml/models/calibration.json` holds `a`, `b` and the two thresholds, the only thing the API needs
to turn a logit into a decision.

### What calibration achieved

Platt won on validation NLL (0.262 against 0.346) and was applied unchanged to test:

| on test | raw sigmoid | after Platt |
|---|---|---|
| ECE (expected calibration error) | 0.1325 | **0.0404** |
| NLL | 0.3267 | **0.2412** |
| Brier | 0.1016 | **0.0694** |

Calibration error drops by a factor of three. The prediction made above held up under
measurement: temperature scaling fitted **T = 0.995** and changed ECE from 0.1325 to 0.1323,
i.e. nothing, because the problem was a `pos_weight` *shift* and temperature can only scale.
Platt's bias term came out at **b = −1.356**, which is precisely that shift being undone.

### The review band: the criterion had to change

The first version asked for a target **accuracy** on the cases the band decides, default 0.90.
It returned `lo = hi = 0.35`, a band of zero width that deferred nothing, while confidently
calling 28 of 106 test fractures healthy. The code was right and the instruction was wrong:
83% of this dataset is healthy, so the model clears 90% accuracy by leaning on the majority
class, and the widest band meeting that bar is no band at all. Accuracy cannot express the
thing that matters here, because it prices a missed fracture and a false alarm the same.

The criterion is now two conditions, both measured on the cases the band decides by itself:

- **At most 5% of all fractures may be confidently called healthy.** A fracture sent to
  review is not a miss, that is the system working. This is the safety constraint.
- **Confident fracture calls must be at least 70% precise.** Without this, the band could
  satisfy the first condition by shouting "fracture" at everything, which is safe and useless.

The narrowest band meeting both wins, the minimum-coverage guard stays, and the fail-safe
stays: if nothing qualifies, the band defers everything rather than guessing. Both thresholds
were fixed on **validation** before test was looked at, and test was then run once.

| | val | test |
|---|---|---|
| band | (0.02, 0.34) | same, applied unchanged |
| decides on its own | 53.5% | **51.1%** |
| sent to a doctor | 287 of 617 | **297 of 608** |
| accuracy on what it decides | 0.8818 | **0.9035** |
| fractures confidently missed | 5 of 109 (4.6%) | **2 of 106 (1.9%)** |
| precision of confident fracture calls | 0.7043 | **0.7407** |

**Confident misses fall from 28 to 2.** The price is that the app now asks a doctor about
roughly half of everything, which is the honest capability of a 0.92-AUC model on fractures
that cover under 1% of the image. Test came out better than validation on the safety
constraint (1.9% against 4.6%), so the band is not a validation artefact.

Both numbers are flags: `calibrate.py --max-missed-fraction 0.10 --min-precision 0.70` roughly
halves the referrals at double the misses. Which pair ships is a safety judgement.

A self-test case locks the regression in: a synthetic majority-class split where a single
threshold scores 95% accuracy while hiding 50 of 170 fractures. The old rule accepted it; the
new one refuses to collapse and holds misses to 7 of 170.

## API (FastAPI + PostgreSQL)

```bash
.venv/Scripts/pip install -r backend/requirements.txt
.venv/Scripts/python backend/smoke_test.py --checkpoint ml/models/best.pt   # end-to-end check
uvicorn app.main:app --app-dir backend --reload                             # http://localhost:8000/docs
```

| Method | Path | What it does |
|---|---|---|
| `POST` | `/upload` | Validates and stores one X-ray, returns an `upload_id` |
| `POST` | `/analyze` | Runs the classifier on a stored upload, records the decision |
| `GET` | `/history` | Past analyses, newest first, paginated, filterable by review state |
| `POST` | `/feedback` | A doctor's `correct` / `wrong` on one analysis |
| `GET` | `/analyses/{id}` | One analysis with its feedback |
| `GET` | `/analyses/{id}/gradcam` | The Grad-CAM overlay as a PNG |
| `GET` | `/analyses/{id}/image` | The original X-ray |
| `GET` | `/health` | Database and model state, and the live review band |

Upload and analyse are two calls on purpose: validating bytes is cheap, a CPU forward
pass plus Grad-CAM is not, and the same X-ray can be re-analysed with a retrained model
without being uploaded again.

**Upload validation.** The extension must be allowed; the type is decided by *decoding the
bytes*, not by trusting the extension or the `Content-Type` header, an executable renamed
`.jpg` passes the first check and fails this one. Size is checked twice: the declared
`Content-Length` is refused before the body is touched, and the read itself still stops at
the limit, because a chunked upload declares no length and a declared one can lie. Neither
check undoes the fact that the ASGI server has already received the bytes; what they
guarantee is that the process never *holds* more than the limit. The client's filename is
kept for display only, on disk every file is a UUID, so `../../etc/passwd` has nowhere to
go, and identical bytes uploaded twice come back with `duplicate_of` pointing at the
earlier upload.

**The model is loaded once**, in the app's lifespan handler, not per request. A missing
checkpoint does not stop the app: `/analyze` returns 503 and `/health` reports
`degraded`, while history and feedback keep working.

**Three tables**, because they change for different reasons. `uploads` is the file.
`analyses` is what one model said about one upload, it stores the raw logit as well as
the calibrated probability, plus the review band it was judged against, so an old row
stays interpretable after the thresholds change. `feedback` is what a doctor said about an
analysis: appended, never overwriting the model's own verdict, since comparing the two
later is the entire point of the loop.

`/analyze` returns one of three verdicts, not two. It applies
`p = sigmoid(a·logit + b)` from `ml/models/calibration.json` and compares `p` with the
review band from the same file: below `lo` no fracture, above `hi` fracture, in between
**needs doctor review**. The file currently carries `lo = 0.02, hi = 0.34`, which defers
about half of all cases; the API reads the band from that file, so retuning it needs no code
change. Each response also carries the disclaimer, a `provisional_model` flag so a
smoke-test checkpoint can never be presented as a result, and an `input_warning` when the
upload does not look like a radiograph.

### Running it with Docker

```bash
cp .env.example .env        # then set POSTGRES_PASSWORD
docker compose up -d        # page on :8080, api on :8000, postgres on :5432
```

`ml/models` is mounted read-only rather than copied into the image, the weights are not in
the repository, so the container uses whatever checkpoint is on the host. torch is
installed from the CPU wheel index; the default PyPI wheel pulls about 2 GB of CUDA
libraries the image can never use.

The first start builds the images and needs the internet; after a code change add `--build`.
`web` is the built Vue page served by nginx, which also passes `/api/` on to the API, so the
browser only ever talks to one address. To work on the page itself, run
`npm --prefix frontend install` once and then `npm --prefix frontend run dev`
(`http://localhost:5173`, same API).

## Results

DenseNet121, 320×320, two-stage transfer learning, `pos_weight = 4.67`. Trained on CPU
(22 cores) in **1h 21m** over 8 epochs, stopped early: validation AUC peaked at **epoch 4**
and the model began to overfit from epoch 5, training loss kept falling from 0.71 to 0.48
while validation loss rose from 0.65 to 0.86. The checkpoint is selected on **validation
AUC**, never on test.

**Test split: 608 images, 106 fractured / 502 not.** The threshold is tuned for F1 on
validation and applied unchanged to test.

| | threshold 0.5 | threshold 0.705 (tuned on val) |
|---|---|---|
| Accuracy | 0.8635 | **0.9062** |
| Precision | 0.5742 | **0.7426** |
| Recall | **0.8396** | 0.7075 |
| Specificity | 0.8685 | **0.9482** |
| F1 | 0.6820 | **0.7246** |
| Balanced accuracy | **0.8541** | 0.8279 |
| **ROC-AUC** | **0.9215** | 0.9215 |

Confusion matrix at the tuned threshold:

```
                 predicted
               no-fx    fx
actual no-fx     476     26
actual fx         31     75
```

**What is weak.** Recall. At the tuned threshold the model misses **31 of 106 fractures,
29%**. The threshold was chosen to maximise F1, which treats a missed fracture and a false
alarm as equally bad; for a clinical decision-support tool they are not, and the 0.5 column
(84% recall, 57% precision) is arguably the more defensible operating point. The project
ships the F1 threshold because that is what was tuned on validation, and changing it after
seeing the test numbers would be exactly the leakage this split was built to prevent.

**What is solid.** AUC 0.9215 says the ranking is genuinely good, the model separates
fractured from healthy well, and the weakness is in where the line is drawn, not in what it
learned. Test AUC came out slightly *above* validation AUC (0.9102), so the selection on
validation did not flatter the result.

Numbers come from `reports/test_metrics.json`, `reports/gradcam_metrics.json` and
`reports/calibration.json`, all regenerable with the three commands above.

**Not yet measured:** cross-dataset validation on MURA (Phase 9) and detection mAP
(Phase 8). Nothing here is claimed for them.

## Running the demo

One procedure, in this order. It needs no internet.

```powershell
docker compose up -d
```

Then open **`http://localhost:8080`**, choose or drop an X-ray and press **Analyze**. The
command returns only once the API is healthy, so the page is usable straight away; a start
with the images already built took 12 seconds. The API warms the model up at startup, so the
first upload is not the slow one. Measured on this laptop's CPU, upload plus analyze plus Grad-CAM over
HTTP: **539 ms** for the first request and **460-540 ms** afterwards, of which 95-170 ms is
the model itself.

**If Docker will not start**, the API and the page run on the host against a file database,
with no PostgreSQL and no containers. Two terminals, both in the repository root:

```powershell
$env:DATABASE_URL="sqlite:///./data/demo.db"; .venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000
```

```powershell
npm --prefix frontend run dev
```

Then open `http://localhost:5173`. This needs `frontend/node_modules`, so run
`npm --prefix frontend install` once while there is internet. Everything works the same
except that history lives in `data/demo.db` instead of PostgreSQL.

**Offline is verified, not assumed.** The image was run on a Docker network marked
`internal`, where DNS fails and `download.pytorch.org` is unreachable; the model still loaded
and returned the same probability to four decimal places. Nothing is downloaded at startup:
the backbone is built with `weights=None` and the trained weights are mounted from disk.
The page carries its own fonts: across a full run of the six images below, the browser made
no request to any address other than `localhost:8080`.

### Suggested demo images

All from the **test** split, so the model has never trained on them. Copied to
`outputs/demo/` (git-ignored). The probabilities are what the running API actually returns;
the page rounds them, and shows the extremes as `>99%` and `<1%`.

| file | p | the app says | truth | worth saying |
|---|---|---|---|---|
| `IMG0001867.jpg` | 0.9936 | fracture | fractured | leg, with metal hardware, the clearest case |
| `IMG0001959.jpg` | 0.0001 | no fracture | healthy | the other extreme, no hesitation |
| `IMG0002620.jpg` | 0.1625 | **needs doctor review** | fractured | a shoulder it is unsure about, and it is right to be |
| `IMG0002136.jpg` | 0.1787 | **needs doctor review** | healthy | same uncertainty, opposite truth: the band is not a hidden verdict |
| `IMG0003012.jpg` | 0.8147 | fracture | **healthy** | **a confident false alarm**, show this one |
| `IMG0002617.jpg` | 0.0018 | no fracture | **fractured** | **a confident miss**, one of only 2 in 608 |

The last two are the honest part of the demo. The fifth is the failure mode the model has
most of (26 false alarms on test); the sixth is the rare and more serious one.

### What the app does with input that is not an X-ray

It answers anyway. Nothing in the model knows what a bone looks like, so a photograph gets a
probability like anything else. There is one weak guard: radiographs are grayscale, across
60 random FracAtlas test images mean saturation was exactly 0.0000, while colour images score
0.25-0.74, so an upload above 0.05 comes back with `looks_like_xray: false` and an
`input_warning`, and the page says so above a greyed-out answer. The flag is stored with the
upload, so the history marks the case too. The check catches a colour photograph and
**nothing else**: a grayscale picture of a face, a document or a cat passes silently and gets
a number.

Everything else was tried and none of it crashes the server: a `.txt` file, an executable
renamed `.jpg`, an empty file, a JPEG cut to a third of its bytes, a 1×1 image, 4000×4000,
RGBA, CMYK, progressive JPEG and an 11 MB upload. The first three and the oversized one are
rejected with a readable 400; the rest are accepted and analysed. A truncated JPEG is
accepted deliberately, 59 FracAtlas files are truncated, so `LOAD_TRUNCATED_IMAGES` is on
and the missing rows are filled with grey.

## Roadmap (not built)

Bone segmentation · multi-view analysis · PACS/RIS integration · healing-progress monitoring
