# OrthoAI: AI-Powered Orthopedic X-Ray Analysis

> **Disclaimer.** OrthoAI is a research prototype for decision support. Its output is
> **not a medical diagnosis** and must be reviewed by a qualified health professional.

A platform that analyzes bone X-rays to detect and localize fractures, and returns
structured results, a Grad-CAM visualization, a calibrated confidence score and a
preliminary report.

## Status

Phases 1-6 of 10, dataset, split, classifier, quantified Grad-CAM, calibration with a review
state, and the FastAPI + PostgreSQL backend. The classifier is trained and the numbers below are
measured on the held-out test split.

**Dataset:** FracAtlas, 4,083 X-rays, 719 fractured / 3,364 non-fractured (1:4.7), 924 annotated bounding boxes with segmentation masks.

**Split:** 70/15/15 stratified on class and body part (train 2,858 / val 617 / test 608), built from `dataset.csv` and reproducible from `data/splits/`.

**Known limitation:** FracAtlas carries no patient identifiers, so the split is image-level, not patient-level, the same patient may appear in several splits. What the split does guarantee is that byte-identical images never straddle train and test: 12 such duplicate groups (27 images) exist in the dataset and are kept together. Cross-dataset validation on MURA (Phase 9) is what tests generalization here.

## What this project focuses on

- **Reliability over raw accuracy**: calibrated confidence (ECE 0.13 → 0.04) with a
  "needs doctor review" state. The state is built and wired through to the API, but at the
  current accuracy target the band collapses and defers nothing, see below, it is reported
  as a finding rather than hidden.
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

### The review band collapsed, and that is a real finding

With the target accuracy left at its default of 0.90, the search returned `lo = hi = 0.35`:
a band of zero width. It covers 100% of cases and **defers nothing**. `needs_review`, the
state this whole phase exists for, currently never fires.

This is the search doing exactly what it was told, and the instruction being wrong. It
maximises coverage among bands that reach the target, and the model already reaches 90.3%
accuracy on validation unaided at a single threshold of 0.35, so the widest band meeting
the bar is no band at all. A review state only has something to buy when the target is set
*above* what the classifier manages on its own. Raising `--target-accuracy` is the fix;
choosing the number is a judgement about how much coverage is worth how much safety, and it
has not been made yet.

What the collapsed band does on test, for the record: 100% coverage, 91.1% accuracy on the
cases it decides, 28 fractures confidently called healthy.

Sweeping the target shows what the state is worth once it is asked for something the model
cannot already do alone. Each row is the band chosen on validation, then measured on test:

| target | band | decides (test) | accuracy on those | sent to review | fractures missed |
|---|---|---|---|---|---|
| 0.90 *(current)* | (0.35, 0.35) | 100.0% | 0.9112 | 0 | 28 |
| 0.92 | (0.38, 0.45) | 97.0% | 0.9186 | 18 | 31 |
| 0.94 | (0.38, 0.64) | 92.8% | 0.9309 | 44 | 31 |
| **0.95** | **(0.23, 0.64)** | **86.0%** | **0.9503** | **85** | **18** |
| 0.96 | (0.18, 0.84) | 78.0% | 0.9662 | 134 | 16 |
| 0.97 | (0.11, 0.91) | 65.6% | 0.9699 | 209 | 12 |
| 0.98 | (0.01, 0.86) | 32.1% | 0.9949 | 413 | 1 |

At 0.95 the band asks a doctor about 14% of cases and in exchange is right 95% of the time
on the rest, with missed fractures falling from 28 to 18. The target is met on test as
closely as on validation (0.9502 against 0.9503), so this particular selection is not an
artefact of choosing one band out of thousands. Past 0.97 the model defers so much that it
stops being an assistant. Any row is reproducible with
`calibrate.py --target-accuracy <value>`; which row ships is a safety judgement, not a
measurement, and has not been made.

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
**needs doctor review**. The file currently carries `lo = hi = 0.35`, a band of zero width,
so in practice every case is decided and none is deferred; the API behaviour follows the
file and needs no change when the band is retuned. Each response also carries the
disclaimer and a `provisional_model` flag, so a smoke-test checkpoint can never be
presented as a result.

### Running it with Docker

```bash
cp .env.example .env        # then set POSTGRES_PASSWORD
docker compose up --build   # api on :8000, postgres on :5432
```

`ml/models` is mounted read-only rather than copied into the image, the weights are not in
the repository, so the container uses whatever checkpoint is on the host. torch is
installed from the CPU wheel index; the default PyPI wheel pulls about 2 GB of CUDA
libraries the image can never use. The frontend joins this file in Phase 7.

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

## Roadmap (not built)

Bone segmentation · multi-view analysis · PACS/RIS integration · healing-progress monitoring
