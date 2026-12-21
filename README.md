# OrthoAI: AI-Powered Orthopedic X-Ray Analysis

> **Disclaimer.** OrthoAI is a research prototype for decision support. Its output is
> **not a medical diagnosis** and must be reviewed by a qualified health professional.

A platform that analyzes bone X-rays to detect and localize fractures, and returns
structured results, a Grad-CAM visualization, a calibrated confidence score and a
preliminary report.

## Status

Phases 1-6 of 10, dataset, split, classifier, quantified Grad-CAM, calibration with a review state, and the FastAPI + PostgreSQL backend.

**Dataset:** FracAtlas, 4,083 X-rays, 719 fractured / 3,364 non-fractured (1:4.7), 924 annotated bounding boxes with segmentation masks.

**Split:** 70/15/15 stratified on class and body part (train 2,858 / val 617 / test 608), built from `dataset.csv` and reproducible from `data/splits/`.

**Known limitation:** FracAtlas carries no patient identifiers, so the split is image-level, not patient-level, the same patient may appear in several splits. What the split does guarantee is that byte-identical images never straddle train and test: 12 such duplicate groups (27 images) exist in the dataset and are kept together. Cross-dataset validation on MURA (Phase 9) is what tests generalization here.

## What this project focuses on

- **Reliability over raw accuracy**: calibrated confidence with a "needs doctor review" state.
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
python ml/src/train.py --epochs 20 --freeze-epochs 3 --size 384 --batch-size 16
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
**needs doctor review**. While that file carries a band of `(0.0, 1.0)`, which is what
`calibrate.py` writes when no band reached its accuracy target, every case is deferred by
design. Each response also carries the disclaimer and a `provisional_model` flag, so a
smoke-test checkpoint can never be presented as a result.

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

Not measured yet. Real metrics only, this table stays empty until training has run.

## Roadmap (not built)

Bone segmentation · multi-view analysis · PACS/RIS integration · healing-progress monitoring
