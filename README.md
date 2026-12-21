# OrthoAI: AI-Powered Orthopedic X-Ray Analysis

> **Disclaimer.** OrthoAI is a research prototype for decision support. Its output is
> **not a medical diagnosis** and must be reviewed by a qualified health professional.

A platform that analyzes bone X-rays to detect and localize fractures, and returns
structured results, a Grad-CAM visualization, a calibrated confidence score and a
preliminary report.

## Status

Phases 1-5 of 10, dataset, split, classifier, quantified Grad-CAM, calibration and the review state are implemented. **No real training run yet**, so no metrics are reported.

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
backend/       FastAPI application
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

Training needs a GPU. `ml/notebooks/colab_train.ipynb` runs the same scripts on Colab,
downloads the dataset itself and checkpoints to Google Drive after every epoch, so an
interrupted session resumes with `--resume`. Inference runs on CPU.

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

## Results

Not measured yet. Real metrics only, this table stays empty until training has run.

## Roadmap (not built)

Bone segmentation · multi-view analysis · PACS/RIS integration · healing-progress monitoring
