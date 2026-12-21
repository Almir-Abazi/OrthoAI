# OrthoAI: AI-Powered Orthopedic X-Ray Analysis

> **Disclaimer.** OrthoAI is a research prototype for decision support. Its output is
> **not a medical diagnosis** and must be reviewed by a qualified health professional.

A platform that analyzes bone X-rays to detect and localize fractures, and returns
structured results, a Grad-CAM visualization, a calibrated confidence score and a
preliminary report.

## Status

Phase 1 of 10, repository scaffold and dataset inspection done.

**Dataset:** FracAtlas, 4,083 X-rays, 719 fractured / 3,364 non-fractured (1:4.7), 924 annotated bounding boxes with segmentation masks.

**Known limitation:** FracAtlas carries no patient identifiers, so the train/val/test split is image-level, not patient-level. Cross-dataset validation on MURA (Phase 9) is what tests generalization here.

## What this project focuses on

- **Reliability over raw accuracy**: calibrated confidence with a "needs doctor review" state.
- **Quantified Grad-CAM**: heatmaps scored against annotated bounding boxes (IoU / pointing game).
- **Cross-dataset validation**: trained on FracAtlas, tested on MURA, with the drop reported honestly.
- **Patient-level split**: no leakage between train/val/test.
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

## Results

Not measured yet. Real metrics only, this table stays empty until training has run.

## Roadmap (not built)

Bone segmentation · multi-view analysis · PACS/RIS integration · healing-progress monitoring
