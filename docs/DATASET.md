# Datasets

Datasets are **never committed**. `data/` is git-ignored except `data/splits/*.csv`.

## FracAtlas (primary: labels + bounding boxes)

- Paper: Abedeen et al., *Scientific Data* (2023), https://www.nature.com/articles/s41597-023-02432-4
- Download (Figshare): https://doi.org/10.6084/m9.figshare.22363012
- Check the license on the Figshare record before any reuse.

### How to download

1. Open the Figshare link above and download the archive (`FracAtlas.zip`, ~2 GB).
2. Extract it so the dataset root lands at `data/raw/FracAtlas/`.
3. Verify with the inspection script (below). Do not move or rename anything inside.

Expected layout after extraction (the script tolerates variations):

```
data/raw/FracAtlas/
├── images/
│   ├── Fractured/
│   └── Non_fractured/
├── Annotations/
│   ├── COCO JSON/
│   ├── PASCAL VOC/
│   ├── YOLO/
│   └── VGG JSON/
├── Utilities/
└── dataset.csv
```

### Verify your copy

```bash
python ml/src/inspect_dataset.py --root data/raw/FracAtlas
```

It writes a machine-readable summary to `data/raw/fracatlas_inspection.json` (ignored by git)
and prints: image count, fracture vs non-fracture balance, available annotation formats,
bounding-box presence, and whether any patient identifier exists in the metadata.

### What is actually in it (measured, not quoted from the paper)

Produced by `ml/src/inspect_dataset.py` and `ml/src/eda.py`.

| | |
|---|---|
| Images | 4,083 unique (4,085 files on disk - two are duplicated across folders) |
| Balance | 719 fractured / 3,364 non-fractured = **1:4.68** -> `pos_weight = 4.68` |
| Annotations | 924 bounding boxes + segmentation masks over 719 images (COCO, PASCAL VOC, YOLO) |
| Sizes | 11 distinct (w,h) pairs; median 373x454, max 2880x2880 |
| Colour | 3,478 RGB, 605 grayscale -> force one channel convention |
| Views | frontal 2,199, lateral 1,188, oblique 366, multiple 330 |
| Flags | 99 images with metal hardware, 396 multi-panel scans |

**Fracture rate by body part:** hand 29.7% (381/1281), multiple 26.6% (106/398), leg 10.0%
(212/2124), shoulder 9.9% (10/101), hip 5.6% (10/179). Hip and shoulder hold ~10 positives each,
too few for per-part metrics.

**Fractures are small.** The median box covers **0.40% of the image** (p5 0.12%, p95 2.31%).
At a 224x224 input that is ~201 px, about a 14x14 patch; the 5th percentile is nearer 8x8.
This argues for a 320 or 384 input and against aggressive cropping.
Boxes per image: 1 -> 548 images, 2 -> 146, 3+ -> 25.

### Two data quality problems, both handled

1. **Mislabeled duplicates.** `IMG0003375.jpg` and `IMG0003376.jpg` sit in *both*
   `images/Fractured/` and `images/Non_fractured/`. `dataset.csv`, COCO and YOLO all label them
   fractured, so the `Non_fractured/` copies are a packaging error.
   -> Labels are read from `dataset.csv`; folder names are never used.

2. **Byte-identical images under different IDs.** 12 groups covering 27 images are exact copies
   with different `image_id`s (e.g. `IMG0000003` = `IMG0000005` = `IMG0002291` = `IMG0002293`).
   A plain random split would have put the same X-ray in both train and test and inflated the
   test score. -> `build_split.py` hashes every file and keeps identical content in one split.
   Labels inside each group are consistent, so no relabelling was needed.

### Split

Image-level (no patient IDs exist), stratified on (fractured, body_part), 70/15/15, seed 42.

| split | images | fractured | rate | boxes |
|---|---|---|---|---|
| train | 2,858 | 504 | 17.6% | 653 |
| val | 617 | 109 | 17.7% | 138 |
| test | 608 | 106 | 17.4% | 133 |

`build_split.py` asserts at build time that no image is in two splits and no identical content
crosses splits. Output: `data/splits/{train,val,test}.csv` + `split_summary.json` (committed).

## MURA (external validation, Phase 9)

- Request access: https://stanfordmlgroup.github.io/competitions/mura/
- Requires accepting Stanford's research-use agreement. Extract to `data/raw/MURA/`.
- Not needed before Phase 9.
