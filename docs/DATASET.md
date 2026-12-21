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

## MURA (external validation, Phase 9)

- Request access: https://stanfordmlgroup.github.io/competitions/mura/
- Requires accepting Stanford's research-use agreement. Extract to `data/raw/MURA/`.
- Not needed before Phase 9.
