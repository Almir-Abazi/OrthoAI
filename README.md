# OrthoAI: fracture analysis of bone X-rays

You upload an X-ray. The app says whether it sees a fracture, how sure it is and where.
When it is not sure enough, it says so and asks for a doctor instead of guessing.

> **Disclaimer.** This is a student research prototype. Its output is **not a medical
> diagnosis** and must be checked by a qualified health professional.

The model learned only **hands, legs, hips and shoulders**. An X-ray of any other body part, such as
the chest, spine or skull, still gets an answer, and that answer means nothing.

## What you get back

- **A verdict and a probability**, *calibrated*: adjusted afterwards so "80%" really happens
  about 80% of the time.
- **Needs doctor review** when the probability lands in a middle range and the app refuses to
  decide. This is the main idea of the project.
- **A heatmap** (Grad-CAM) of where the model reacted, **a red box** from a second model trained
  only to find locations, a report, and a correct/wrong button that stores a doctor's view.

```
browser (Vue) → FastAPI → DenseNet121 → probability → verdict or "needs review"
                        → Grad-CAM    → heatmap        PostgreSQL stores uploads,
                        → yolo11n     → box            analyses and doctor feedback
```

## Run it

You need Docker. The first build needs an internet connection; after that the app runs offline.

1. Clone this repository and open a terminal in its folder.
2. Download `orthoai-models-v1.0.zip` (31 MB) from
   [Releases](https://github.com/Almir-Abazi/OrthoAI/releases/tag/v1.0) into the same folder. It
   holds the two trained models. Unpack it there, so the files land in `ml/models/`:

```powershell
Expand-Archive orthoai-models-v1.0.zip -DestinationPath . -Force
```

3. Set a password and start the app:

```powershell
cp .env.example .env        # then set POSTGRES_PASSWORD
docker compose up -d        # page on http://localhost:8080
```

Without the models the app still starts, but it reports the model as missing.

More: [docs/DEMO.md](docs/DEMO.md) (demo steps, no-Docker version, which images to show) ·
[docs/API.md](docs/API.md) (endpoints, upload, DICOM) · [docs/REPORT.md](docs/REPORT.md) (how it
was all measured, and what is wrong with it).

## Results

Data: **FracAtlas**, 4,083 X-rays, 719 with a fracture. Everything below is from the **test**
set (608 images, 106 with a fracture). The models never saw these images, but may have seen other
X-rays of the same patients (limitation 1). Raw numbers: `reports/*.json`.

**The best result: when the app says "no fracture", it is right 201 times out of 203 (99.0%, 95%
interval 96.5-99.9%).** Always saying "no fracture" would be right 83% of the time.

### Does it find fractures? (DenseNet121)

The cut-off between "fracture" and "no fracture" was picked on the validation set, then used on
the test set without changing it.

| | value | in plain words |
|---|---|---|
| Accuracy | 0.9062 | 551 of 608 images judged correctly |
| Recall | 0.7075 | it found **75 of the 106 fractures** |
| Precision | 0.7426 | it called 101 images fractured; 75 really were |
| ROC-AUC | 0.9215 | given one fractured and one healthy image, it scores the fractured one higher 92% of the time |

**The weak number is recall: 31 fractures were missed.** A lower cut-off finds 89 of 106, but
then falsely alarms on 66 healthy images instead of 26. No setting makes both good.

The same cut-off, per body part:

| body part | fractures found | healthy images flagged |
|---|---|---|
| hand | 45 of 56 | 20 of 134 |
| leg | 20 of 32 | 2 of 285 |
| several parts in one image | 9 of 16 | 4 of 44 |
| hip | 1 of 1 | 0 of 26 |
| shoulder | 0 of 1 | 0 of 13 |

In hands it finds more fractures and raises more false alarms; in legs the opposite. **Hips and
shoulders are practically untested**, with one fracture each.

### Does it know when it is unsure?

This is the answer to the problem above. Two thresholds, 0.02 and 0.34, cut out a middle range; anything inside it becomes **needs doctor review**.

| | value | in plain words |
|---|---|---|
| Decides by itself | 51.1% | 311 of 608 images; the other 297 go to a doctor |
| "No fracture" is right | 99.0% | 201 of 203 |
| "Possible fracture" is right | 74.1% | 80 of 108; the other 28 are false alarms |
| Accuracy on both together | 0.9035 | 281 of 311, no better than answering everything (0.9062) |
| Fractures still missed | 2 of 106 | down from 31, but see below |
| Calibration error | 0.13 → 0.04 | its stated confidence is now roughly honest |

It misses 2 fractures instead of 31, and in exchange asks a doctor about half of everything. Two is a
very small count, so do not read it as an exact rate: a separate cross-check on the validation set
missed 6 of 109. The real rate is more likely about 2 to 6%.

### Where is the fracture? (Grad-CAM and yolo11n)

**The heatmap cannot locate a fracture, and that is reported as a failure.** Its hottest point
lands inside the real fracture in 12 of 106 images, better than chance, but the area it
highlights matches the real fracture *worse than a plain square drawn in the middle of the
image* (0.029 against 0.032), because it covers 11% of the image while an average fracture covers
0.8%. It shows where the model looked, nothing more. Hence a separate detector, on the same 106
images with 133 marked fractures:

| | value | in plain words |
|---|---|---|
| Recall | 0.4511 | it found **60 of the 133 fractures** |
| Precision | 0.6541 | about 65% of the boxes it drew **on these images** were on a real fracture |
| mAP50 | 0.4922 | overall box quality, counting a box as correct when it overlaps the real one by at least half |
| mAP50-95 | 0.1966 | the same, but demanding much tighter overlap |

Those 106 images all have a fracture. On all 608 test images, run the way the app runs it, **38 of
the 502 healthy ones (8%) also get a box**, and only 59 of all 124 boxes (48%) are on a real fracture.
So a box alone is about as likely to be wrong as right.

It finds fewer than half of the fractures, and is still the only part that locates anything. Its box
never changes the verdict, which comes from the first model alone.

## Limitations

1. **Some test X-rays probably have a partner in training.** FracAtlas has no patient IDs, but
   consecutive image numbers are often two views of the same body part. 229 of the 608 test images have
   such a neighbour in the training set, against about 13% expected by chance, so roughly **1 in 4** is
   probably affected. This is inferred from the numbering, not proven. **The results above, 0.9215
   included, are probably too good**, by an amount not measured yet. A split that keeps neighbours
   together is ready, and the models have not been retrained on it: [docs/RETRAIN.md](docs/RETRAIN.md).
2. **Tested on one dataset only.** An external test is planned and not done.
3. **Half of all cases go to a doctor.** Useful, but far from automatic.
4. **It does not know what a bone is.** A grayscale photo of a cat also gets a probability; the
   only check catches colour photos.
5. **The review range's "70% precision" is measured on the data it was chosen on.** Tested
   properly it is 0.68.
6. **The percentages hold only where about 18% of X-rays show a fracture**, as in FracAtlas. Where
   fractures are rarer or more common, the calibration and the share of right answers change.
7. **It may partly recognise metal.** 70 of the 72 training X-rays with metal in them are fractures.
8. **DICOM support is basic**: single-frame greyscale only.

## Roadmap (not built)

Bone segmentation · multi-view analysis · PACS/RIS integration · healing-progress monitoring.

## Reproduce

Download FracAtlas ([docs/DATASET.md](docs/DATASET.md)), then run the commands in
[docs/REPORT.md](docs/REPORT.md), Appendix A. Both models were trained on a CPU, in 1 h 21 m and
3 h 28 m. A GPU is faster but not needed; `ml/notebooks/colab_train.ipynb` runs it on Colab.

## Data and licences

- **Code: AGPL-3.0** (`LICENSE`), because it uses `ultralytics`, which is AGPL-3.0.
- **FracAtlas: CC BY 4.0**, not included here. Download it yourself.
- **Trained models: AGPL-3.0**, in [Releases](https://github.com/Almir-Abazi/OrthoAI/releases), not in the code.
- **Nothing sensitive is committed**: no X-ray images, no model files, no database. Only
  the split files in `data/`, with filenames and labels, are included.
- **DICOM files are never stored**, only the converted image, so patient names in the file
  headers are dropped immediately.
