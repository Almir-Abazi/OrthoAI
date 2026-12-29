# OrthoAI: technical report

> **Disclaimer.** OrthoAI is a research prototype for decision support. Its output is **not a
> medical diagnosis** and must be reviewed by a qualified health professional.

Every number here comes from `reports/*.json`, regenerable with the commands in the README.
Where a number is a selection rather than a measurement, it says so.

## 1. The problem

Given one bone radiograph, say whether it shows a fracture, show where the model looked, say
how sure it is in a number that can be trusted, and refuse to answer when it is not sure
enough. The last two are the point. A classifier that is 90% accurate and silently wrong the
other 10% of the time is not usable for decision support; one that is 90% accurate on the
cases it chooses to answer and hands the rest to a doctor is a different kind of tool.

## 2. Data and split

**FracAtlas**: 4,083 radiographs, 719 fractured and 3,364 not (1:4.7), with 924 annotated
bounding boxes. Split 70/15/15 stratified on class and body part: train 2,858, validation
617, test 608 (106 fractured). Built by `ml/src/build_split.py` with seed 42 and committed as
`data/splits/*.csv`, so it is reproducible without the images.

**The split is image-level, not patient-level, and this is a real limitation.** FracAtlas
ships no patient identifiers, so there is no way to guarantee that two radiographs of the same
patient landed in different splits, and a dataset of 4,083 images from three hospitals almost
certainly contains repeat patients. What the split does guarantee is that byte-identical
images never straddle train and test: 12 such duplicate groups (27 images) were found by hash
and kept together.

**The image numbers show that this is not enough.** Consecutive numbers are often two views of the
same body part. 229 of the 608 test images (38%) have a neighbour, number +1 or -1, in the training
set with the same body part, the same fracture label and the opposite view (one frontal, one lateral).
Images 5 to 40 numbers apart match that way only about 13% of the time. So roughly **1 in 4 test images
probably has its partner in training**. This is inferred from the numbering, not proven.

**So the test results in this report, the AUC of 0.9215 included, are probably too good.** How much can
be estimated by retraining on a split that keeps neighbours together. That split is ready in
`data/splits_grouped/` (0 of 638 test images have such a neighbour), and the models have **not** been
retrained on it yet: [RETRAIN.md](RETRAIN.md). An external dataset (section 9) remains the stronger test.

59 of the dataset's JPEG files are truncated. They are read with Pillow's
`LOAD_TRUNCATED_IMAGES`, which fills the missing rows with grey, in training, evaluation and
the API alike.

## 3. The classifier

DenseNet121 pretrained on ImageNet, one output logit, `BCEWithLogitsLoss` with
`pos_weight = 4.67` against the class imbalance. Two stages: the head trains with the backbone
frozen, then everything unfreezes at a lower learning rate. Input 320×320 rather than the usual
224, because the median annotated fracture covers 0.40% of the image.

Trained on CPU (22 cores) in **1 h 21 m**. Validation AUC peaked at **epoch 4** and the model
overfitted from epoch 5 (training loss fell from 0.71 to 0.48 while validation loss rose from
0.65 to 0.86), so the run was stopped at epoch 7 of 12. **The checkpoint is selected on
validation AUC, never on test.** Runs are logged to MLflow.

### Test results (608 images, 106 fractured)

The decision threshold is tuned for F1 on validation and applied to test unchanged.

| | threshold 0.5 | threshold 0.705 (tuned on val) |
|---|---|---|
| Accuracy | 0.8635 | **0.9062** |
| Precision | 0.5742 | **0.7426** |
| Recall | **0.8396** | 0.7075 |
| Specificity | 0.8685 | **0.9482** |
| F1 | 0.6820 | **0.7246** |
| Balanced accuracy | **0.8541** | 0.8279 |
| ROC-AUC | **0.9215** | 0.9215 |

Confusion matrix at 0.705: 476 TN, 26 FP, 31 FN, 75 TP.

Per body part, at 0.705:

| body part | fractures found | healthy images flagged |
|---|---|---|
| hand | 45 of 56 | 20 of 134 |
| leg | 20 of 32 | 2 of 285 |
| several parts in one image | 9 of 16 | 4 of 44 |
| hip | 1 of 1 | 0 of 26 |
| shoulder | 0 of 1 | 0 of 13 |

Hands and legs behave differently: hands get more false alarms, legs more misses. Hips and shoulders
have one test fracture each, so they are practically untested and no rate is given for them.

Test AUC (0.9215) came out slightly **above** validation AUC (0.9102), so selecting the epoch
on validation did not flatter the result.

## 4. Calibration

A score from this network is not a probability: `pos_weight` deliberately pushes the logits up,
so the scores are both overconfident and shifted. Two post-hoc fixes were fitted on validation
and compared there by NLL:

- **Temperature scaling**, `p = sigmoid(z / T)`: one scalar, which can stretch or squash the
  scores but cannot move them.
- **Platt scaling**, `p = sigmoid(a·z + b)`: the bias `b` is the missing degree of freedom.

Platt won on validation NLL (0.262 against 0.346) and was applied to test unchanged. Both are
monotone, so AUC is untouched by either.

| on test | raw sigmoid | after Platt |
|---|---|---|
| ECE | 0.1325 | **0.0404** |
| NLL | 0.3267 | **0.2412** |
| Brier | 0.1016 | **0.0694** |

The prediction held under measurement: temperature scaling fitted **T = 0.995** and moved ECE
from 0.1325 to 0.1323, i.e. nothing, because the problem was a shift. Platt's bias came out at
**b = −1.356**, which is that shift being undone.

## 5. The doctor-review range

Two thresholds sit on the calibrated probability: below `lo` the case is reported as no
fracture, above `hi` as fracture, and in between the app declines to decide and marks the case
**needs doctor review**.

**The rule for choosing them was changed after the first one failed, and this matters enough to
state plainly.** The first version asked for a target *accuracy* on the cases the band decides,
default 0.90. It returned `lo = hi = 0.35`: a band of zero width that deferred nothing while
confidently calling 28 of 106 test fractures healthy. The code was correct and the instruction
was wrong: 83% of this dataset is healthy, so the model clears 90% accuracy by leaning on the
majority class, and the widest band meeting that bar is no band at all. Accuracy prices a
missed fracture and a false alarm the same, which is exactly what this application cannot do.

The replacement criterion is two conditions, both on the cases the band decides by itself:

- at most **5%** of all fractures may be confidently called healthy, the safety constraint;
- confident fracture calls must be at least **70%** precise, so the band cannot satisfy the
  first condition by calling everything fractured.

The narrowest qualifying band wins. Two guards remain: a minimum coverage, because a search
over ~5,000 candidate bands reliably finds a tiny confident corner that is noise; and a
fail-safe that defers everything when nothing qualifies, rather than falling back to the "most
accurate" band, which on an uninformative model is the one calling every case healthy.

Both thresholds were fixed on validation before test was looked at.

| | val | test |
|---|---|---|
| band | (0.02, 0.34) | same, applied unchanged |
| decides on its own | 53.5% | **51.1%** |
| sent to a doctor | 287 of 617 | **297 of 608** |
| accuracy on what it decides | 0.8818 | **0.9035** |
| fractures confidently missed | 5 of 109 (4.6%) | **2 of 106 (1.9%)** |
| precision of confident fracture calls | 0.7043 | **0.7407** |

**The strongest number is the "no fracture" answer: right for 201 of 203 test images, 99.0%, 95%
interval 96.5-99.9%.** Always answering "no fracture" would be right 83% of the time on this test
set. Accuracy on everything the band decides (0.9035) is no better than the accuracy of answering
every image (0.9062), so it is not the number that shows what the band is good for.

Confident misses fall from 28 to 2. The price is that the app asks a doctor about roughly half
of everything.

**2 of 106 is a very small count.** Its 95% interval runs from 0.2% to 6.6%, and the out-of-fold
check in section 8 missed 6 of 109 (5.5%). The real rate is more likely about 2 to 6%.

**Disclosure: the test split was read again after the criterion changed.** The first criterion
had already been applied to test when it was found to be broken; the replacement was chosen on
validation and test was then run a second time. No test number influenced either criterion or
either threshold, but "test was touched once" is not true for this phase and should not be
claimed.

A second caveat found later: **the 70% precision floor is an in-sample guarantee.** Measured
out of fold (section 8) it reads 0.676-0.689, because the band is chosen by searching thousands
of candidates on the same rows it is then scored against. The 5% miss limit is optimistic in
the same way. This is an argument for the safer limit, not against measuring it.

## 6. Grad-CAM, scored against the annotations

A heatmap that looks convincing proves nothing, so every heatmap is scored against the real
COCO boxes on the 106 fractured test images, at a heatmap threshold of 0.5, and reported
against baselines: a peak thrown uniformly at random, and a centred square the average size of
the model's own regions.

| | model | baseline | verdict |
|---|---|---|---|
| Pointing game (peak inside an annotated box) | **0.113** | 0.008 random · 0.047 image centre | 13× chance |
| IoU, mean | **0.029** | 0.032 centred box of equal area | **loses to the baseline** |
| IoU, median | 0.016 | 0.018 | loses |
| Box coverage (annotation inside the region) | 0.618 mean, 1.000 median | - | finds it, but loosely |

**The heatmap points in the right direction and cannot draw a box.** The peak beats a random
pixel thirteen times over, so the attention carries real signal; the IoU does not beat a
centred square of the same area, so as a localiser it is worth nothing over a trivial guess. No
test image reaches IoU 0.25 and 85 of 106 fall below 0.05.

The cause is measurable: the activated region covers 11.3% of the image while the average
annotated fracture covers 0.84%, so the heatmap is about thirteen times too large. Grad-CAM
reads the last convolutional block, a 10×10 grid at 320 px, so one cell is 32×32 pixels and a
tight box around a hairline fracture is not expressible. Tightening the threshold confirms it:
IoU climbs from 0.020 at 0.3 to 0.050 at 0.7, while the median box coverage of 1.000 says the
region usually *contains* the fracture while being far too wide.

The localisation metrics themselves are verified on synthetic heatmaps whose answer is known by
hand (`gradcam.py --self-test`), so a broken metric cannot be mistaken for a bad model.

## 7. The detector (YOLO)

Grad-CAM cannot localise, so `yolo11n` was trained directly on the boxes, reusing `data/splits`
unchanged: train 554 images / 653 boxes (504 fractured + 50 background), val 120 / 138, test
106 fractured only. The generated labels were checked against the YOLO labels FracAtlas ships
(719 files, largest coordinate difference 0.00000) and drawn back onto the images by eye.

100 epochs at 640 px on CPU, **3 h 28 m**, 125 s an epoch. `best.pt` is **epoch 85**, chosen by
ultralytics on validation fitness.

| | val (120 images) | test (106 images, 133 boxes) |
|---|---|---|
| mAP50 | 0.5866 | **0.4922** |
| mAP50-95 | 0.2516 | **0.1966** |
| precision @ conf 0.364 | 0.8111 | **0.6541** |
| recall @ conf 0.364 | 0.5290 | **0.4511** |
| F1 @ conf 0.364 | 0.6403 | 0.5340 |

mAP averages over the whole precision-recall curve and needs no threshold, so it carries no
choice made on test. Precision and recall do: 0.364 is the best-F1 point of the *validation*
curve, read off the test curves unchanged. Choosing the threshold on test instead would read
F1 0.5638 at conf 0.326. The 0.03 gap is what the discipline costs, and the smaller number is
the one reported.

**Disclosure: the test split was read twice for this run**, once at 17:22 while the evaluation
script was being debugged and once at 17:34 for the numbers above. `best.pt` held identical
weights both times (epoch 85 finished at 17:03 and no later epoch beat it), and the two passes
returned identical numbers. Nothing was chosen from either: the threshold rule, the weights
selection and the model were fixed in code beforehand and none was changed afterwards. The
script now has a `--no-test` flag so a debugging run cannot reach the test split.

In plain terms: **when a fracture is there the box lands on it about 45% of the time, and about
two thirds of the boxes drawn on those images are real.** A working detector and a weak one, but the first
thing in this project that localises at all. The two localisation numbers are not the same
measurement and are not presented as one (mAP averages precision over IoU thresholds, Grad-CAM's
0.029 is a mean IoU), but the gap between "finds half of them, in the right place" and "worse
than a fixed centre box" is not a measurement artefact.

**On healthy images too.** The table covers only X-rays with a fracture. `ml/src/detector_check.py`
runs the detector on all 608 test images at the same threshold, 0.364, the way the app runs it, and
counts a box as right when it overlaps an annotated one by at least half:

| | images | images with a box | boxes | boxes right |
|---|---|---|---|---|
| fractured | 106 | 67 | 85 | 59 (69%) |
| healthy | 502 | **38 (7.6%)** | 39 | 0 |
| all | 608 | 105 | 124 | **59 (48%)** |

The 69% differs a little from the 0.6541 above because Ultralytics' own evaluation prepares the images
in batches and reads precision off a smoothed curve. Raw counts: `reports/detector_all_test.json`. This
is one more read of the test split; no setting was chosen from it.

The detector's confidence is **not** calibrated, is not comparable to the classifier's
probability, and never affects the verdict. The page shows the box as an indication only.

## 8. Does the detector reduce doctor referrals?

Asked because referring half of all cases is the project's weakest practical number, and the
target discussed was about 70/30. Measured on **validation only**, out of fold: 5 grouped folds
inside val, with a small logistic combiner **and** the review band both refitted on four folds
and applied to the fifth. Identical images are kept in one fold, but neighbouring views of the same
body part are not.

| combination | referred | 95% CI | missed | precision |
|---|---|---|---|---|
| classifier only (today) | 45.4% | 41.5-49.2% | 6 / 109 | 0.683 |
| classifier + YOLO | 43.8% | 39.9-47.7% | 3 / 109 | 0.676 |
| mirrored average + YOLO | 44.2% | 40.4-48.1% | 4 / 109 | 0.689 |
| mirrored + larger + YOLO | 43.6% | 39.8-47.5% | 5 / 109 | 0.679 |
| mirrored average, no YOLO | 47.2% | 43.1-51.1% | 6 / 109 | 0.689 |

Those intervals overlap, which on its own proves nothing: the variants decide largely the same
images, so their errors move together. The paired bootstrap on identical resampled groups is
the number the conclusion rests on: **classifier + YOLO changes the referral share by −1.6
percentage points, 95% CI −4.2 to +1.1.** Every variant's interval includes zero.

**So adding the detector's score does not reduce referrals.** Its maximum box confidence is
AUC 0.8807 on validation against the classifier's 0.9102, so it is a real signal, but
largely the *same* signal. And even 0.8807 is optimistic, because the detector's epoch was
chosen on 120 of these same validation images.

What would reach 70/30 is relaxing the safety rule, with the same model:

| miss limit | band | referred | missed |
|---|---|---|---|
| 5% (shipped) | (0.02, 0.34) | 46.5% | 5 / 109 |
| 7.5% | (0.07, 0.34) | **27.1%** | **8 / 109** |
| 10% | (0.08, 0.34) | 24.6% | 10 / 109 |

Only the lower edge moves; `hi` stays at 0.34. The reason is visible in the distribution: the
slice from p = 0.02 to 0.07 holds **120 cases and only 3 fractures**, so moving `lo` to 0.07
decides all 120 as healthy: 19 points of coverage for 3 more missed fractures. Past that the
density jumps (15 cases and 2 fractures between 0.07 and 0.08), which is why the 10% limit buys
only 2.5 points more.

**Decision, 26 December: the 5% limit stays for now.** Whether a third more missed fractures is
acceptable is a safety judgement, not a technical one. It is revisited once a second classifier
has been trained.

## 9. External validation: not done

MURA access was requested and has not been granted. GRAZPEDWRI-DX (open, CC BY 4.0) is the
likely replacement and has **not been run yet**. Until this section has real
numbers in it, the generalisation of this model outside FracAtlas is unmeasured, and the
image-level split in section 2 means the in-dataset numbers cannot stand in for it.

## 10. Second classifier: not done

A second classifier is prepared for training in Colab, to be combined with the first. Whether
it reduces the referral share is the open question from section 8; a first check
measured a 41.0% referral share on validation for two models together, which is in-sample and
is not a result. Nothing is claimed until it has been run and scored out of fold.

## 11. Error analysis

57 errors on test at the tuned threshold: 31 missed fractures and 26 false alarms.

- **False alarms are concentrated in hands**: 20 of 26, against 4 "multiple" and 2 legs. Hands
  are the most common body part in the dataset and the most structurally busy: many small
  bones, many joint spaces, many overlapping cortices at the angles radiographs are taken from.
- **Missed fractures are spread across body parts**: 12 legs, 11 hands, 7 multiple, 1 shoulder.
  Only 2 of the 31 involve metal hardware, so this is not the model being confused by implants;
  it is simply failing on subtle fractures.
- The review band catches most of this. Of the 31 misses at the tuned threshold, only **2**
  survive as confident misses once the band is applied. The rest fall inside it and go to a
  doctor, which is the system working.

**What is weak, in one sentence:** recall. The tuned threshold misses 29% of fractures because
F1 prices a missed fracture and a false alarm equally, and the 0.5 column (84% recall, 57%
precision) is arguably the more defensible operating point. It ships as tuned, because changing
it after seeing test would be the leakage the split exists to prevent. The review band is the
answer actually deployed for this.

## 12. Limitations

1. **Image-level split** (section 2): roughly 1 in 4 test images probably has another view of the same
   body part in training, so 0.9215 is probably too good, by an amount not measured yet.
2. **No external validation** (section 9): generalisation outside FracAtlas is unmeasured.
3. **Half of all cases go to a doctor.** That is the honest capability of a 0.92-AUC model on
   targets covering under 1% of the image, not a bug, but it limits how useful the tool is.
4. **The band's safety guarantees are in-sample** (section 5): out of fold, precision reads
   0.676-0.689 against a 0.70 floor.
5. **The detector finds fewer than half of the fractures it is shown** (section 7).
6. **Nothing in the system knows what a bone looks like.** A grayscale photograph of anything
   gets a probability. The only guard is a colour check, which catches colour photographs and
   nothing else.
7. **One dataset, from three hospitals in one country.** Everything above is measured inside that.
8. **The percentages hold only where about 18% of X-rays show a fracture**, as in FracAtlas. The
   calibration, the "no fracture" result and the precision all shift with that share.
9. **The model may partly be recognising metal.** 70 of the 72 training X-rays with metal hardware are
   fractures, and so are all 10 in validation and all 17 in test, so this dataset cannot show how the
   model treats metal without a fracture.
10. **DICOM support is deliberately basic**: single-frame greyscale only.
11. **The test split was read more than once** in two phases (sections 5 and 7), with no choice
   made on it at any time.

## 13. Future work

Ordered by what would actually help:

1. **Retraining on the grouped split** ([RETRAIN.md](RETRAIN.md)), which puts a number on limitation 1,
   and then **an external test set**.
2. **More annotated boxes.** 653 training boxes is the thing limiting the detector; `yolo11n`
   is not.
3. **A recall-first operating point** chosen on validation against an explicit recall target
   rather than F1, so the shipped threshold matches what a clinical tool should prioritise.
4. **An ensemble**, if the second classifier earns it out of fold.
5. Listed in the README as roadmap and not built: bone segmentation, multi-view analysis,
   PACS/RIS integration, healing-progress monitoring.

## Appendix A: reproducing both models

Download FracAtlas first (`docs/DATASET.md`), then:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r ml/requirements.txt
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

.venv\Scripts\python ml/src/build_split.py --root data/raw/FracAtlas   # deterministic, seed 42
.venv\Scripts\python ml/src/train.py --epochs 12 --freeze-epochs 2 --size 320 --batch-size 8
.venv\Scripts\python ml/src/evaluate.py --checkpoint ml/models/best.pt
.venv\Scripts\python ml/src/eval_gradcam.py --checkpoint ml/models/best.pt
.venv\Scripts\python ml/src/calibrate.py --checkpoint ml/models/best.pt

.venv\Scripts\python ml/src/build_yolo_dataset.py --out data/yolo --verify
.venv\Scripts\python ml/src/train_yolo.py --epochs 100 --imgsz 640
.venv\Scripts\python ml/src/eval_yolo.py --run ml/models/yolo/yolo11n-640
.venv\Scripts\python ml/src/detector_check.py
.venv\Scripts\python ml/src/referral_study.py --features && .venv\Scripts\python ml/src/referral_study.py
```

Runs are logged to MLflow. `ml/notebooks/colab_train.ipynb` runs the same scripts on Colab with
a checkpoint to Drive every epoch, so an interrupted session resumes with `--resume`. The
metric scripts carry `--self-test` flags that check the maths on synthetic cases, so a broken
metric cannot be mistaken for a bad model.

## Appendix B: how the detector's dataset and input size were chosen

`ml/src/build_yolo_dataset.py` converts the COCO boxes to YOLO format reusing `data/splits`
exactly, hardlinking rather than copying the images so the 98 MB folder costs no extra disk.

**Background images are 10% of the fractured count, and that is a decision.** A detector learns
"not everything is a fracture" only from images with no box in them, but FracAtlas is 83%
healthy, so taking all of them would make the dataset five parts background to one part signal:
five times the CPU epoch for no extra box to learn from, and a pull towards predicting
nothing, which scores well on background and badly on mAP. 10% is Ultralytics' own guidance.
Train and val get background; **test does not**, so test mAP answers one question cleanly (when
a fracture is there, is it found and where), while how often the detector invents one is better
measured on all 502 healthy test images (section 7) than on the 10 a proportional share would have
included.

**Why 640 pixels.** Over all 924 boxes the median covers 0.40% of the image area and 84% cover
under 1%; the 10th percentile is 0.15%. A median box is about 6% of the image width, so at
640 px it is roughly 40 px across and the smallest are nearer 20. Image size is the single
parameter that matters most here, which is why the cheap way to save an hour (training smaller)
attacks exactly the thing that makes the problem hard.

**Measured cost on this laptop's CPU**, timed rather than estimated by separating a 1-epoch run
from a 3-epoch run: 120 s an epoch at 640 px against ~70 s at 480 (scaled, not measured), with
23 s of fixed startup. Inference after training is 36 ms an image. A checkpoint is written every
epoch and `--resume` continues from it, so a closed lid costs one epoch, not the run. On a
machine with an NVIDIA GPU the whole thing is minutes rather than hours.

The smoke run (`--smoke`) completes in 1.2 minutes and reaches mAP50 0.0006, which is nothing
and is meant to be: two epochs on 55 images proves the pipeline runs and proves nothing else.

## Appendix C: the Ultralytics licence

**Ultralytics is AGPL-3.0**, confirmed from the installed package metadata, and it reaches
further than most copyleft licences. Code that imports it and is distributed forms a combined
work that must itself be AGPL-3.0, and publishing `train_yolo.py` in a public repository is
distribution. AGPL section 13 adds the part MIT and Apache do not have: if people interact with
the software over a network, they must be offered its source, and an X-ray app served over HTTP
is exactly that case.

**Decided 26 December: ship ultralytics in the API image and license the whole project
AGPL-3.0.** The source is public anyway, so section 13 costs nothing in practice, and the
alternative (boxes that appear on the developer's machine and nowhere in the demo everyone
actually sees) was not worth the licence gymnastics.

The cost is worth stating rather than glossing: nobody can reuse this in something closed, and
some employers' policies steer clear of AGPL code, which matters for a repository whose purpose
is to be read by them. The option not taken was exporting the model to ONNX and serving it with
`onnxruntime` (MIT), which removes the library from the running application, though it is
genuinely unclear whether that settles the question entirely.

## Appendix D: screenshots that contain no X-ray

The repository commits no radiographs, so these are the page views that can be captured and
committed safely:

- the empty **New analysis** page before an upload (upload area, disclaimer, sidebar);
- the **History** list with the image thumbnails cropped out, showing verdicts, confidence bars
  and review badges;
- the `/docs` **OpenAPI** page, which is all schema and no image;
- a `/health` response as JSON;
- the **preliminary report** layout with the image panel cropped away.

Anything showing a radiograph (the result view, the Grad-CAM overlay, a drawn box, the intro
page) stays out of git and is captured for the demo video only.
