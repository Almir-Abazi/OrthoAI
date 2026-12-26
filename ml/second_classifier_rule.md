# When the second classifier may replace the current one

Written on 26 Dec 2026, before the second classifier was trained. It is not changed after a result exists.

Goal: fewer X-rays sent to a doctor, without missing more fractures.

**Candidates.** The new model alone, and the mean of the two models' logits. Nothing else is tried.

**Data.** Validation only (617 images, 109 fractured). The test split stays closed.

**Method.** The review band is fitted with the limits used today: at most 5% of the fractures called
healthy, at least 70% of the fracture calls right. It is fitted on four grouped folds and measured on the
fifth. The change in referrals is compared on the same 2000 resampled groups.

**A candidate is accepted only if all three hold:**

1. It sends fewer cases to review, and the whole paired interval of the change is below zero. Two
   candidates have two chances to be lucky, so the interval is 97.5% for each instead of 95%.
2. It misses no more fractures than the current model on the same folds.
3. A band that meets both limits exists in every fold.

If both candidates pass, the new model alone is used: one model is simpler, and its heatmap belongs to its
answer. If none passes, the current model stays and the result is reported anyway.

**After acceptance.** Calibration and band are fitted once on all of validation. Then the test split is read
once, for the accepted choice only, and the numbers are reported whatever they are.

**Known limits.** The best epoch of each model was chosen on this same validation split, so validation
numbers are a little optimistic. With 617 images, only a drop of roughly 4 points or more can pass.

```
python ml/src/compare_classifiers.py --new ml/models/cls448/best.pt
```

Current model, measured this way before training: 45.4% to review, 6 of 109 fractures missed, precision 0.683.

## The optional YOLO11s

It replaces YOLO11n only if its mAP50 on the full validation set (120 images) is higher and a paired 95%
interval over resampled images is above zero. The test split has already been read for YOLO11n, so a new
test number is reported next to the old one, not used to choose.
