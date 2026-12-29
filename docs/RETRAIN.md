# Retraining on the grouped split

`data/splits_grouped/` keeps X-rays with consecutive numbers and the same body part in one split, so
two views of one injury cannot sit on both sides (why: [REPORT.md](REPORT.md), section 2). It has
2,823 training, 622 validation and 638 test images. **No published number comes from it yet.** The
published models must not be scored on it: they were trained on 444 of its 638 test images.

Run everything from the repository root. Every result goes to a new folder, so the published models
and `reports/*.json` stay as they are. On the CPU used before, step 2 takes about 5 hours.

## 1. Prepare

```powershell
.venv\Scripts\python ml/src/build_split.py --group-neighbours --seed 42 --out data/splits_grouped
.venv\Scripts\python ml/src/build_yolo_dataset.py --splits data/splits_grouped --out data/yolo_grouped --verify
```

## 2. Train

```powershell
.venv\Scripts\python ml/src/train.py --splits data/splits_grouped --out ml/models/grouped --seed 42 --epochs 12 --freeze-epochs 2 --size 320 --batch-size 8 --run-name grouped --note "grouped split, seed 42"
```

```powershell
.venv\Scripts\python ml/src/train_yolo.py --data data/yolo_grouped/data.yaml --epochs 100 --imgsz 640 --name yolo11n-640-grouped
```

If one is interrupted, run the same command again with `--resume`.

## 3. Test

```powershell
.venv\Scripts\python ml/src/evaluate.py --checkpoint ml/models/grouped/best.pt --splits data/splits_grouped --out reports/grouped
.venv\Scripts\python ml/src/calibrate.py --checkpoint ml/models/grouped/best.pt --splits data/splits_grouped --out reports/grouped
.venv\Scripts\python ml/src/eval_gradcam.py --checkpoint ml/models/grouped/best.pt --splits data/splits_grouped --out reports/grouped
.venv\Scripts\python ml/src/eval_yolo.py --run ml/models/yolo/yolo11n-640-grouped --data data/yolo_grouped/data.yaml --out reports/grouped/yolo_test.json
```

`eval_yolo.py` picks a new confidence threshold on validation. Put it in place of `0.364` here:

```powershell
.venv\Scripts\python ml/src/detector_check.py --weights ml/models/yolo/yolo11n-640-grouped/weights/best.pt --splits data/splits_grouped --out reports/grouped/detector_all_test.json --conf 0.364
```

Then the referral study, in two steps:

```powershell
.venv\Scripts\python ml/src/referral_study.py --features --checkpoint ml/models/grouped/best.pt --detector ml/models/yolo/yolo11n-640-grouped/weights/best.pt --splits data/splits_grouped --cache outputs/referral_features_grouped.csv
.venv\Scripts\python ml/src/referral_study.py --cache outputs/referral_features_grouped.csv --out reports/grouped/referral_study.json
```

## 4. What to update afterwards

- [ ] **Models in the app.** Keep a copy of the old ones, then replace `ml/models/best.pt`,
      `ml/models/calibration.json` and the detector run. The review thresholds come from the new
      `calibration.json`.
- [ ] **Detector threshold.** `DETECTOR_CONF` in `.env`, `.env.example`, `docker-compose.yml` and
      `backend/app/config.py`, and the default in `ml/src/detector_check.py`.
- [ ] **`reports/`.** Replace the published JSON files with the ones from `reports/grouped/`.
- [ ] **`README.md` and `docs/REPORT.md`.** Every number, the split description and limitation 1.
- [ ] **`docs/DATASET.md`.** The split table.
- [ ] **Home page.** The numbers typed into `TEST` and `YOLO` at the top of
      `frontend/src/pages/IntroPage.vue`.
- [ ] **Demo images.** Most are not in the new test split, so choose new ones in `docs/DEMO.md` and in
      `frontend/scripts/make_intro_images.py`, then create the home page pictures again.
- [ ] **Release.** A new zip with the new models, its checksum and the link in the README.
