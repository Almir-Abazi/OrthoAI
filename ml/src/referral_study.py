"""Does adding the detector's score to the classifier send fewer cases to a doctor?"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))

from calibrate import band_stats, pick_review_band

CACHE = ROOT / "outputs" / "referral_features_val.csv"
N_FOLDS = 5
N_BOOT = 2000
BOOT_SEED = 7


def extract(checkpoint: Path, detector: Path, splits: Path, data_root: Path,
            imgsz: int, large: int, cache: Path = CACHE) -> None:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader

    from dataset import FracAtlasDataset
    from gradcam import load_classifier

    device = torch.device("cpu")
    model, size, _ = load_classifier(checkpoint, device)
    model.eval()
    print(f"classifier {checkpoint.name}, input {size}")

    rows = list(csv.DictReader((splits / "val.csv").open(newline="", encoding="utf-8")))
    print(f"validation split: {len(rows)} images")

    def logits_at(px: int, flip: bool) -> np.ndarray:
        ds = FracAtlasDataset(splits / "val.csv", data_root, px, train=False)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)
        out = []
        with torch.no_grad():
            for x, _ in loader:
                if flip:
                    x = torch.flip(x, dims=[3])
                out.append(model(x.to(device)).squeeze(1).cpu().numpy())
        return np.concatenate(out)

    print("  classifier, as shipped ...")
    base = logits_at(size, False)
    print("  classifier, mirrored ...")
    mirror = logits_at(size, True)
    print(f"  classifier, {large} px ...")
    larger = logits_at(large, False)

    print("  detector ...")
    from ultralytics import YOLO
    yolo = YOLO(str(detector))
    from image_io import to_rgb8

    best = []
    for i, row in enumerate(rows):
        with Image.open(data_root / row["path"]) as im:
            picture = to_rgb8(im)
        res = yolo.predict(picture, imgsz=imgsz, conf=0.001, device="cpu",
                           verbose=False)
        if not res:
            raise SystemExit(f"detector returned nothing for {row['path']}")
        conf = res[0].boxes.conf.tolist()
        best.append(max(conf) if conf else 0.0)
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(rows)}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "group_id", "fractured", "logit_base",
                    "logit_mirror", "logit_large", "yolo_max"])
        for row, b, m, l, y in zip(rows, base, mirror, larger, best):
            w.writerow([row["image_id"], row["group_id"], row["fractured"],
                        f"{b:.6f}", f"{m:.6f}", f"{l:.6f}", f"{y:.6f}"])
    print(f"written: {cache}")


def load_features(cache: Path = CACHE) -> dict:
    if not cache.exists():
        raise SystemExit(f"no cache at {cache}. Run with --features first.")
    rows = list(csv.DictReader(cache.open(newline="", encoding="utf-8")))
    return {
        "image_id": np.array([r["image_id"] for r in rows]),
        "group": np.array([r["group_id"] for r in rows]),
        "y": np.array([int(r["fractured"]) for r in rows]),
        "base": np.array([float(r["logit_base"]) for r in rows]),
        "mirror": np.array([float(r["logit_mirror"]) for r in rows]),
        "large": np.array([float(r["logit_large"]) for r in rows]),
        "yolo": np.array([float(r["yolo_max"]) for r in rows]),
    }


def feature_sets(f: dict) -> dict:
    avg2 = (f["base"] + f["mirror"]) / 2
    avg3 = (f["base"] + f["mirror"] + f["large"]) / 3
    return {
        "classifier only (today's pipeline)": np.column_stack([f["base"]]),
        "classifier + YOLO": np.column_stack([f["base"], f["yolo"]]),
        "mirrored average + YOLO": np.column_stack([avg2, f["yolo"]]),
        "mirrored and larger average + YOLO": np.column_stack([avg3, f["yolo"]]),
        "mirrored average, no YOLO": np.column_stack([avg2]),
    }


def grouped_folds(groups: np.ndarray, n_folds: int, seed: int = 0) -> list:
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    buckets = [[] for _ in range(n_folds)]
    sizes = [0] * n_folds
    for g in uniq:
        k = int(np.argmin(sizes))
        buckets[k].append(g)
        sizes[k] += int((groups == g).sum())
    return [np.isin(groups, b) for b in buckets]


def out_of_fold(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                max_missed: float, min_precision: float) -> dict:
    from sklearn.linear_model import LogisticRegression

    probs = np.full(len(y), np.nan)
    bands = []
    for test_mask in grouped_folds(groups, N_FOLDS, seed=1):
        train = ~test_mask
        if len(np.unique(y[train])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X[train], y[train])
        p_train = clf.predict_proba(X[train])[:, 1]
        band, feasible = pick_review_band(p_train, y[train],
                                          max_missed_fraction=max_missed,
                                          min_precision=min_precision)
        bands.append((band["lo"], band["hi"], feasible))
        probs[test_mask] = clf.predict_proba(X[test_mask])[:, 1]

    decided = np.zeros(len(y), bool)
    pred = np.zeros(len(y), int)
    for (lo, hi, _), test_mask in zip(bands, grouped_folds(groups, N_FOLDS, seed=1)):
        p = probs[test_mask]
        d = (p < lo) | (p > hi)
        idx = np.where(test_mask)[0]
        decided[idx] = d
        pred[idx] = (p > hi).astype(int)

    n_pos = int((y == 1).sum())
    fn = int(((pred == 0) & (y == 1) & decided).sum())
    fp = int(((pred == 1) & (y == 0) & decided).sum())
    tp = int(((pred == 1) & (y == 1) & decided).sum())
    return {
        "referred": float((~decided).mean()),
        "n_referred": int((~decided).sum()),
        "n": len(y),
        "missed": fn,
        "missed_fraction": fn / n_pos if n_pos else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "accuracy_on_decided": float((pred[decided] == y[decided]).mean()) if decided.any() else 0.0,
        "bands": bands,
        "decided": decided,
        "infeasible_folds": sum(1 for b in bands if not b[2]),
    }


def _resamples(groups: np.ndarray):
    uniq = np.unique(groups)
    index = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        yield np.concatenate([index[g] for g in pick])


def bootstrap_referral(decided: np.ndarray, groups: np.ndarray) -> tuple:
    shares = [float((~decided[rows]).mean()) for rows in _resamples(groups)]
    return (float(np.percentile(shares, 2.5)), float(np.percentile(shares, 97.5)))


def bootstrap_difference(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> tuple:
    diffs = [float((~b[rows]).mean() - (~a[rows]).mean()) for rows in _resamples(groups)]
    return (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)),
            float(np.mean(diffs)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", action="store_true", help="stage 1: recompute the cache")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "ml/models/best.pt")
    ap.add_argument("--detector", type=Path,
                    default=ROOT / "ml/models/yolo/yolo11n-640/weights/best.pt")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/raw/FracAtlas")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--cache", type=Path, default=CACHE, help="where --features keeps its scores")
    ap.add_argument("--large", type=int, default=384)
    ap.add_argument("--max-missed", type=float, default=0.05)
    ap.add_argument("--min-precision", type=float, default=0.70)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/referral_study.json")
    args = ap.parse_args()

    if args.features:
        extract(args.checkpoint, args.detector, args.splits, args.data_root,
                args.imgsz, args.large, args.cache)
        return 0

    f = load_features(args.cache)
    y, groups = f["y"], f["group"]
    print(f"validation: {len(y)} images, {int(y.sum())} fractured, "
          f"{len(np.unique(groups))} groups")
    print(f"safety rule: at most {args.max_missed:.1%} of fractures confidently "
          f"called healthy, at least {args.min_precision:.0%} precision\n")

    auc_y = _auc(f["yolo"], y)
    print(f"YOLO max confidence alone: AUC {auc_y:.4f} "
          f"(optimistic - its epoch was chosen on 120 of these images)")
    print(f"classifier logit alone:    AUC {_auc(f['base'], y):.4f}\n")

    report = {"n": len(y), "n_positive": int(y.sum()),
              "max_missed": args.max_missed, "min_precision": args.min_precision,
              "yolo_auc_val": round(auc_y, 4),
              "classifier_auc_val": round(_auc(f["base"], y), 4),
              "variants": {}, "miss_limits": {}}

    print(f"{'combination':<38}{'referred':>10}{'95% CI':>18}{'missed':>9}"
          f"{'precision':>11}")
    baseline = None
    results = {}
    for name, X in feature_sets(f).items():
        r = out_of_fold(X, y, groups, args.max_missed, args.min_precision)
        results[name] = r
        if baseline is None:
            baseline = r["decided"]
        lo, hi = bootstrap_referral(r["decided"], groups)
        flag = f"  [{r['infeasible_folds']} fold(s) gave up]" if r["infeasible_folds"] else ""
        print(f"{name:<38}{r['referred'] * 100:>9.1f}%"
              f"{f'{lo * 100:.1f}-{hi * 100:.1f}%':>18}"
              f"{r['missed']:>6} / {int(y.sum()):<3}{r['precision']:>10.3f}{flag}")
        report["variants"][name] = {
            "referred": round(r["referred"], 4),
            "referred_ci95": [round(lo, 4), round(hi, 4)],
            "missed": r["missed"],
            "missed_fraction": round(r["missed_fraction"], 4),
            "precision_on_confident_fractures": round(r["precision"], 4),
            "accuracy_on_decided": round(r["accuracy_on_decided"], 4),
            "infeasible_folds": r["infeasible_folds"],
            "fold_bands": [[b[0], b[1]] for b in r["bands"]],
        }

    print(f"\nchange against today's pipeline, paired on the same resampled groups:")
    print(f"{'combination':<38}{'change in referred':>20}{'95% CI':>22}")
    first = next(iter(results))
    for name, r in results.items():
        if name == first:
            continue
        lo, hi, mean = bootstrap_difference(baseline, r["decided"], groups)
        verdict = "" if lo < 0 < hi else "  <= excludes zero"
        print(f"{name:<38}{mean * 100:>+19.1f}pp"
              f"{f'{lo * 100:+.1f} to {hi * 100:+.1f}pp':>22}{verdict}")
        report["variants"][name]["change_vs_baseline_pp"] = round(mean * 100, 2)
        report["variants"][name]["change_ci95_pp"] = [round(lo * 100, 2), round(hi * 100, 2)]

    print(f"\nprice of relaxing the rule (today's classifier, band fitted on all "
          f"of val as it is today):")
    print(f"{'miss limit':<38}{'referred':>10}{'missed':>16}{'precision':>11}")
    p_base = 1.0 / (1.0 + np.exp(-f["base"]))
    from calibrate import fit_platt
    try:
        a, b = fit_platt(f["base"], y)
        p_base = 1.0 / (1.0 + np.exp(-(a * f["base"] + b)))
    except Exception:
        pass
    for limit in (0.05, 0.075, 0.10):
        band, feasible = pick_review_band(p_base, y, max_missed_fraction=limit,
                                          min_precision=args.min_precision)
        s = band_stats(p_base, y, band["lo"], band["hi"])
        print(f"{f'at most {limit:.1%} missed':<38}"
              f"{(1 - s['coverage']) * 100:>9.1f}%"
              f"{s['false_negatives_decided']:>13} / {s['n_positives']:<3}"
              f"{s['precision_decided']:>10.3f}"
              f"{'' if feasible else '  [infeasible]'}")
        report["miss_limits"][f"{limit}"] = {
            "band": [band["lo"], band["hi"]],
            "referred": round(1 - s["coverage"], 4),
            "missed": s["false_negatives_decided"],
            "precision_on_confident_fractures": s["precision_decided"],
            "feasible": feasible,
        }

    print("\nwhat the low end of the band is holding:")
    print(f"{'calibrated probability':<38}{'cases':>8}{'fractured':>12}")
    slices = [(0.02, 0.07), (0.07, 0.08), (0.08, 0.34)]
    report["low_end"] = []
    for a0, b0 in slices:
        m = (p_base >= a0) & (p_base < b0)
        n, pos = int(m.sum()), int(y[m].sum())
        print(f"{f'{a0:.2f} to {b0:.2f}':<38}{n:>8}{pos:>8} ({pos / n * 100 if n else 0:>4.1f}%)")
        report["low_end"].append({"from": a0, "to": b0, "cases": n, "fractured": pos})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {args.out.relative_to(ROOT)}")
    return 0


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    uniq, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    for i, c in enumerate(counts):
        if c > 1:
            ranks[inv == i] = ranks[inv == i].mean()
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


if __name__ == "__main__":
    raise SystemExit(main())
