"""Decide whether a second classifier replaces the current one. Validation only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))

from referral_study import _auc, _resamples, out_of_fold

MAX_MISSED = 0.05
MIN_PRECISION = 0.70
TAIL = 100 * 0.05 / 2 / 2


def val_logits(checkpoint: Path, splits: Path, data_root: Path):
    import torch
    from torch.utils.data import DataLoader

    from dataset import FracAtlasDataset
    from gradcam import load_classifier

    model, size, _ = load_classifier(checkpoint, torch.device("cpu"))
    model.eval()
    ds = FracAtlasDataset(splits / "val.csv", data_root, size, train=False)
    out = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=16, shuffle=False, num_workers=2):
            out.append(model(x).squeeze(1).numpy())
    y = np.array([int(r["fractured"]) for r in ds.rows])
    groups = np.array([r["group_id"] for r in ds.rows])
    print(f"{checkpoint}: {size} px, {len(y)} validation images")
    return np.concatenate(out), y, groups


def judge(current: dict, candidate: dict, groups: np.ndarray) -> dict:
    a, b = current["decided"], candidate["decided"]
    diffs = [float((~b[r]).mean() - (~a[r]).mean()) for r in _resamples(groups)]
    lo, hi = np.percentile(diffs, [TAIL, 100 - TAIL])
    checks = {
        "fewer_referrals_interval_below_zero": bool(hi < 0),
        "no_more_missed_fractures_than_current": candidate["missed"] <= current["missed"],
        "band_found_in_every_fold": candidate["infeasible_folds"] == 0,
    }
    return {"change_pp": round(100 * (candidate["referred"] - current["referred"]), 2),
            "interval_pp": [round(100 * lo, 2), round(100 * hi, 2)],
            "checks": checks, "accepted": all(checks.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--current", type=Path, default=ROOT / "ml/models/best.pt")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/raw/FracAtlas")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/second_classifier.json")
    args = ap.parse_args()

    old, y, groups = val_logits(args.current, args.splits, args.data_root)
    new, _, _ = val_logits(args.new, args.splits, args.data_root)
    logits = {"current": old, "new": new, "both": (old + new) / 2}

    results = {k: out_of_fold(v[:, None], y, groups, MAX_MISSED, MIN_PRECISION)
               for k, v in logits.items()}
    report = {}
    print(f"\n{'':<9}{'AUC':>7}{'to review':>11}{'missed':>10}{'precision':>11}")
    for name, r in results.items():
        report[name] = {"auc": round(_auc(logits[name], y), 4),
                        "referred": round(r["referred"], 4), "missed": r["missed"],
                        "precision": round(r["precision"], 4)}
        print(f"{name:<9}{report[name]['auc']:>7.4f}{r['referred']:>11.1%}"
              f"{r['missed']:>6}/{int(y.sum())}{r['precision']:>11.3f}")
        if name != "current":
            report[name].update(judge(results["current"], r, groups))

    print()
    for name in ("new", "both"):
        j = report[name]
        print(f"{name}: {j['change_pp']:+.1f} points, interval {j['interval_pp'][0]:+.1f} to "
              f"{j['interval_pp'][1]:+.1f} -> {'ACCEPTED' if j['accepted'] else 'rejected'}")
        for check, ok in j["checks"].items():
            print(f"    {'yes' if ok else 'NO ':<4}{check.replace('_', ' ')}")
    choice = next((n for n in ("new", "both") if report[n]["accepted"]), "current")
    report["choice"] = choice
    print(f"\nchoice: {choice}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
