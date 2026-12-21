from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
import metrics as M
from dataset import FracAtlasDataset
from train import build_model, evaluate


def confusion_text(m: dict) -> str:
    return (
        "                 predicted\n"
        "               no-fx    fx\n"
        f"actual no-fx   {m['tn']:>5} {m['fp']:>5}\n"
        f"actual fx      {m['fn']:>5} {m['tp']:>5}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="ml/models/best.pt", type=Path)
    ap.add_argument("--data-root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--splits", default="data/splits", type=Path)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=Path("reports"), type=Path)
    args = ap.parse_args()

    if not args.checkpoint.exists():
        print(f"Checkpoint not found: {args.checkpoint}. Train first (ml/src/train.py).")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    size = ck.get("args", {}).get("size", 384)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    print(f"loaded {args.checkpoint} (epoch {ck.get('epoch')}, input {size})")

    criterion = nn.BCEWithLogitsLoss()
    results = {}
    scores_by_split = {}
    for split in ("val", "test"):
        ds = FracAtlasDataset(args.splits / f"{split}.csv", args.data_root, size,
                              train=False, limit=args.limit)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
        m, y_true, scores = evaluate(model, loader, device, criterion)
        results[split] = m
        scores_by_split[split] = (ds.rows, y_true, scores)
        print(f"{split}: n={len(y_true)} auc={m['auc']:.4f} f1@0.5={m['f1']:.4f}")

    _, y_val, s_val = scores_by_split["val"]
    thr, val_at_thr = M.best_threshold(y_val, s_val, metric="f1")
    rows_test, y_test, s_test = scores_by_split["test"]
    test_at_thr = M.compute(y_test, s_test, thr)

    print(f"\nthreshold tuned on val: {thr:.3f} (val F1 {val_at_thr['f1']:.4f})")
    print("\n--- TEST (threshold from val) ---")
    for k in ("accuracy", "precision", "recall", "specificity", "f1", "auc", "balanced_accuracy"):
        print(f"  {k:<18} {test_at_thr[k]:.4f}")
    print()
    print(confusion_text(test_at_thr))

    errors = []
    for row, t, s in zip(rows_test, y_test, s_test):
        pred = 1 if s >= thr else 0
        if pred != t:
            errors.append({
                "image_id": row["image_id"],
                "body_part": row["body_part"],
                "view": row["view"],
                "hardware": row["hardware"],
                "n_boxes": row["n_boxes"],
                "true": t,
                "score": round(s, 4),
                "kind": "false_negative" if t == 1 else "false_positive",
            })
    fn = [e for e in errors if e["kind"] == "false_negative"]
    fp = [e for e in errors if e["kind"] == "false_positive"]
    print(f"\n--- ERROR ANALYSIS ({len(errors)} errors: {len(fn)} FN, {len(fp)} FP) ---")
    print(f"  FN by body part: {dict(Counter(e['body_part'] for e in fn))}")
    print(f"  FP by body part: {dict(Counter(e['body_part'] for e in fp))}")
    base = Counter(r["body_part"] for r in rows_test)
    print(f"  test set by body part: {dict(base)}")
    print(f"  FN with metal hardware: {sum(1 for e in fn if e['hardware'] == '1')}"
          f" / FP with hardware: {sum(1 for e in fp if e['hardware'] == '1')}")
    if fn:
        worst = sorted(fn, key=lambda e: e["score"])[:5]
        print(f"  most confident misses (fractures scored lowest): "
              f"{[(e['image_id'], e['score']) for e in worst]}")

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(args.checkpoint),
        "threshold_from_val": thr,
        "val": results["val"],
        "test_at_0.5": results["test"],
        "test_at_tuned_threshold": test_at_thr,
        "n_errors": len(errors),
        "errors": errors,
    }
    out_file = args.out / "test_metrics.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
