"""Score the trained YOLO detector, choosing the operating point on val only."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

def curves(metrics):
    box = metrics.box
    def flat(curve):
        arr = np.asarray(curve, dtype=np.float64)
        return arr.mean(axis=0) if arr.ndim == 2 else arr
    return (np.asarray(box.px, dtype=np.float64),
            flat(box.p_curve), flat(box.r_curve), flat(box.f1_curve))


def at_conf(conf: float, axis, p, r, f1) -> dict:
    i = int(np.argmin(np.abs(axis - conf)))
    return {"conf": round(float(axis[i]), 3), "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4), "f1": round(float(f1[i]), 4)}


def run_val(model, split: str, imgsz: int, data: Path, out: Path):
    return model.val(data=str(data), split=split, imgsz=imgsz, conf=0.001,
                     device="cpu", plots=False, verbose=False,
                     project=str(out.parent), name=f"{out.name}-{split}", exist_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=ROOT / "ml/models/yolo/yolo11n-640")
    ap.add_argument("--data", type=Path, default=ROOT / "data/yolo/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/yolo_test.json")
    ap.add_argument("--allow-unfinished", action="store_true",
                    help="score a run that has not written summary.json")
    ap.add_argument("--no-test", action="store_true",
                    help="choose the threshold on val and stop; use this when checking that "
                         "the script runs, so a debugging run never touches the test split")
    ap.add_argument("--intro-limit", type=int, default=0,
                    help="only look at this many intro candidates (for a quick check)")
    ap.add_argument("--intro", action="store_true",
                    help="also list test hand images, no hardware, where the detector "
                         "hits the annotated box and the classifier is confident")
    args = ap.parse_args()

    args.run, args.data, args.out = args.run.resolve(), args.data.resolve(), args.out.resolve()
    weights = args.run / "weights" / "best.pt"
    if not weights.exists():
        print(f"no weights at {weights}")
        return 1
    if not (args.run / "summary.json").exists() and not args.allow_unfinished:
        print(f"{args.run.name} has not written summary.json, so it is still training. "
              "Pass --allow-unfinished to score it anyway.")
        return 1

    from ultralytics import YOLO
    model = YOLO(str(weights))
    scratch = ROOT / "outputs" / "yolo_eval"

    print("-- validation: choosing the confidence threshold --")
    vm = run_val(model, "val", args.imgsz, args.data, scratch / "val")
    vaxis, vp, vr, vf1 = curves(vm)
    best = int(np.argmax(vf1))
    conf = float(vaxis[best])
    print(f"   best F1 on val {vf1[best]:.4f} at conf {conf:.3f} "
          f"(P {vp[best]:.4f}, R {vr[best]:.4f})")
    print(f"   val mAP50 {vm.box.map50:.4f}  mAP50-95 {vm.box.map:.4f}")

    if args.no_test:
        print("\n-- test skipped (--no-test) --")
        if args.intro:
            intro(model, args, conf)
        return 0

    print("\n-- test: one pass, nothing tuned on it --")
    tm = run_val(model, "test", args.imgsz, args.data, scratch / "test")
    taxis, tp, tr, tf1 = curves(tm)
    point = at_conf(conf, taxis, tp, tr, tf1)
    print(f"   mAP50     {tm.box.map50:.4f}")
    print(f"   mAP50-95  {tm.box.map:.4f}")
    print(f"   at the val-chosen conf {point['conf']:.3f}: "
          f"precision {point['precision']:.4f}, recall {point['recall']:.4f}, "
          f"F1 {point['f1']:.4f}")
    tbest = int(np.argmax(tf1))
    print(f"   (for reference, best F1 on test itself would be {tf1[tbest]:.4f} "
          f"at conf {taxis[tbest]:.3f} - not used)")

    report = {
        "weights": str(weights.relative_to(ROOT)).replace("\\", "/"),
        "imgsz": args.imgsz,
        "conf_chosen_on": "val, by best F1",
        "conf": round(conf, 3),
        "val": {"map50": round(float(vm.box.map50), 4),
                "map50_95": round(float(vm.box.map), 4),
                "at_conf": at_conf(conf, vaxis, vp, vr, vf1)},
        "test": {"map50": round(float(tm.box.map50), 4),
                 "map50_95": round(float(tm.box.map), 4),
                 "at_conf": point,
                 "best_f1_on_test_not_used": {
                     "conf": round(float(taxis[tbest]), 3),
                     "f1": round(float(tf1[tbest]), 4)}},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {args.out}")

    if args.intro:
        intro(model, args, conf)
    return 0


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def intro(model, args, conf: float) -> None:
    import pandas as pd
    from PIL import Image

    print("\n-- intro candidates: test hand images without hardware --")
    split = pd.read_csv(ROOT / "data/splits/test.csv")
    cand = split[(split.body_part == "hand") & (split.hardware == 0)
                 & (split.fractured == 1)]
    print(f"   {len(cand)} candidates in the test split")
    if cand.empty:
        return
    if args.intro_limit:
        cand = cand.head(args.intro_limit)

    img_dir = ROOT / "data/yolo/images/test"
    lbl_dir = ROOT / "data/yolo/labels/test"

    os.environ.setdefault("MODEL_PATH", str(ROOT / "ml/models/best.pt"))
    os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
    sys.path.insert(0, str(ROOT / "backend"))
    from app.inference import service
    if not service.ready:
        service.load()
    from image_io import to_rgb8

    def probability(path: Path) -> float:
        with Image.open(path) as im:
            return float(service.analyze(to_rgb8(im))["probability"])

    rows = []
    for name in cand.image_id:
        img = img_dir / name
        lbl = lbl_dir / Path(name).with_suffix(".txt").name
        if not img.exists() or not lbl.exists():
            continue
        with Image.open(img) as im:
            w, h = im.size
        truth = []
        for line in lbl.read_text().strip().splitlines():
            _, cx, cy, bw, bh = (float(v) for v in line.split())
            truth.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        res = model.predict(str(img), imgsz=args.imgsz, conf=conf, device="cpu",
                            verbose=False)[0]
        boxes = [(tuple(float(v) for v in b), float(c))
                 for b, c in zip(res.boxes.xyxyn.tolist(), res.boxes.conf.tolist())]
        if not boxes:
            rows.append((name, 0.0, 0.0, probability(img), w, h, 0))
            continue
        best_iou = max(iou(b, t) for b, _ in boxes for t in truth)
        rows.append((name, max(c for _, c in boxes), best_iou, probability(img),
                     w, h, len(boxes)))

    rows.sort(key=lambda r: (r[2] > 0.1, r[3], r[2]), reverse=True)
    print(f"   {'image':<18}{'det conf':>9}{'IoU':>7}{'classifier p':>14}"
          f"{'boxes':>7}  size")
    for name, dconf, i, prob, w, h, n in rows:
        mark = "  <= usable" if (i > 0.1 and prob > 0.5) else ""
        print(f"   {name:<18}{dconf:>9.3f}{i:>7.3f}{prob:>14.4f}{n:>7}  {w}x{h}{mark}")


if __name__ == "__main__":
    raise SystemExit(main())
