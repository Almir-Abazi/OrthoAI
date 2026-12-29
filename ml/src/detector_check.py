"""Run the detector on every test X-ray, healthy ones included, at the published threshold."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import load_boxes
from image_io import to_rgb8


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def count_right(predicted: list, truth: list, threshold: float = 0.5) -> int:
    left = list(truth)
    right = 0
    for box in predicted:
        best = max(left, key=lambda t: iou(box, t), default=None)
        if best is not None and iou(box, best) >= threshold:
            left.remove(best)
            right += 1
    return right


def self_test() -> None:
    a, b = (0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.7, 0.7)
    assert abs(iou(a, a) - 1) < 1e-9 and iou(a, b) == 0
    assert abs(iou((0, 0, 2, 1), (1, 0, 3, 1)) - 1 / 3) < 1e-9
    assert count_right([a, a], [a]) == 1
    assert count_right([a, b], [b, a]) == 2
    assert count_right([a], []) == 0
    print("detector_check self-test passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=ROOT / "ml/models/yolo/yolo11n-640/weights/best.pt")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/raw/FracAtlas")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--conf", type=float, default=0.364, help="chosen on validation by eval_yolo.py")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/detector_all_test.json")
    ap.add_argument("--self-test", action="store_true", help="check the box matching and stop")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0

    from PIL import Image
    from ultralytics import YOLO

    with (args.splits / "test.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    annotations = load_boxes(args.data_root)
    model = YOLO(str(args.weights))

    groups = {name: {"images": 0, "images_with_a_box": 0, "boxes": 0, "boxes_right": 0, "marked_fractures": 0}
              for name in ("fractured", "healthy")}
    started = time.perf_counter()
    for i, row in enumerate(rows, 1):
        with Image.open(args.data_root / row["path"]) as im:
            image = to_rgb8(im)
        result = model.predict(image, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)[0]
        predicted = [tuple(b) for _, b in sorted(zip(result.boxes.conf.tolist(), result.boxes.xyxyn.tolist()),
                                                 reverse=True)]
        truth = []
        for a in annotations.get(row["image_id"], []):
            x, y, w, h = a["bbox"]
            truth.append((x / a["image_w"], y / a["image_h"], (x + w) / a["image_w"], (y + h) / a["image_h"]))
        g = groups["fractured" if row["fractured"] == "1" else "healthy"]
        g["images"] += 1
        g["images_with_a_box"] += bool(predicted)
        g["boxes"] += len(predicted)
        g["boxes_right"] += count_right(predicted, truth)
        g["marked_fractures"] += len(truth)
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}  {time.perf_counter() - started:.0f} s", flush=True)

    boxes = sum(g["boxes"] for g in groups.values())
    right = sum(g["boxes_right"] for g in groups.values())
    report = {
        "weights": args.weights.resolve().relative_to(ROOT).as_posix(),
        "conf": args.conf,
        "iou_for_a_right_box": 0.5,
        **groups,
        "all": {"images": len(rows), "boxes": boxes, "boxes_right": right,
                "share_right": round(right / max(1, boxes), 4)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
