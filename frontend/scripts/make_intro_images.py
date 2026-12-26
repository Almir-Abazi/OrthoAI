"""Create the example pictures of the intro page from the local FracAtlas copy."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from dataset import build_transforms
from gradcam import GradCAM, load_classifier, overlay

OUT = ROOT / "frontend" / "src" / "assets" / "intro"
IMAGES = ROOT / "data" / "raw" / "FracAtlas"

HERO = "IMG0002363.jpg"
HERO_CROP = (0.26, 0.0, 0.88, 0.8)
EXAMPLE = "IMG0002472.jpg"


def open_test_image(image_id: str) -> Image.Image:
    with (ROOT / "data" / "splits" / "test.csv").open(newline="", encoding="utf-8") as f:
        rows = {r["image_id"]: r for r in csv.DictReader(f)}
    if image_id not in rows:
        raise SystemExit(f"{image_id} is not in the test split")
    return Image.open(IMAGES / rows[image_id]["path"]).convert("RGB")


def save(image: Image.Image, name: str, max_side: int = 1400) -> None:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    path = OUT / name
    image.save(path, quality=88, optimize=True)
    print(f"{path.relative_to(ROOT)}  {image.width}x{image.height}  {path.stat().st_size // 1024} KB")


def save_detection(labels: Path) -> None:
    boxes = []
    for line in labels.read_text(encoding="utf-8").splitlines():
        values = [float(v) for v in line.split()]
        if len(values) != 6:
            raise SystemExit(f"{labels}: expected 'class x y w h confidence', got {len(values)} values")
        _, cx, cy, w, h, confidence = values
        boxes.append({"x0": cx - w / 2, "y0": cy - h / 2, "x1": cx + w / 2, "y1": cy + h / 2,
                      "confidence": confidence})
    if not boxes:
        raise SystemExit(f"{labels}: no box in this prediction")

    xray = open_test_image(f"{labels.stem}.jpg")
    save(xray, "detection.jpg")
    data = {"image_id": f"{labels.stem}.jpg", "ratio": xray.width / xray.height, "boxes": boxes}
    (OUT / "detection.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{len(boxes)} predicted box(es) saved")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "ml" / "models" / "best.pt")
    ap.add_argument("--detection", type=Path, help="YOLO prediction file with confidences")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    hero = open_test_image(HERO)
    w, h = hero.size
    left, top, right, bottom = HERO_CROP
    save(hero.crop((int(left * w), int(top * h), int(right * w), int(bottom * h))), "hero.jpg")

    xray = open_test_image(EXAMPLE)
    model, size, _ = load_classifier(args.checkpoint, torch.device("cpu"))
    with GradCAM(model) as gradcam:
        cam, score = gradcam(build_transforms(size)(xray).unsqueeze(0))
    cam = np.asarray(Image.fromarray(cam.astype(np.float32)).resize(xray.size, Image.Resampling.BICUBIC))
    save(xray, "xray.jpg")
    save(overlay(xray, cam.clip(0, 1)), "heatmap.jpg")
    print(f"{EXAMPLE}: raw model score {score:.4f}")

    if args.detection:
        save_detection(args.detection)


if __name__ == "__main__":
    main()
