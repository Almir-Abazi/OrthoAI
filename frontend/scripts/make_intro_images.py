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
from gradcam import GradCAM, colorize, load_classifier, overlay

OUT = ROOT / "frontend" / "src" / "assets" / "intro"
IMAGES = ROOT / "data" / "raw" / "FracAtlas"
DETECTOR_DONE = ROOT / "ml" / "models" / "yolo" / "yolo11n-640" / "summary.json"

HERO = "IMG0002363.jpg"
HERO_CROP = (0.26, 0.0, 0.88, 0.8)
HERO_BACKGROUND = 22
HERO_INK = (24, 17, 14)
HERO_BLUR = 0.04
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


def save_layer(rgb: np.ndarray, alpha: np.ndarray, name: str, max_side: int) -> None:
    a = (alpha.clip(0, 1) * 255).round().astype(np.uint8)
    image = Image.fromarray(np.dstack([rgb.astype(np.uint8), a]), "RGBA")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    path = OUT / name
    image.save(path, quality=85, alpha_quality=85, method=6)
    print(f"{path.relative_to(ROOT)}  {image.width}x{image.height}  {path.stat().st_size // 1024} KB")


def soften(cam: np.ndarray, sigma: float) -> np.ndarray:
    at = np.arange(cam.shape[0]) / cam.shape[0]
    kernel = np.exp(-0.5 * ((at[:, None] - at[None]) / sigma) ** 2)
    kernel /= kernel.sum(1, keepdims=True)
    cam = kernel @ cam @ kernel.T
    return cam / cam.max()


def heat_of(xray: Image.Image, model: torch.nn.Module, size: int, blur: float = 0) -> tuple[np.ndarray, float]:
    with GradCAM(model) as gradcam:
        cam, score = gradcam(build_transforms(size)(xray).unsqueeze(0))
    if blur:
        cam = soften(cam, blur)
    cam = Image.fromarray(cam.astype(np.float32)).resize(xray.size, Image.Resampling.BICUBIC)
    return np.asarray(cam).clip(0, 1), score


def save_hero(model: torch.nn.Module, size: int, labels: Path | None) -> None:
    xray = open_test_image(HERO)
    w, h = xray.size
    left, top, right, bottom = HERO_CROP
    pixels = (int(left * w), int(top * h), int(right * w), int(bottom * h))

    grey = np.asarray(xray.crop(pixels).convert("L"), dtype=np.float32)
    density = ((grey - HERO_BACKGROUND) / (255 - HERO_BACKGROUND)).clip(0, 1)
    fade = np.linspace(0, 1 / 0.14, density.shape[0]).clip(0, 1)
    fade = (fade * fade * (3 - 2 * fade))[:, None]
    save_layer(np.full((*grey.shape, 3), HERO_INK), 0.9 * density * fade, "hero-hand.webp", 1400)

    cam, score = heat_of(xray, model, size, blur=HERO_BLUR)
    cam = cam[pixels[1]:pixels[3], pixels[0]:pixels[2]]
    save_layer(colorize(cam), 0.5 * ((cam - 0.15) / 0.85).clip(0, 1) ** 1.5, "hero-heat.webp", 500)
    print(f"{HERO}: raw model score {score:.4f}")

    boxes = []
    if labels:
        if labels.stem != Path(HERO).stem:
            raise SystemExit(f"{labels}: the hand is {HERO}")
        for b in read_boxes(labels):
            box = {"x0": (b["x0"] - left) / (right - left), "x1": (b["x1"] - left) / (right - left),
                   "y0": (b["y0"] - top) / (bottom - top), "y1": (b["y1"] - top) / (bottom - top)}
            if min(box.values()) < 0 or max(box.values()) > 1:
                raise SystemExit(f"{labels}: a predicted box leaves the crop, change HERO_CROP")
            boxes.append({**box, "confidence": b["confidence"]})
    data = {"image_id": HERO, "ratio": grey.shape[1] / grey.shape[0], "boxes": boxes}
    (OUT / "hero.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{HERO}: {len(boxes)} predicted box(es)")


def read_boxes(labels: Path) -> list[dict]:
    if not DETECTOR_DONE.exists():
        raise SystemExit(f"{DETECTOR_DONE.relative_to(ROOT)} is missing: the detector is not finished")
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
    return boxes


def save_detection(labels: Path) -> None:
    boxes = read_boxes(labels)
    xray = open_test_image(f"{labels.stem}.jpg")
    save(xray, "detection.jpg")
    data = {"image_id": f"{labels.stem}.jpg", "ratio": xray.width / xray.height, "boxes": boxes}
    (OUT / "detection.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{len(boxes)} predicted box(es) saved")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "ml" / "models" / "best.pt")
    ap.add_argument("--detection", type=Path, help="YOLO prediction file with confidences")
    ap.add_argument("--hero-detection", type=Path, help=f"the same, for {HERO}")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model, size, _ = load_classifier(args.checkpoint, torch.device("cpu"))

    save_hero(model, size, args.hero_detection)

    xray = open_test_image(EXAMPLE)
    cam, score = heat_of(xray, model, size)
    save(xray, "xray.jpg")
    save(overlay(xray, cam), "heatmap.jpg")
    print(f"{EXAMPLE}: raw model score {score:.4f}")

    if args.detection:
        save_detection(args.detection)


if __name__ == "__main__":
    main()
