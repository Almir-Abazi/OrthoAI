import csv
import json
from pathlib import Path

BODY_PARTS = ("hand", "leg", "hip", "shoulder", "mixed")
VIEWS = ("frontal", "lateral", "oblique")


def load_labels(root: Path) -> list[dict]:
    csv_path = root / "dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found - see docs/DATASET.md")

    records = []
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            image_id = (row.get("image_id") or "").strip()
            if not image_id:
                continue
            fractured = int((row.get("fractured") or "0").strip() or 0)

            preferred = "Fractured" if fractured else "Non_fractured"
            path = Path("images") / preferred / image_id
            if not (root / path).exists():
                other = "Non_fractured" if fractured else "Fractured"
                alt = Path("images") / other / image_id
                if (root / alt).exists():
                    path = alt
                else:
                    continue

            parts = [p for p in BODY_PARTS if (row.get(p) or "0").strip() == "1"]
            views = [v for v in VIEWS if (row.get(v) or "0").strip() == "1"]

            records.append(
                {
                    "image_id": image_id,
                    "path": path.as_posix(),
                    "fractured": fractured,
                    "fracture_count": int((row.get("fracture_count") or "0").strip() or 0),
                    "body_part": parts[0] if len(parts) == 1 else ("multiple" if parts else "unknown"),
                    "body_parts": parts,
                    "views": views,
                    "view": views[0] if len(views) == 1 else ("multiple" if views else "unknown"),
                    "hardware": int((row.get("hardware") or "0").strip() or 0),
                    "multiscan": int((row.get("multiscan") or "0").strip() or 0),
                }
            )
    return records


def load_boxes(root: Path) -> dict[str, list[dict]]:
    coco_path = root / "Annotations" / "COCO JSON" / "COCO_fracture_masks.json"
    if not coco_path.exists():
        return {}
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    by_id = {im["id"]: im for im in data["images"]}
    out: dict[str, list[dict]] = {}
    for ann in data["annotations"]:
        img = by_id.get(ann["image_id"])
        if not img:
            continue
        out.setdefault(img["file_name"], []).append(
            {
                "bbox": ann["bbox"],
                "image_w": img.get("width"),
                "image_h": img.get("height"),
                "area": ann.get("area"),
            }
        )
    return out
