import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}

PATIENT_HINTS = ("patient", "subject", "case", "study", "person", "accession")


def human(n: int) -> str:
    return f"{n:,}"


def find_images(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()]


def label_from_path(path: Path, root: Path) -> str | None:
    parts = [p.lower() for p in path.relative_to(root).parts]
    for part in parts:
        norm = part.replace("-", "_").replace(" ", "_")
        if norm in {"non_fractured", "nonfractured", "not_fractured", "normal"}:
            return "non_fractured"
        if norm in {"fractured", "fracture"}:
            return "fractured"
    return None


def inspect_csv(root: Path) -> dict:
    candidates = sorted(root.rglob("*.csv"))
    if not candidates:
        return {"found": False}

    chosen = next(
        (c for c in candidates if c.name.lower() == "dataset.csv"), candidates[0]
    )
    with chosen.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        columns = reader.fieldnames or []

    patient_cols = [c for c in columns if any(h in c.lower() for h in PATIENT_HINTS)]

    balance = {}
    for col in columns:
        values = Counter((r.get(col) or "").strip() for r in rows)
        if len(values) <= 4 and set(values) <= {"0", "1", "", "True", "False"}:
            balance[col] = dict(values)

    return {
        "found": True,
        "file": str(chosen.relative_to(root)),
        "rows": len(rows),
        "columns": columns,
        "patient_id_columns": patient_cols,
        "binary_column_counts": balance,
        "first_row": rows[0] if rows else None,
    }


def cross_check_labels(root: Path, images: list[Path], meta: dict) -> dict:
    if not meta.get("found"):
        return {"checked": False, "reason": "no metadata CSV"}

    csv_path = root / meta["file"]
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    id_col = next((c for c in rows[0] if "image" in c.lower()), None) if rows else None
    lab_col = next((c for c in (rows[0] if rows else {}) if "fractur" in c.lower()), None)
    if not id_col or not lab_col:
        return {"checked": False, "reason": "no image_id / fractured column in CSV"}

    csv_label = {
        (r[id_col] or "").strip(): (r[lab_col] or "").strip() for r in rows if r.get(id_col)
    }

    duplicates: dict[str, list[str]] = {}
    conflicts = []
    seen: dict[str, list[Path]] = {}
    for p in images:
        seen.setdefault(p.name, []).append(p)

    for name, paths in seen.items():
        folders = {label_from_path(p, root) for p in paths}
        if len(paths) > 1:
            duplicates[name] = [str(p.relative_to(root)) for p in paths]
        expected = "fractured" if csv_label.get(name) == "1" else "non_fractured"
        if csv_label.get(name) is not None and folders - {expected, None}:
            conflicts.append(
                {
                    "image": name,
                    "csv_says": expected,
                    "folders": sorted(f for f in folders if f),
                }
            )

    counts = Counter(
        "fractured" if v == "1" else "non_fractured" for v in csv_label.values()
    )
    return {
        "checked": True,
        "csv_rows": len(csv_label),
        "files_on_disk": len(images),
        "unique_filenames": len(seen),
        "duplicate_filenames": duplicates,
        "folder_csv_conflicts": conflicts,
        "class_counts_from_csv": dict(counts),
        "in_csv_not_on_disk": sorted(set(csv_label) - set(seen))[:20],
        "on_disk_not_in_csv": sorted(set(seen) - set(csv_label))[:20],
    }


def inspect_annotations(root: Path) -> dict:
    out: dict = {}

    jsons = [p for p in root.rglob("*.json")]
    coco_summary = None
    for p in jsons:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "annotations" in data and "images" in data:
            anns = data.get("annotations", [])
            with_bbox = sum(1 for a in anns if a.get("bbox"))
            with_seg = sum(1 for a in anns if a.get("segmentation"))
            coco_summary = {
                "file": str(p.relative_to(root)),
                "images": len(data.get("images", [])),
                "annotations": len(anns),
                "with_bbox": with_bbox,
                "with_segmentation": with_seg,
                "categories": [c.get("name") for c in data.get("categories", [])],
                "example": anns[0] if anns else None,
            }
            break
    out["coco"] = coco_summary
    out["json_files"] = [str(p.relative_to(root)) for p in jsons[:10]]

    xmls = list(root.rglob("*.xml"))
    out["pascal_voc"] = {
        "files": len(xmls),
        "example": str(xmls[0].relative_to(root)) if xmls else None,
        "example_head": (
            "\n".join(xmls[0].read_text(encoding="utf-8").splitlines()[:20])
            if xmls
            else None
        ),
    }

    txts = [p for p in root.rglob("*.txt") if p.parent.name.lower() != "utilities"]
    yolo_like = []
    for p in txts:
        try:
            lines = [ln for ln in p.read_text(encoding="utf-8").split("\n") if ln.strip()]
        except Exception:
            continue
        if lines and all(re.fullmatch(r"\d+(\s+[\d.]+){4}", ln.strip()) for ln in lines):
            yolo_like.append((p, lines))
    out["yolo"] = {
        "files": len(yolo_like),
        "example": str(yolo_like[0][0].relative_to(root)) if yolo_like else None,
        "example_lines": yolo_like[0][1][:3] if yolo_like else None,
        "total_boxes": sum(len(l) for _, l in yolo_like),
    }

    mask_dirs = [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_dir() and "mask" in p.name.lower()
    ]
    out["mask_dirs"] = mask_dirs
    return out


def inspect_sizes(images: list[Path], sample: int = 200) -> dict:
    try:
        from PIL import Image
    except ImportError:
        return {"available": False, "note": "Pillow not installed; run: pip install pillow"}

    step = max(1, len(images) // sample)
    sizes, modes = Counter(), Counter()
    for p in images[::step][:sample]:
        try:
            with Image.open(p) as im:
                sizes[im.size] += 1
                modes[im.mode] += 1
        except Exception:
            continue
    return {
        "available": True,
        "sampled": sum(sizes.values()),
        "most_common_sizes": [[list(s), c] for s, c in sizes.most_common(10)],
        "distinct_sizes_in_sample": len(sizes),
        "color_modes": dict(modes),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--out", default=None, type=Path)
    args = ap.parse_args()

    root: Path = args.root
    if not root.exists():
        print(f"Dataset root not found: {root}")
        print("See docs/DATASET.md for how to download and where to extract it.")
        return 1

    print(f"Inspecting: {root.resolve()}\n")

    images = find_images(root)
    labels = Counter(label_from_path(p, root) or "unknown" for p in images)
    exts = Counter(p.suffix.lower() for p in images)

    meta = inspect_csv(root)
    report = {
        "root": str(root),
        "total_images": len(images),
        "class_counts_from_folders": dict(labels),
        "file_extensions": dict(exts),
        "image_sizes": inspect_sizes(images),
        "metadata_csv": meta,
        "label_cross_check": cross_check_labels(root, images, meta),
        "annotations": inspect_annotations(root),
        "top_level_entries": sorted(p.name for p in root.iterdir()),
    }

    print(f"Images found:            {human(report['total_images'])}")
    for k, v in sorted(labels.items(), key=lambda kv: -kv[1]):
        share = v / max(1, len(images)) * 100
        print(f"  {k:<20} {human(v):>8}  ({share:.1f}%)")
    print(f"Extensions:              {dict(exts)}")

    sz = report["image_sizes"]
    if sz.get("available"):
        print(
            f"Sizes (sample of {sz['sampled']}):  "
            f"{sz['distinct_sizes_in_sample']} distinct; "
            f"most common {sz['most_common_sizes'][:3]}"
        )
        print(f"Color modes:             {sz['color_modes']}")
    else:
        print(f"Sizes:                   skipped ({sz.get('note')})")

    xc = report["label_cross_check"]
    if xc.get("checked"):
        print("\nLabel cross-check (folders vs CSV)")
        print(
            f"  Files on disk: {human(xc['files_on_disk'])}, "
            f"unique names: {human(xc['unique_filenames'])}, "
            f"CSV rows: {human(xc['csv_rows'])}"
        )
        if xc["duplicate_filenames"]:
            print(
                f"  WARNING: {len(xc['duplicate_filenames'])} filename(s) appear in more "
                f"than one folder:"
            )
            for name, paths in xc["duplicate_filenames"].items():
                print(f"    {name}: {paths}")
        if xc["folder_csv_conflicts"]:
            print(f"  WARNING: {len(xc['folder_csv_conflicts'])} folder/CSV label conflict(s):")
            for c in xc["folder_csv_conflicts"]:
                print(f"    {c['image']}: CSV={c['csv_says']}, folders={c['folders']}")
            print("  -> Trust dataset.csv, not folder names, when building the split.")
        if not xc["duplicate_filenames"] and not xc["folder_csv_conflicts"]:
            print("  OK: folder labels agree with the CSV, no duplicate filenames.")
        if xc["in_csv_not_on_disk"]:
            print(f"  In CSV but missing on disk: {xc['in_csv_not_on_disk']}")
        if xc["on_disk_not_in_csv"]:
            print(f"  On disk but not in CSV:     {xc['on_disk_not_in_csv']}")

    meta = report["metadata_csv"]
    if meta["found"]:
        print(f"\nMetadata CSV:            {meta['file']}  ({human(meta['rows'])} rows)")
        print(f"  Columns:               {meta['columns']}")
        print(
            f"  Patient ID columns:    "
            f"{meta['patient_id_columns'] or 'NONE - no patient grouping available'}"
        )
        for col, counts in meta["binary_column_counts"].items():
            print(f"  {col}: {counts}")
    else:
        print("\nMetadata CSV:            none found")

    ann = report["annotations"]
    print("\nAnnotations")
    if ann["coco"]:
        c = ann["coco"]
        print(
            f"  COCO JSON:             {c['file']} - {human(c['images'])} images, "
            f"{human(c['annotations'])} annotations, {human(c['with_bbox'])} with bbox, "
            f"{human(c['with_segmentation'])} with segmentation"
        )
        print(f"  Categories:            {c['categories']}")
    else:
        print("  COCO JSON:             not found")
    print(f"  PASCAL VOC XML:        {human(ann['pascal_voc']['files'])} files")
    print(
        f"  YOLO txt:              {human(ann['yolo']['files'])} files, "
        f"{human(ann['yolo']['total_boxes'])} boxes"
    )
    if ann["yolo"]["example_lines"]:
        print(f"    e.g. {ann['yolo']['example']}: {ann['yolo']['example_lines']}")
    print(f"  Mask dirs:             {ann['mask_dirs'] or 'none'}")

    out = args.out or root.parent / "fracatlas_inspection.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull report written to: {out}")

    print("\n--- Phase 1 answers ---")
    csv_counts = xc.get("class_counts_from_csv") or {}
    if csv_counts:
        print(
            f"1. Images:          {human(xc['unique_filenames'])} unique "
            f"({human(report['total_images'])} files on disk)"
        )
    else:
        print(f"1. Images:          {human(report['total_images'])}")

    frac = csv_counts.get("fractured", labels.get("fractured", 0))
    non = csv_counts.get("non_fractured", labels.get("non_fractured", 0))
    source = "dataset.csv" if csv_counts else "folder names"
    if frac or non:
        ratio = non / frac if frac else 0
        print(
            f"2. Balance:         {human(frac)} fractured / {human(non)} non-fractured "
            f"(1:{ratio:.1f}, per {source}) -> class weighting needed"
        )
    else:
        print("2. Balance:         could not infer from folder names; check the CSV columns above")
    fmts = [
        n
        for n, ok in [
            ("COCO JSON", bool(ann["coco"])),
            ("PASCAL VOC", ann["pascal_voc"]["files"] > 0),
            ("YOLO txt", ann["yolo"]["files"] > 0),
            ("masks", bool(ann["mask_dirs"])),
        ]
        if ok
    ]
    print(f"3. Label formats:   {', '.join(fmts) or 'none detected'}")
    has_pid = bool(meta.get("patient_id_columns"))
    print(
        f"4. Patient IDs:     {'yes -> ' + str(meta['patient_id_columns']) if has_pid else 'NO'}"
        f"{'' if has_pid else ' - split must fall back to image-level; document this honestly'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
