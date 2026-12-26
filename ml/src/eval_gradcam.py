"""Score Grad-CAM against the real FracAtlas annotations on the test split."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gradcam as G
from dataset import build_transforms
from dataset_utils import load_boxes
from image_io import to_rgb8

SWEEP = (0.3, 0.4, 0.5, 0.6, 0.7)


def rasterised_area(gt_boxes, work: int = 128) -> float:
    if not gt_boxes:
        return 0.0
    grid = np.zeros((work, work), dtype=bool)
    for x0, y0, x1, y1 in gt_boxes:
        cx0, cy0 = max(0, int(x0 * work)), max(0, int(y0 * work))
        cx1 = min(work, max(cx0 + 1, int(np.ceil(x1 * work))))
        cy1 = min(work, max(cy0 + 1, int(np.ceil(y1 * work))))
        grid[cy0:cy1, cx0:cx1] = True
    return float(grid.mean())


def summarise(values: list[float]) -> dict:
    if not values:
        return {}
    s = sorted(values)
    return {
        "n": len(s),
        "mean": round(statistics.fmean(s), 4),
        "median": round(statistics.median(s), 4),
        "p25": round(s[int(0.25 * (len(s) - 1))], 4),
        "p75": round(s[int(0.75 * (len(s) - 1))], 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def iou_buckets(values: list[float]) -> dict:
    edges = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.01]
    names = ["0-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-0.75", "0.75-1"]
    out = {n: 0 for n in names}
    for v in values:
        for i, n in enumerate(names):
            if edges[i] <= v < edges[i + 1]:
                out[n] += 1
                break
    return out


def pick_examples(rows: list[dict], k: int = 9) -> list[dict]:
    ranked = sorted(rows, key=lambda r: r["iou"], reverse=True)
    if len(ranked) <= k:
        return ranked
    third = k // 3
    mid = len(ranked) // 2
    chosen = ranked[:third] + ranked[mid - third // 2: mid - third // 2 + third] + ranked[-third:]
    seen, out = set(), []
    for r in chosen:
        if r["image_id"] not in seen:
            seen.add(r["image_id"])
            out.append(r)
    return out


def build_grid(tiles: list[Image.Image], cols: int = 3, pad: int = 8) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (1, 1))
    tw, th = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad),
                      (14, 20, 27))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (pad + c * (tw + pad), pad + r * (th + pad)))
    return sheet


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="ml/models/best.pt", type=Path)
    ap.add_argument("--data-root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--splits", default="data/splits", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--layer", default="features.norm5")
    ap.add_argument("--cam-threshold", type=float, default=0.5)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--examples", type=int, default=9)
    ap.add_argument("--out", default=Path("reports"), type=Path)
    args = ap.parse_args()

    if not args.checkpoint.exists():
        print(f"Checkpoint not found: {args.checkpoint}. Train first (ml/src/train.py).")
        return 1

    with (args.splits / f"{args.split}.csv").open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["fractured"] == "1" and int(r["n_boxes"]) > 0]
    if args.limit:
        rows = rows[: args.limit]
    boxes_by_image = load_boxes(args.data_root)
    print(f"{len(rows)} fractured {args.split} images with annotations")

    device = torch.device("cpu")
    model, ck_size, ck_args = G.load_classifier(args.checkpoint, device)
    size = args.size or ck_size
    tf = build_transforms(size, train=False)
    smoke = G.is_smoke_run(ck_args)
    print(f"checkpoint {args.checkpoint} | layer {args.layer} | input {size}")

    per_image: list[dict] = []
    overlays: dict[str, Image.Image] = {}
    gt_by_id: dict[str, list] = {}
    t0 = time.time()
    with G.GradCAM(model, args.layer) as cam_fn:
        for i, row in enumerate(rows, 1):
            with Image.open(args.data_root / row["path"]) as im:
                img = to_rgb8(im)
            gt = G.boxes_to_unit(boxes_by_image.get(row["image_id"], []), *img.size)
            if not gt:
                continue
            x = tf(img).unsqueeze(0)
            cam, score = cam_fn(x)

            box, blob, area = G.cam_box(cam, args.cam_threshold)
            peak = G.peak_xy(cam)
            rec = {
                "image_id": row["image_id"],
                "body_part": row["body_part"],
                "score": round(score, 4),
                "n_boxes": len(gt),
                "hit": bool(G.point_in_boxes(peak, gt)),
                "iou": round(G.best_iou(box, gt), 4),
                "coverage": round(G.box_coverage(blob, gt), 4),
                "cam_area": round(area, 4),
                "gt_area": round(rasterised_area(gt), 4),
                "sweep": {str(t): round(G.best_iou(G.cam_box(cam, t)[0], gt), 4) for t in SWEEP},
            }
            per_image.append(rec)
            gt_by_id[row["image_id"]] = gt
            overlays[row["image_id"]] = G.overlay(G.denormalise(x), cam, gt, box, peak)
            if i % 20 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)

    if not per_image:
        print("nothing to evaluate")
        return 1

    ious = [r["iou"] for r in per_image]
    hits = sum(r["hit"] for r in per_image)
    gt_areas = [r["gt_area"] for r in per_image]
    cam_areas = [r["cam_area"] for r in per_image]

    mean_cam_area = statistics.fmean(cam_areas)
    base_box = G.centred_box(mean_cam_area)
    base_ious, base_hits = [], 0
    for rec in per_image:
        gt = gt_by_id[rec["image_id"]]
        base_ious.append(G.best_iou(base_box, gt))
        base_hits += G.point_in_boxes((0.5, 0.5), gt)

    report = {
        "checkpoint": str(args.checkpoint),
        "layer": args.layer,
        "input_size": size,
        "cam_threshold": args.cam_threshold,
        "split": args.split,
        "n_images": len(per_image),
        "pointing_game": {
            "hits": hits,
            "hit_rate": round(hits / len(per_image), 4),
            "baseline_random_peak": round(statistics.fmean(gt_areas), 4),
            "baseline_image_centre": round(base_hits / len(per_image), 4),
        },
        "iou": {**summarise(ious),
                "above_0.1": round(sum(v >= 0.1 for v in ious) / len(ious), 4),
                "above_0.25": round(sum(v >= 0.25 for v in ious) / len(ious), 4),
                "above_0.5": round(sum(v >= 0.5 for v in ious) / len(ious), 4),
                "distribution": iou_buckets(ious)},
        "iou_baseline_centred_box": {**summarise(base_ious),
                                     "box_area_fraction": round(mean_cam_area, 4)},
        "box_coverage": summarise([r["coverage"] for r in per_image]),
        "area_fraction": {"cam_mean": round(mean_cam_area, 4),
                          "ground_truth_mean": round(statistics.fmean(gt_areas), 4)},
        "iou_by_cam_threshold": {
            str(t): round(statistics.fmean([r["sweep"][str(t)] for r in per_image]), 4)
            for t in SWEEP
        },
        "per_image": per_image,
    }
    if smoke:
        report["WARNING"] = (
            f"Smoke checkpoint: {ck_args.get('epochs')} epochs, input {ck_size}px, "
            f"--limit {ck_args.get('limit')}. These numbers prove the measurement code "
            "runs; they say nothing about Grad-CAM quality. Re-run after real training."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "gradcam_metrics.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    examples = pick_examples(per_image, args.examples)
    gdir = args.out / "gradcam"
    gdir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for rec in examples:
        tile = overlays[rec["image_id"]].resize((320, 320), Image.BILINEAR)
        tile = G.caption(tile, [
            f"{rec['image_id']}  score {rec['score']:.2f}",
            f"IoU {rec['iou']:.3f}   peak {'HIT' if rec['hit'] else 'miss'}",
        ])
        tiles.append(tile)
        overlays[rec["image_id"]].save(gdir / f"{Path(rec['image_id']).stem}_gradcam.png")
    grid_path = args.out / "gradcam_examples.png"
    build_grid(tiles).save(grid_path)

    pg = report["pointing_game"]
    print("\n--- GRAD-CAM LOCALISATION (test split, fractured images with boxes) ---")
    print(f"  images                      {report['n_images']}")
    print(f"  pointing game hit rate      {pg['hit_rate']:.3f}"
          f"   ({pg['hits']}/{report['n_images']})")
    print(f"    baseline, random peak     {pg['baseline_random_peak']:.3f}"
          "   (= mean box area fraction)")
    print(f"    baseline, image centre    {pg['baseline_image_centre']:.3f}")
    print(f"  IoU mean / median           {report['iou']['mean']:.3f} / "
          f"{report['iou']['median']:.3f}")
    print(f"    baseline, centred box     {report['iou_baseline_centred_box']['mean']:.3f} / "
          f"{report['iou_baseline_centred_box']['median']:.3f}")
    print(f"  IoU >= 0.1 / 0.25 / 0.5     {report['iou']['above_0.1']:.3f} / "
          f"{report['iou']['above_0.25']:.3f} / {report['iou']['above_0.5']:.3f}")
    print(f"  box coverage (mean)         {report['box_coverage']['mean']:.3f}")
    print(f"  heatmap vs annotation area  {report['area_fraction']['cam_mean']:.3f} vs "
          f"{report['area_fraction']['ground_truth_mean']:.3f}")
    print(f"  mean IoU by threshold       {report['iou_by_cam_threshold']}")
    if smoke:
        print(f"\n  !! {report['WARNING']}")
    print(f"\nwritten {out_json}\nwritten {grid_path} ({len(tiles)} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
