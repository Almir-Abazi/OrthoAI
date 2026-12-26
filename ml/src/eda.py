import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_utils import load_boxes, load_labels

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from image_io import to_rgb8

PALETTE = {"fractured": "#FF9A8A", "non_fractured": "#2DD4BF", "accent": "#2DD4BF"}


def pct(part: int, whole: int) -> str:
    return f"{part / max(1, whole) * 100:.1f}%"


def read_sizes(root: Path, records: list[dict]) -> list[dict]:
    out = []
    for r in records:
        try:
            with Image.open(root / r["path"]) as im:
                out.append({**r, "w": im.size[0], "h": im.size[1], "mode": im.mode})
        except Exception as exc:
            print(f"  warning: could not read {r['path']}: {exc}")
    return out


def figure_class_balance(records: list[dict], outdir: Path) -> None:
    counts = Counter("fractured" if r["fractured"] else "non_fractured" for r in records)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(
        list(counts), [counts[k] for k in counts],
        color=[PALETTE[k] for k in counts],
    )
    axes[0].set_title("Class balance")
    axes[0].set_ylabel("images")
    for i, k in enumerate(counts):
        axes[0].text(i, counts[k], f"{counts[k]}\n({pct(counts[k], len(records))})",
                     ha="center", va="bottom")

    parts = sorted({r["body_part"] for r in records})
    totals = {p: sum(1 for r in records if r["body_part"] == p) for p in parts}
    fracs = {p: sum(r["fractured"] for r in records if r["body_part"] == p) for p in parts}
    rates = [fracs[p] / max(1, totals[p]) * 100 for p in parts]
    axes[1].barh(parts, rates, color=PALETTE["accent"])
    axes[1].set_title("Fracture rate by body part (%)")
    for i, p in enumerate(parts):
        axes[1].text(rates[i], i, f"  {fracs[p]}/{totals[p]}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(outdir / "class_balance.png", dpi=120)
    plt.close(fig)


def figure_sizes(sized: list[dict], outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter([s["w"] for s in sized], [s["h"] for s in sized],
                    s=4, alpha=0.3, color=PALETTE["accent"])
    axes[0].set_title("Image dimensions")
    axes[0].set_xlabel("width (px)")
    axes[0].set_ylabel("height (px)")

    mp = [s["w"] * s["h"] / 1e6 for s in sized]
    axes[1].hist(mp, bins=60, color=PALETTE["accent"])
    axes[1].set_yscale("log")
    axes[1].set_title("Megapixels per image (log count)")
    axes[1].set_xlabel("MP")
    fig.tight_layout()
    fig.savefig(outdir / "image_sizes.png", dpi=120)
    plt.close(fig)


def figure_boxes(box_stats: list[dict], outdir: Path) -> None:
    if not box_stats:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    rel = [b["rel_area"] * 100 for b in box_stats]
    axes[0].hist(rel, bins=60, color=PALETTE["fractured"])
    axes[0].set_title("Fracture box area as % of image")
    axes[0].set_xlabel("% of image area")

    axes[1].hist([b["aspect"] for b in box_stats], bins=60, color=PALETTE["fractured"])
    axes[1].set_title("Box aspect ratio (w/h)")

    per_image = Counter(b["image_id"] for b in box_stats)
    dist = Counter(per_image.values())
    axes[2].bar(list(dist), [dist[k] for k in dist], color=PALETTE["fractured"])
    axes[2].set_title("Fractures per image")
    axes[2].set_xlabel("boxes")
    fig.tight_layout()
    fig.savefig(outdir / "bbox_stats.png", dpi=120)
    plt.close(fig)


def figure_samples(root: Path, records: list[dict], boxes: dict, outdir: Path) -> None:
    picks = [r for r in records if r["fractured"] and r["image_id"] in boxes][:8]
    if not picks:
        return
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, r in zip(axes.ravel(), picks):
        with Image.open(root / r["path"]) as im:
            im = to_rgb8(im)
            draw = ImageDraw.Draw(im)
            for b in boxes[r["image_id"]]:
                x, y, w, h = b["bbox"]
                draw.rectangle([x, y, x + w, y + h], outline=(255, 154, 138), width=4)
            ax.imshow(im)
        ax.set_title(f"{r['image_id']}  {r['body_part']}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Fractured samples with annotated boxes")
    fig.tight_layout()
    fig.savefig(outdir / "samples_with_boxes.png", dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--outdir", default=Path("reports/figures"), type=Path)
    args = ap.parse_args()

    root: Path = args.root
    if not root.exists():
        print(f"Dataset root not found: {root} - see docs/DATASET.md")
        return 1
    args.outdir.mkdir(parents=True, exist_ok=True)

    records = load_labels(root)
    boxes = load_boxes(root)
    n = len(records)
    frac = sum(r["fractured"] for r in records)

    print(f"Records (from dataset.csv): {n}")
    print(f"  fractured      {frac:>6}  ({pct(frac, n)})")
    print(f"  non-fractured  {n - frac:>6}  ({pct(n - frac, n)})")
    print(f"  imbalance      1:{(n - frac) / max(1, frac):.2f}")
    pos_weight = (n - frac) / max(1, frac)
    print(f"  -> pos_weight for BCE / class weight: {pos_weight:.2f}")

    print("\nBody part (fractured / total, fracture rate)")
    for p in sorted({r["body_part"] for r in records}):
        tot = sum(1 for r in records if r["body_part"] == p)
        f = sum(r["fractured"] for r in records if r["body_part"] == p)
        print(f"  {p:<10} {f:>4} / {tot:<5} {pct(f, tot)}")

    print("\nView")
    for v, c in Counter(r["view"] for r in records).most_common():
        print(f"  {v:<10} {c:>5}  ({pct(c, n)})")

    print("\nFlags")
    print(f"  hardware (metal implants) {sum(r['hardware'] for r in records):>5}")
    print(f"  multiscan (multi-panel)   {sum(r['multiscan'] for r in records):>5}")

    print("\nImage dimensions (reading all headers)")
    sized = read_sizes(root, records)
    ws = sorted(s["w"] for s in sized)
    hs = sorted(s["h"] for s in sized)

    def q(xs, p):
        return xs[int(p * (len(xs) - 1))]

    print(f"  width  min {ws[0]}, median {q(ws, .5)}, p95 {q(ws, .95)}, max {ws[-1]}")
    print(f"  height min {hs[0]}, median {q(hs, .5)}, p95 {q(hs, .95)}, max {hs[-1]}")
    print(f"  color modes: {dict(Counter(s['mode'] for s in sized))}")
    print(f"  distinct (w,h) pairs: {len({(s['w'], s['h']) for s in sized})}")

    box_stats = []
    for image_id, anns in boxes.items():
        for b in anns:
            x, y, w, h = b["bbox"]
            iw, ih = b["image_w"], b["image_h"]
            if not iw or not ih or w <= 0 or h <= 0:
                continue
            box_stats.append(
                {
                    "image_id": image_id,
                    "w": w, "h": h,
                    "rel_area": (w * h) / (iw * ih),
                    "rel_w": w / iw,
                    "rel_h": h / ih,
                    "aspect": w / h,
                }
            )

    print(f"\nBounding boxes: {len(box_stats)} over {len(boxes)} images")
    if box_stats:
        rel = sorted(b["rel_area"] for b in box_stats)
        print(f"  box area as % of image: median {q(rel, .5) * 100:.2f}%, "
              f"p5 {q(rel, .05) * 100:.2f}%, p95 {q(rel, .95) * 100:.2f}%")
        per_image = Counter(b["image_id"] for b in box_stats)
        print(f"  fractures per image: {dict(sorted(Counter(per_image.values()).items()))}")
        side = 224
        px = sorted(b["rel_w"] * side * b["rel_h"] * side for b in box_stats)
        print(f"  at {side}x{side} input, median fracture covers ~{q(px, .5):.0f} px "
              f"({q(px, .5) / (side * side) * 100:.2f}% of the tensor)")

    print("\nWriting figures...")
    figure_class_balance(records, args.outdir)
    figure_sizes(sized, args.outdir)
    figure_boxes(box_stats, args.outdir)
    figure_samples(root, records, boxes, args.outdir)
    for p in sorted(args.outdir.glob("*.png")):
        print(f"  {p}")

    summary = {
        "n_images": n,
        "fractured": frac,
        "non_fractured": n - frac,
        "pos_weight": round(pos_weight, 3),
        "n_boxes": len(box_stats),
        "box_rel_area_median": round(q(sorted(b["rel_area"] for b in box_stats), .5), 5)
        if box_stats else None,
        "width": {"min": ws[0], "median": q(ws, .5), "max": ws[-1]},
        "height": {"min": hs[0], "median": q(hs, .5), "max": hs[-1]},
        "color_modes": dict(Counter(s["mode"] for s in sized)),
    }
    (args.outdir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  {args.outdir / 'eda_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
