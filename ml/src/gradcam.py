"""Grad-CAM for the DenseNet121 fracture classifier, plus the geometry used to score a heatmap against the real FracAtlas annotations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from dataset import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from dataset_utils import load_boxes, load_labels
from image_io import to_rgb8

GT_COLOUR = (45, 212, 191)
CAM_COLOUR = (245, 179, 66)
PEAK_COLOUR = (255, 255, 255)


def resolve_layer(model: torch.nn.Module, dotted: str) -> torch.nn.Module:
    mod = model
    for part in dotted.split("."):
        mod = getattr(mod, part)
    return mod


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: str = "features.norm5"):
        self.model = model.eval()
        self.layer_name = layer
        self.layer = resolve_layer(model, layer)
        self._acts: torch.Tensor | None = None
        self._handles = [self.layer.register_forward_hook(self._on_forward)]

    def _on_forward(self, _m, _inp, out):
        self._acts = out

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        if x.shape[0] != 1:
            raise ValueError("GradCAM expects a batch of exactly one image")
        x = x.clone().requires_grad_(True)
        self._acts = None
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).reshape(())

        if self._acts is None:
            raise RuntimeError(f"no activations captured at {self.layer_name}")
        acts = self._acts
        grads = torch.autograd.grad(logit, acts)[0]

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy().astype(np.float32)

        peak = float(cam.max())
        cam = cam / peak if peak > 0 else np.zeros_like(cam)
        return cam, float(torch.sigmoid(logit.detach()))


def load_classifier(checkpoint: Path, device: torch.device) -> tuple[torch.nn.Module, int, dict]:
    from train import build_model

    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ck_args = ck.get("args", {}) or {}
    return model, int(ck_args.get("size", 384)), ck_args


def is_smoke_run(ck_args: dict) -> bool:
    return bool(ck_args.get("limit")) or int(ck_args.get("epochs", 0)) < 5


def boxes_to_unit(boxes: list[dict], img_w: int, img_h: int) -> list[tuple[float, float, float, float]]:
    out = []
    for b in boxes:
        x, y, w, h = b["bbox"]
        out.append((x / img_w, y / img_h, (x + w) / img_w, (y + h) / img_h))
    return out


def largest_component(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    best: list[tuple[int, int]] = []
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            comp = []
            stack = [(sy, sx)]
            seen[sy, sx] = True
            while stack:
                y, x = stack.pop()
                comp.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(comp) > len(best):
                best = comp
    out = np.zeros_like(mask, dtype=bool)
    for y, x in best:
        out[y, x] = True
    return out


def cam_box(cam: np.ndarray, threshold: float = 0.5, work: int = 128):
    small = np.asarray(
        Image.fromarray(cam.astype(np.float32), mode="F").resize((work, work), Image.BILINEAR),
        dtype=np.float32,
    )
    mask = small >= threshold
    if not mask.any():
        return None, mask, 0.0
    blob = largest_component(mask)
    ys, xs = np.nonzero(blob)
    box = (float(xs.min() / work), float(ys.min() / work),
           float((xs.max() + 1) / work), float((ys.max() + 1) / work))
    return box, blob, float(mask.mean())


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_iou(box, gt_boxes) -> float:
    if box is None or not gt_boxes:
        return 0.0
    return max(iou(box, g) for g in gt_boxes)


def peak_xy(cam: np.ndarray) -> tuple[float, float]:
    h, w = cam.shape
    idx = int(np.argmax(cam))
    y, x = divmod(idx, w)
    return ((x + 0.5) / w, (y + 0.5) / h)


def point_in_boxes(pt: tuple[float, float], gt_boxes) -> bool:
    x, y = pt
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in gt_boxes)


def box_coverage(blob: np.ndarray, gt_boxes) -> float:
    if not gt_boxes or blob is None:
        return 0.0
    h, w = blob.shape
    covered = 0
    total = 0
    for x0, y0, x1, y1 in gt_boxes:
        cx0, cy0 = int(np.floor(x0 * w)), int(np.floor(y0 * h))
        cx1, cy1 = max(cx0 + 1, int(np.ceil(x1 * w))), max(cy0 + 1, int(np.ceil(y1 * h)))
        cx0, cy0 = max(0, cx0), max(0, cy0)
        cx1, cy1 = min(w, cx1), min(h, cy1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        region = blob[cy0:cy1, cx0:cx1]
        covered += int(region.sum())
        total += region.size
    return covered / total if total else 0.0


def centred_box(area: float) -> tuple[float, float, float, float]:
    side = min(1.0, float(np.sqrt(max(area, 0.0))))
    half = side / 2
    return (0.5 - half, 0.5 - half, 0.5 + half, 0.5 + half)


_JET_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_JET_R = np.array([0, 0, 60, 255, 190])
_JET_G = np.array([0, 190, 220, 190, 20])
_JET_B = np.array([110, 255, 60, 0, 20])


def colorize(cam: np.ndarray) -> np.ndarray:
    c = np.clip(cam, 0.0, 1.0)
    r = np.interp(c, _JET_STOPS, _JET_R)
    g = np.interp(c, _JET_STOPS, _JET_G)
    b = np.interp(c, _JET_STOPS, _JET_B)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def denormalise(x: torch.Tensor) -> Image.Image:
    arr = x[0].detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


def overlay(base: Image.Image, cam: np.ndarray, gt_boxes=None, pred_box=None,
            peak=None, alpha: float = 0.6, floor: float = 0.2) -> Image.Image:
    img = np.asarray(to_rgb8(base), dtype=np.float32)
    heat = colorize(cam).astype(np.float32)
    a = (alpha * np.clip((cam - floor) / max(1e-6, 1 - floor), 0, 1))[..., None]
    out = Image.fromarray((img * (1 - a) + heat * a).astype(np.uint8))

    w, h = out.size
    draw = ImageDraw.Draw(out)
    for box, colour in ((pred_box, CAM_COLOUR), (gt_boxes, GT_COLOUR)):
        if box is None:
            continue
        for x0, y0, x1, y1 in ([box] if isinstance(box, tuple) else box):
            draw.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=colour, width=3)
    if peak is not None:
        px, py = peak[0] * w, peak[1] * h
        draw.line([px - 8, py, px + 8, py], fill=PEAK_COLOUR, width=2)
        draw.line([px, py - 8, px, py + 8], fill=PEAK_COLOUR, width=2)
    return out


def caption(img: Image.Image, lines: list[str], bar: int = 34) -> Image.Image:
    w, h = img.size
    out = Image.new("RGB", (w, h + bar * len(lines)), (14, 20, 27))
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        draw.text((8, h + bar * i + 10), line, fill=(230, 237, 243))
    return out


def _gaussian_cam(size: int, cx: float, cy: float, sigma: float = 0.07) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    xs = (xs + 0.5) / size
    ys = (ys + 0.5) / size
    cam = np.exp(-(((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2)))
    return (cam / cam.max()).astype(np.float32)


def self_test() -> int:
    size = 224
    gt = [(0.60, 0.20, 0.80, 0.40)]
    inside = (0.70, 0.30)
    failures = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'ok ' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    hot_inside = _gaussian_cam(size, *inside)
    p_in = peak_xy(hot_inside)
    check("peak is recovered where it was put",
          abs(p_in[0] - inside[0]) < 0.02 and abs(p_in[1] - inside[1]) < 0.02, f"peak={p_in}")
    check("pointing game: hit when the peak is inside the box", point_in_boxes(p_in, gt))

    hot_outside = _gaussian_cam(size, 0.15, 0.85)
    check("pointing game: miss when the peak is far outside",
          not point_in_boxes(peak_xy(hot_outside), gt))

    box_cam = np.zeros((size, size), dtype=np.float32)
    box_cam[int(0.20 * size):int(0.40 * size), int(0.60 * size):int(0.80 * size)] = 1.0
    b, blob, _ = cam_box(box_cam, 0.5)
    got = best_iou(b, gt)
    check("IoU ~1 when the hot region equals the box", got > 0.90, f"IoU={got:.3f} box={b}")
    cov = box_coverage(blob, gt)
    check("coverage near 1 for the same case", cov > 0.85, f"coverage={cov:.3f}")

    far_cam = np.zeros((size, size), dtype=np.float32)
    far_cam[int(0.70 * size):int(0.90 * size), int(0.10 * size):int(0.30 * size)] = 1.0
    b_far, blob_far, _ = cam_box(far_cam, 0.5)
    check("IoU 0 for a disjoint region", best_iou(b_far, gt) == 0.0)
    check("coverage 0 for a disjoint region", box_coverage(blob_far, gt) == 0.0)

    check("IoU algebra: half-overlapping equal squares -> 1/3",
          abs(iou((0.0, 0.0, 0.2, 0.2), (0.1, 0.0, 0.3, 0.2)) - 1 / 3) < 1e-6)
    check("IoU of a box with itself is 1", abs(iou(gt[0], gt[0]) - 1.0) < 1e-9)

    two = np.zeros((size, size), dtype=np.float32)
    two[10:20, 10:20] = 1.0
    two[int(0.20 * size):int(0.40 * size), int(0.60 * size):int(0.80 * size)] = 1.0
    b_two, _, _ = cam_box(two, 0.5)
    check("largest activated region is the one measured", best_iou(b_two, gt) > 0.90,
          f"IoU={best_iou(b_two, gt):.3f}")

    none_box, _, frac = cam_box(np.zeros((size, size), dtype=np.float32), 0.5)
    check("empty heatmap -> no box", none_box is None and frac == 0.0)

    conv = boxes_to_unit([{"bbox": [50, 100, 50, 100]}], 200, 400)
    check("COCO pixels -> unit coordinates", conv == [(0.25, 0.25, 0.5, 0.5)], str(conv))

    cb = centred_box(0.04)
    check("centred baseline area matches", abs((cb[2] - cb[0]) * (cb[3] - cb[1]) - 0.04) < 1e-9)

    print(f"\n{len(failures)} failure(s)" if failures else "\nall metric self-tests passed")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true",
                    help="check the localisation metrics on synthetic cases, no model needed")
    ap.add_argument("--checkpoint", default="ml/models/best.pt", type=Path)
    ap.add_argument("--data-root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--image", help="image_id from dataset.csv, or a path to an image")
    ap.add_argument("--layer", default="features.norm5")
    ap.add_argument("--cam-threshold", type=float, default=0.5)
    ap.add_argument("--size", type=int, default=None, help="override the checkpoint input size")
    ap.add_argument("--out", default=Path("reports/gradcam"), type=Path)
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.image:
        ap.error("--image is required (or use --self-test)")
    if not args.checkpoint.exists():
        print(f"Checkpoint not found: {args.checkpoint}. Train first (ml/src/train.py).")
        return 1

    device = torch.device("cpu")
    model, ck_size, _ = load_classifier(args.checkpoint, device)
    size = args.size or ck_size

    path = Path(args.image)
    if not path.exists():
        rec = next((r for r in load_labels(args.data_root) if r["image_id"] == args.image), None)
        if rec is None:
            print(f"{args.image} is neither a file nor an image_id in dataset.csv")
            return 1
        path = args.data_root / rec["path"]
    boxes = load_boxes(args.data_root).get(path.name, [])

    with Image.open(path) as im:
        img = to_rgb8(im)
    gt_boxes = boxes_to_unit(boxes, *img.size)
    x = build_transforms(size, train=False)(img).unsqueeze(0)

    with GradCAM(model, args.layer) as cam_fn:
        cam, score = cam_fn(x)
    box, blob, _ = cam_box(cam, args.cam_threshold)
    peak = peak_xy(cam)

    print(f"{path.name}: score={score:.4f}  boxes={len(gt_boxes)}  "
          f"peak={peak}  hit={point_in_boxes(peak, gt_boxes) if gt_boxes else 'n/a'}  "
          f"IoU={best_iou(box, gt_boxes):.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{path.stem}_gradcam.png"
    overlay(denormalise(x), cam, gt_boxes, box, peak).save(out_file)
    print(f"written {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
