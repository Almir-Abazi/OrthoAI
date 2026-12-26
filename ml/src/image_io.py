import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

HIGH_DEPTH_PREFIXES = ("I;16", "I;32")
HIGH_DEPTH_MODES = ("I", "F")

LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.5

MAX_SAMPLE = 500_000


def is_high_depth(mode: str) -> bool:
    return mode in HIGH_DEPTH_MODES or mode.startswith(HIGH_DEPTH_PREFIXES)


def to_rgb8(image: Image.Image) -> Image.Image:
    if not is_high_depth(image.mode):
        return image.convert("RGB")
    return array_to_rgb8(np.asarray(image))


def array_to_rgb8(arr: "np.ndarray") -> Image.Image:
    arr = np.asarray(arr, dtype=np.float32)

    flat = arr.ravel()
    if flat.size > MAX_SAMPLE:
        step = flat.size // MAX_SAMPLE + 1
        flat = flat[::step]
    lo, hi = np.percentile(flat, (LOW_PERCENTILE, HIGH_PERCENTILE))

    if hi - lo < 1e-6:
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-6:
            return Image.new("RGB", (arr.shape[1], arr.shape[0]), (0, 0, 0))

    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return Image.fromarray(scaled.astype(np.uint8), mode="L").convert("RGB")


def _self_test() -> None:
    import io

    rng = np.random.default_rng(0)
    checks = []

    def check(label, ok, detail=""):
        checks.append(ok)
        print(f"  [{'ok  ' if ok else 'FAIL'}] {label}" + (f"  - {detail}" if detail else ""))

    base8 = (rng.random((64, 48)) * 255).astype(np.uint8)
    img8 = Image.fromarray(base8, mode="L")

    for mode in ("L", "RGB", "RGBA", "P", "CMYK", "1", "LA"):
        src = img8.convert(mode)
        check(f"8-bit mode {mode!r} is byte-for-byte what convert('RGB') gives",
              to_rgb8(src).tobytes() == src.convert("RGB").tobytes())

    a16 = base8.astype(np.uint16) * 257
    img16 = Image.fromarray(a16)
    check("a uint16 array is seen as high depth", is_high_depth(img16.mode), img16.mode)
    out = np.asarray(to_rgb8(img16).convert("L"), dtype=np.float32)
    ref = base8.astype(np.float32)
    check("16-bit recovers the 8-bit picture", float(np.abs(out - ref).mean()) < 3.0,
          f"mean |diff| {np.abs(out - ref).mean():.2f}")
    check("16-bit output is not washed out",
          (np.asarray(to_rgb8(img16)) >= 250).all(axis=2).mean() < 0.10,
          f"{(np.asarray(to_rgb8(img16)) >= 250).all(axis=2).mean() * 100:.1f}% white")
    check("the broken path really is broken, so this test means something",
          (np.asarray(img16.convert('RGB')) >= 250).all(axis=2).mean() > 0.80)

    buf = io.BytesIO(); img16.save(buf, format="PNG"); buf.seek(0)
    loaded = Image.open(buf)
    check("a 16-bit PNG survives a save and reload", is_high_depth(loaded.mode), loaded.mode)
    check("and converts without washing out",
          (np.asarray(to_rgb8(loaded)) >= 250).all(axis=2).mean() < 0.10)

    for mode, data in (("I", base8.astype(np.int32) * 257),
                       ("F", base8.astype(np.float32) * 257.0)):
        im = Image.fromarray(data)
        check(f"mode {im.mode!r} is rescaled too",
              (np.asarray(to_rgb8(im)) >= 250).all(axis=2).mean() < 0.10)

    for label, data in (("all zeros", np.zeros((8, 8), np.uint16)),
                        ("all 65535", np.full((8, 8), 65535, np.uint16)),
                        ("all 1000", np.full((8, 8), 1000, np.uint16)),
                        ("one hot pixel", np.pad(np.full((1, 1), 65535, np.uint16),
                                                 3, constant_values=7))):
        try:
            res = np.asarray(to_rgb8(Image.fromarray(data)))
            check(f"constant/degenerate input: {label}",
                  res.dtype == np.uint8 and np.isfinite(res).all(), f"mean {res.mean():.0f}")
        except Exception as exc:
            check(f"constant/degenerate input: {label}", False, repr(exc))

    check("to_rgb8 is idempotent", to_rgb8(to_rgb8(img16)).tobytes() == to_rgb8(img16).tobytes())

    print(f"\n{'all image_io self-tests passed' if all(checks) else 'FAILED'}"
          f" ({sum(checks)}/{len(checks)})")
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    _self_test()
