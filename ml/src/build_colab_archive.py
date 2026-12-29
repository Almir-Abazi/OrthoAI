"""Pack what ml/notebooks/colab_second_classifier.ipynb needs into one file."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ["train.py", "dataset.py", "image_io.py", "metrics.py", "train_yolo.py"]
NOTEBOOK = ROOT / "ml" / "notebooks" / "colab_second_classifier.ipynb"
RAW = "data/raw/FracAtlas"
YOLO_YAML = "train: images/train\nval: images/val\nnames:\n  0: fracture\n"


def check_splits_are_committed() -> None:
    names = ["data/splits/train.csv", "data/splits/val.csv"]
    done = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *names], cwd=ROOT)
    if done.returncode:
        raise SystemExit("data/splits differs from the committed version")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "colab")
    args = ap.parse_args()
    check_splits_are_committed()
    args.out.mkdir(parents=True, exist_ok=True)

    files = {f"ml/src/{n}": ROOT / "ml" / "src" / n for n in CODE}
    counts, stems = {}, {}
    for split in ("train", "val"):
        source = ROOT / "data" / "splits" / f"{split}.csv"
        files[f"data/splits/{split}.csv"] = source
        with source.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        counts[split] = len(rows)
        for row in rows:
            name = f"{RAW}/{row['path']}"
            files[name] = ROOT / name
            stems[Path(row["path"]).stem] = (split, name)
    with (ROOT / "data" / "splits" / "test.csv").open(newline="", encoding="utf-8") as fh:
        test = {Path(r["path"]).stem for r in csv.DictReader(fh)}
    if test & stems.keys():
        raise SystemExit("a test image is also in train or val")

    links = {}
    for split in ("train", "val"):
        for label in sorted((ROOT / "data" / "yolo" / "labels" / split).glob("*.txt")):
            owner, image = stems[label.stem]
            if owner != split:
                raise SystemExit(f"{label.stem} is in {split} for YOLO but in {owner} here")
            files[f"data/yolo/labels/{split}/{label.name}"] = label
            links[f"data/yolo/images/{split}/{Path(image).name}"] = image

    path = args.out / "orthoai_colab.tar"
    tmp = path.with_suffix(".tmp")
    manifest = {}

    def add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    with tarfile.open(tmp, "w") as tar:
        for name, source in files.items():
            data = source.read_bytes()
            manifest[name] = hashlib.sha256(data).hexdigest()
            add(tar, name, data)
        for name, target in links.items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.LNKTYPE, target
            tar.addfile(info)
            manifest[name] = manifest[target]
        yaml = YOLO_YAML.encode()
        manifest["data/yolo/data.yaml"] = hashlib.sha256(yaml).hexdigest()
        add(tar, "data/yolo/data.yaml", yaml)
        add(tar, "MANIFEST.json", json.dumps({"images": counts, "sha256": manifest}).encode())
    tmp.replace(path)

    print(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: "
          f"{path.stat().st_size / 1e6:.0f} MB, {len(manifest)} files, "
          f"{counts['train']} training and {counts['val']} validation X-rays, 0 test")
    if NOTEBOOK.exists():
        shutil.copyfile(NOTEBOOK, args.out / NOTEBOOK.name)
        print(f"{NOTEBOOK.name} copied next to it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
