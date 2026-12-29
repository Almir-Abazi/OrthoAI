"""Train a YOLO detector on the FracAtlas boxes."""

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import os
os.environ.setdefault("YOLO_OFFLINE", "true")

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_IMGSZ = 640

DEFAULT_MODEL = "yolo11n.pt"


def build_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("train_yolo")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, "a",
                                                                           encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def copy_run(src: Path, dst: Path) -> None:
    for name in ("weights/last.pt", "weights/best.pt", "results.csv", "args.yaml", "summary.json"):
        if (src / name).exists():
            (dst / name).parent.mkdir(parents=True, exist_ok=True)
            tmp = (dst / name).with_suffix(".tmp")
            shutil.copyfile(src / name, tmp)
            tmp.replace(dst / name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/yolo/data.yaml")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cpu, or 0 for the first GPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", type=Path, default=ROOT / "ml/models/yolo")
    ap.add_argument("--name", default=None, help="run folder name; default from the settings")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run named by --name from its last checkpoint")
    ap.add_argument("--backup", type=Path, default=None,
                    help="also keep the run here (Google Drive), and resume from here")
    ap.add_argument("--backup-every", type=int, default=5, help="epochs between two backups")
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="train on this fraction of the training images")
    ap.add_argument("--smoke", action="store_true",
                    help="2 epochs on a tenth of the data, to prove the pipeline runs")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 2
        args.fraction = 0.10
        args.name = args.name or "smoke"
    name = args.name or f"yolo11n-{args.imgsz}"

    log_path = ROOT / "outputs" / f"train_yolo_{name}.log"
    log = build_logger(log_path)

    if not args.data.exists():
        raise SystemExit(f"{args.data} not found - run build_yolo_dataset.py first")

    from ultralytics import YOLO

    log.info("=" * 70)
    log.info("model %s  imgsz %d  epochs %d  batch %d  device %s  fraction %.2f",
             args.model, args.imgsz, args.epochs, args.batch, args.device, args.fraction)
    if args.smoke:
        log.info("SMOKE RUN - the weights it produces are not a result")

    started = time.perf_counter()
    run = args.project / name
    last = run / "weights" / "last.pt"
    if args.resume and args.backup and not last.exists():
        copy_run(args.backup, run)
    args.resume = args.resume and last.exists()
    model = YOLO(str(last) if args.resume else args.model)
    log.info("resuming %s", last) if args.resume else log.info("starting a new run")
    if args.backup:
        def keep(trainer) -> None:
            if (trainer.epoch + 1) % args.backup_every == 0:
                copy_run(Path(trainer.save_dir), args.backup)
        model.add_callback("on_model_save", keep)
    results = model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=name,
        exist_ok=True,
        resume=args.resume,
        fraction=args.fraction,
        save_period=1,
        patience=20,
        fliplr=0.5,
        flipud=0.0,
        degrees=5.0,
        mosaic=1.0,
        close_mosaic=10,
        plots=True,
        verbose=True,
    )
    elapsed = time.perf_counter() - started

    run_dir = Path(results.save_dir) if hasattr(results, "save_dir") else args.project / name
    summary = {
        "name": name,
        "smoke": args.smoke,
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "fraction": args.fraction,
        "elapsed_s": round(elapsed, 1),
        "seconds_per_epoch": round(elapsed / max(args.epochs, 1), 1),
        "weights": str(run_dir / "weights" / "best.pt"),
    }
    try:
        m = results.results_dict
        summary["metrics"] = {k.split("(")[0].split("/")[-1]: round(float(v), 4)
                              for k, v in m.items() if isinstance(v, (int, float))}
    except Exception:
        pass

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.backup:
        copy_run(run_dir, args.backup)
    log.info("finished in %.1f min (%.1f s/epoch)", elapsed / 60, elapsed / max(args.epochs, 1))
    log.info("metrics: %s", summary.get("metrics", "none reported"))
    log.info("weights: %s", summary["weights"])
    log.info("log: %s", log_path)


if __name__ == "__main__":
    main()
