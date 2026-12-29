from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

sys.path.insert(0, str(Path(__file__).parent))
import metrics as M
from dataset import FracAtlasDataset


def portable_args(args) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, 1)
    return model


def set_backbone_frozen(model: nn.Module, frozen: bool) -> None:
    for p in model.features.parameters():
        p.requires_grad = not frozen


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             criterion: nn.Module) -> tuple[dict, list[int], list[float]]:
    model.eval()
    y_true: list[int] = []
    scores: list[float] = []
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        total_loss += criterion(logits, labels).item() * len(labels)
        scores += torch.sigmoid(logits).cpu().tolist()
        y_true += [int(v) for v in labels.cpu().tolist()]
    out = M.compute(y_true, scores)
    out["loss"] = total_loss / max(1, len(y_true))
    return out, y_true, scores


def save_checkpoint(path: Path, epoch: int, model: nn.Module, optimizer, scheduler,
                    best: float, args: argparse.Namespace, ema=None, scaler=None,
                    since_best: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "best_val_auc": best,
            "since_best": since_best,
            "scaler": scaler.state_dict() if scaler else None,
            "args": portable_args(args),
            **({"ema": ema.state_dict()} if ema else {}),
        },
        tmp,
    )
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--splits", default="data/splits", type=Path)
    ap.add_argument("--out", default="ml/models", type=Path)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--freeze-epochs", type=int, default=3)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--strong-aug", action="store_true", help="see dataset.build_transforms")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="weight-averaging decay per step, e.g. 0.998; 0 turns it off")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many epochs without a better val AUC; 0 never stops")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap images per split")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--mlflow-uri", default=None,
                    help="where MLflow stores runs, e.g. sqlite:///mlflow.db or a tracking "
                         "server URL. A file:/... store is refused by MLflow 3. Leave unset "
                         "for the default, which on Colab dies with the session.")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--note", default="", help="one line on what changed in this run")
    args = ap.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out / "last.pt"
    best_path = args.out / "best.pt"
    log_path = args.out / "train_log.jsonl"

    train_ds = FracAtlasDataset(args.splits / "train.csv", args.data_root, args.size,
                                train=True, limit=args.limit, strong=args.strong_aug)
    val_ds = FracAtlasDataset(args.splits / "val.csv", args.data_root, args.size,
                              train=False, limit=args.limit)
    print(f"device: {device}")
    print(f"train: {len(train_ds)} images (pos/neg {train_ds.label_counts()})")
    print(f"val:   {len(val_ds)} images (pos/neg {val_ds.label_counts()})")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin)

    model = build_model(pretrained=not args.no_pretrained).to(device)
    pos_weight = train_ds.pos_weight.to(device)
    print(f"pos_weight: {pos_weight.item():.2f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_head,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    ema = None
    if args.ema:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)

    start_epoch = 0
    best_val_auc = 0.0
    since_best = 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if ck.get("scheduler"):
            scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_val_auc = ck.get("best_val_auc", 0.0)
        since_best = ck.get("since_best", 0)
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        if ema and "ema" in ck:
            ema.load_state_dict(ck["ema"])
        print(f"resumed from epoch {ck['epoch']} (best val AUC {best_val_auc:.4f})")
        if args.seed is not None:
            torch.manual_seed(args.seed + start_epoch)
        if args.patience and since_best >= args.patience:
            print("training had already stopped early, nothing left to do")
            return 0

    mlflow = None
    if not args.no_mlflow:
        try:
            import mlflow as _mlflow
            mlflow = _mlflow
            if args.mlflow_uri:
                mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment("orthoai-classification")
            mlflow.start_run(run_name=args.run_name)
            mlflow.log_params({k: str(v) for k, v in vars(args).items()})
            if args.note:
                mlflow.set_tag("note", args.note)
        except Exception as exc:
            print(f"MLflow disabled ({exc})")
            mlflow = None

    for epoch in range(start_epoch, args.epochs):
        frozen = epoch < args.freeze_epochs
        set_backbone_frozen(model, frozen)
        if epoch == args.freeze_epochs:
            for g in optimizer.param_groups:
                g["lr"] = args.lr_finetune
            print(f"-- unfreezing backbone, lr -> {args.lr_finetune}")

        model.train()
        t0 = time.time()
        running = 0.0
        seen = 0
        for i, (images, labels) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(images).squeeze(1), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema:
                ema.update_parameters(model)
            running += loss.item() * len(labels)
            seen += len(labels)
            if i % 20 == 0 or i == len(train_loader):
                print(f"  epoch {epoch} [{i}/{len(train_loader)}] loss {running / seen:.4f}",
                      flush=True)

        scheduler.step()
        train_loss = running / max(1, seen)
        served = ema.module if ema else model
        val_metrics, _, _ = evaluate(served, val_loader, device, criterion)
        took = time.time() - t0

        row = {
            "epoch": epoch,
            "stage": "frozen" if frozen else "finetune",
            "train_loss": round(train_loss, 5),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(took, 1),
            **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in val_metrics.items()},
        }
        print(f"epoch {epoch}: train_loss {train_loss:.4f} | val_loss {val_metrics['loss']:.4f} "
              f"| val_auc {val_metrics['auc']:.4f} | val_f1 {val_metrics['f1']:.4f} "
              f"| recall {val_metrics['recall']:.4f} | {took:.0f}s")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if mlflow:
            try:
                mlflow.log_metrics(
                    {f"val_{k}": v for k, v in val_metrics.items()
                     if isinstance(v, (int, float))},
                    step=epoch,
                )
                mlflow.log_metric("train_loss", train_loss, step=epoch)
            except Exception as exc:
                print(f"  MLflow logging failed ({exc}); continuing without it")
                mlflow = None

        if val_metrics["auc"] == val_metrics["auc"] and val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            since_best = 0
            tmp = best_path.with_suffix(".tmp")
            torch.save({"model": served.state_dict(), "args": portable_args(args),
                        "epoch": epoch, "val": val_metrics}, tmp)
            tmp.replace(best_path)
            print(f"  new best val AUC {best_val_auc:.4f} -> {best_path}")
        else:
            since_best += 1
        save_checkpoint(ckpt_path, epoch, model, optimizer, scheduler, best_val_auc, args, ema,
                        scaler, since_best)
        if args.patience and since_best >= args.patience:
            print(f"no better val AUC for {since_best} epochs, stopping")
            break

    print(f"\ndone. best val AUC {best_val_auc:.4f}")
    print(f"checkpoints: {ckpt_path} (last), {best_path} (best)")
    print(f"per-epoch log: {log_path}")
    if mlflow:
        try:
            mlflow.end_run()
        except Exception as exc:
            print(f"MLflow end_run failed ({exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
