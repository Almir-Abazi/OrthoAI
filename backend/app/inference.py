from __future__ import annotations

import io
import json
import math
import sys
import threading
import time
from pathlib import Path

import logging

import torch
from PIL import Image

from . import config
from image_io import to_rgb8

log = logging.getLogger("orthoai")

_ML_SRC = config.ROOT / "ml" / "src"
if str(_ML_SRC) not in sys.path:
    sys.path.insert(0, str(_ML_SRC))

VERDICT_FRACTURE = "fracture"
VERDICT_NO_FRACTURE = "no_fracture"
VERDICT_REVIEW = "needs_review"
VERDICTS = (VERDICT_FRACTURE, VERDICT_NO_FRACTURE, VERDICT_REVIEW)


class ModelUnavailable(RuntimeError):
    pass


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class ModelService:
    def __init__(self) -> None:
        self.model = None
        self.size: int = 384
        self.checkpoint: Path = config.MODEL_PATH
        self.epoch: int | None = None
        self.provisional: bool = False
        self.calibration: dict = self._default_calibration()
        self.error: str | None = None
        self._lock = threading.Lock()
        self._gradcam = None

    @staticmethod
    def _default_calibration() -> dict:
        return {"method": "none", "a": 1.0, "b": 0.0,
                "review_lo": 0.0, "review_hi": 1.0, "smoke_model": True}

    def load(self) -> None:
        torch.set_num_threads(config.TORCH_NUM_THREADS)
        self._load_calibration()
        if not self.checkpoint.exists():
            self.error = f"checkpoint not found: {self.checkpoint}"
            return
        try:
            from gradcam import GradCAM, load_classifier

            device = torch.device("cpu")
            model, size, ck_args = load_classifier(self.checkpoint, device)
            ck = torch.load(self.checkpoint, map_location=device, weights_only=False)
            self.model = model
            self.size = size
            self.epoch = ck.get("epoch")
            self._gradcam = GradCAM(model)

            from gradcam import is_smoke_run
            self.provisional = bool(is_smoke_run(ck_args)) or bool(
                self.calibration.get("smoke_model"))
            self.error = None
            self.warm_up()
        except Exception as exc:
            self.model = None
            self.error = f"{type(exc).__name__}: {exc}"

    def _load_calibration(self) -> None:
        path = config.CALIBRATION_PATH
        if not path.exists():
            self.calibration = self._default_calibration()
            self.calibration["source"] = f"missing ({path.name}), deferring every case"
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.calibration = {
            "method": data.get("method", "none"),
            "a": float(data.get("a", 1.0)),
            "b": float(data.get("b", 0.0)),
            "review_lo": float(data.get("review_lo", 0.0)),
            "review_hi": float(data.get("review_hi", 1.0)),
            "smoke_model": bool(data.get("smoke_model", False)),
            "source": str(path),
        }

    def warm_up(self) -> int:
        from PIL import Image
        started = time.perf_counter()
        try:
            self.analyze(Image.new("RGB", (self.size, self.size), (127, 127, 127)))
        except Exception as exc:
            log.warning("warm-up pass failed, first request will be slower: %s", exc)
            return 0
        return int((time.perf_counter() - started) * 1000)

    @property
    def ready(self) -> bool:
        return self.model is not None

    def status(self) -> dict:
        return {
            "model_loaded": self.ready,
            "checkpoint": str(self.checkpoint),
            "checkpoint_epoch": self.epoch,
            "input_size": self.size,
            "provisional_model": self.provisional,
            "calibration": self.calibration,
            "torch_threads": config.TORCH_NUM_THREADS,
            "error": self.error,
        }

    def calibrated_probability(self, logit: float) -> float:
        c = self.calibration
        return _sigmoid(c["a"] * logit + c["b"])

    def verdict_for(self, probability: float) -> str:
        c = self.calibration
        if probability < c["review_lo"]:
            return VERDICT_NO_FRACTURE
        if probability > c["review_hi"]:
            return VERDICT_FRACTURE
        return VERDICT_REVIEW

    def analyze(self, image: Image.Image) -> dict:
        if not self.ready:
            raise ModelUnavailable(self.error or "model not loaded")

        from dataset import build_transforms
        from gradcam import denormalise, overlay

        tf = build_transforms(self.size, train=False)
        x = tf(to_rgb8(image)).unsqueeze(0)

        started = time.perf_counter()
        with self._lock:
            cam, raw_score = self._gradcam(x)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        raw_score = min(max(raw_score, 1e-7), 1 - 1e-7)
        logit = math.log(raw_score / (1 - raw_score))

        probability = self.calibrated_probability(logit)
        verdict = self.verdict_for(probability)

        overlay_img = overlay(denormalise(x), cam)
        buf = io.BytesIO()
        overlay_img.save(buf, format="PNG")

        return {
            "logit": logit,
            "raw_probability": raw_score,
            "probability": probability,
            "verdict": verdict,
            "needs_review": verdict == VERDICT_REVIEW,
            "gradcam_png": buf.getvalue(),
            "inference_ms": elapsed_ms,
        }


service = ModelService()
