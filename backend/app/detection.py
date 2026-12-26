import logging
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from . import config

log = logging.getLogger("orthoai")


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float

    def as_dict(self) -> dict:
        return asdict(self)


class DetectorService:
    def __init__(self) -> None:
        self.model = None
        self.checkpoint: Path | None = None
        self.error: str | None = None
        self.imgsz = config.DETECTOR_IMGSZ
        self.conf = config.DETECTOR_CONF
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.model is not None

    @staticmethod
    def run_is_finished(path: Path) -> tuple[bool, str]:
        if config.DETECTOR_ALLOW_UNFINISHED:
            return True, "override set"
        if path.parent.name != "weights":
            return True, "not inside a training run"
        summary = path.parent.parent / "summary.json"
        if summary.exists():
            return True, "run finished"
        return False, f"training run {path.parent.parent.name} has not finished"

    def load(self) -> None:
        path = config.DETECTOR_PATH
        if not path or not Path(path).exists():
            self.error = f"no detector checkpoint at {path}"
            log.info("detector not loaded (%s) - the Detection tab will be empty", self.error)
            return
        finished, why = self.run_is_finished(Path(path))
        if not finished:
            self.error = why
            log.warning("detector NOT loaded: %s - refusing to serve boxes from a "
                        "model that is still training", why)
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            self.error = "ultralytics is not installed in this environment"
            log.info("detector not loaded (%s)", self.error)
            return
        try:
            self.model = YOLO(str(path))
            self.checkpoint = Path(path)
            log.info("detector loaded: %s (imgsz %d, conf %.2f)", path, self.imgsz, self.conf)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("detector failed to load: %s", self.error)

    def detect(self, image) -> tuple[list[Box], int]:
        if self.model is None:
            return [], 0
        started = time.perf_counter()
        with self._lock:
            results = self.model.predict(
                image, imgsz=self.imgsz, conf=self.conf, verbose=False, device="cpu")
        elapsed = int((time.perf_counter() - started) * 1000)

        boxes: list[Box] = []
        for result in results:
            for xyxyn, confidence in zip(result.boxes.xyxyn.tolist(),
                                         result.boxes.conf.tolist()):
                x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in xyxyn)
                if x1 <= x0 or y1 <= y0:
                    continue
                boxes.append(Box(x0, y0, x1, y1, round(float(confidence), 4)))
        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return boxes, elapsed

    def warm_up(self) -> int:
        if self.model is None:
            return 0
        from PIL import Image
        try:
            _, ms = self.detect(Image.new("RGB", (self.imgsz, self.imgsz), (127, 127, 127)))
            return ms
        except Exception as exc:
            log.warning("detector warm-up failed: %s", exc)
            return 0


detector = DetectorService()
