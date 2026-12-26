from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .db import add_missing_columns, engine
from .inference import service
from .models import Base
from .detection import detector
from .routes import backfill_xray_flags, router

log = logging.getLogger("orthoai")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    Base.metadata.create_all(engine)
    added = add_missing_columns(log)
    log.info("database ready: %s", engine.url.render_as_string(hide_password=True))
    if added:
        filled = backfill_xray_flags(log)
        log.info("schema updated (%s); backfilled %d existing upload(s)",
                 ", ".join(added), filled)

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    service.load()
    detector.load()
    detector.warm_up()
    if service.ready:
        log.info("model loaded: %s (epoch %s, %dpx)%s", service.checkpoint,
                 service.epoch, service.size,
                 "  [PROVISIONAL WEIGHTS]" if service.provisional else "")
        c = service.calibration
        log.info("calibration: %s  a=%.4f b=%.4f  review band (%.2f, %.2f)",
                 c["method"], c["a"], c["b"], c["review_lo"], c["review_hi"])
        if c["review_lo"] <= 0.0 and c["review_hi"] >= 1.0:
            log.warning("the review band defers every case: no band reached the "
                        "accuracy target, so nothing is decided automatically")
    else:
        log.warning("model NOT loaded (%s) - /analyze will return 503", service.error)

    yield


app = FastAPI(
    title="OrthoAI API",
    version="0.6.0",
    description=(
        "Fracture analysis of bone X-rays.\n\n"
        f"**{config.DISCLAIMER}**"
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router)
