"""The service: one FastAPI app that serves its own page and the API. [FR-16] [NFR-08]

Bound to loopback by the unit; the Cloudflare tunnel is the only way in.
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import router
from .catalogue import catalogue, extension
from .config import ROOT, settings
from .voice import transcriber

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("wg.main")

STATIC = ROOT / "static"

app = FastAPI(title="WeGrow requirements conversation", version="1.0.0", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["content-type"])
app.include_router(router)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.on_event("startup")
async def _validate_catalogue() -> None:
    # [FR-14] an invalid catalogue is rejected at start, never at interview time.
    cat, ext = catalogue(), extension()
    log.info("catalogue %s@%s: %d shapes, %d items, %d slots, %d categories",
             cat.id, cat.version, len(cat.hypotheses), len(cat.diagnostic), len(cat.valuation), len(ext.categories))
    # [FR-18] [NFR-16] the speech model loads in the background; the conversation never waits for it.
    transcriber.start_loading()


THEMES = {"microsoft": "theme.css", "wegrow": "theme-wegrow.css"}


def theme_file() -> Path:
    """[NFR-11] [FR-19] one owner file per look; WG_THEME picks which is served."""
    return STATIC / THEMES.get(settings.theme, "theme.css")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(str(STATIC / "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/theme.css", include_in_schema=False)
async def theme_css():
    return FileResponse(str(theme_file()), media_type="text/css", headers={"Cache-Control": "no-cache"})
