"""
app.py
FastAPI backend for HistoInsight-50K.

- DeepZoom tile streaming for the OpenSeadragon viewer (/slide/{id}/tile/...)
- Background analysis jobs: POST /api/v1/analyze/{id} returns a job id, poll GET /api/v1/jobs/{job_id}
- Results, output images and an audit log of every finished run (SQLite, or PostgreSQL via DATABASE_URL)

Run: uvicorn src.app:app --port 8000
"""

import io
import os
import sys
import json
import time
import uuid
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import openslide
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openslide.deepzoom import DeepZoomGenerator
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from pipeline import run_pipeline, output_prefix  # noqa: E402

log = logging.getLogger("histoinsight")

SLIDE_DIR = os.getenv("SLIDE_DIR", "./data/sample_slides")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./data/outputs")
SLIDE_EXTENSIONS = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs")
MODEL_VERSION = "HistoInsight-Cascade-v2 (tumor_seg_10x v2, nuclei_seg_40x v3)"
STAIN_NORM_METHOD = "Macenko-SVD-Io240"

# SQLite by default so the project runs with no setup; set DATABASE_URL for PostgreSQL.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./histoinsight_audit.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class AuditLog(Base):
    """One row per finished analysis run, so every result can be traced back to a slide and a model."""

    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    slide_id = Column(String, index=True)
    sha256_hash = Column(String)
    model_version = Column(String)
    stain_norm_method = Column(String)
    tiles_pruned_pct = Column(Float)
    tumor_cellularity = Column(Float)
    til_score = Column(Float)
    inference_time_ms = Column(Float)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))


Base.metadata.create_all(bind=engine)

os.makedirs(SLIDE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
app = FastAPI(
    title="HistoInsight-50K Digital Pathology Engine",
    description="Gigapixel WSI tumor detection, nuclei segmentation and biomarker quantification",
    version="2.0.0",
)
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# One worker on purpose: analyses share a single GPU and each one already uses all of it.
executor = ThreadPoolExecutor(max_workers=1)
jobs: dict = {}
jobs_lock = threading.Lock()
_dz_cache: dict = {}


def slide_path(slide_id: str) -> str:
    # The id comes straight from the URL, so only accept a plain file name that exists in SLIDE_DIR.
    if slide_id != os.path.basename(slide_id) or slide_id.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid slide id.")
    path = os.path.join(SLIDE_DIR, slide_id)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Slide {slide_id} not found.")
    return path


def get_deepzoom(slide_id: str) -> DeepZoomGenerator:
    if slide_id not in _dz_cache:
        # limit_bounds=False keeps DeepZoom pixel coordinates identical to level-0 slide coordinates,
        # so the heatmap and GeoJSON overlays line up without an offset.
        _dz_cache[slide_id] = DeepZoomGenerator(
            openslide.OpenSlide(slide_path(slide_id)), tile_size=254, overlap=1, limit_bounds=False
        )
    return _dz_cache[slide_id]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/api/v1/slides")
def list_slides():
    return sorted(f for f in os.listdir(SLIDE_DIR) if f.lower().endswith(SLIDE_EXTENSIONS))


@app.get("/slide/{slide_id}/info")
def slide_info(slide_id: str):
    dz = get_deepzoom(slide_id)
    width, height = dz.level_dimensions[-1]
    return {"width": width, "height": height, "tile_size": 254, "overlap": 1, "levels": dz.level_count}


@app.get("/slide/{slide_id}/tile/{level}/{col}_{row}.jpeg")
def get_tile(slide_id: str, level: int, col: int, row: int):
    try:
        tile = get_deepzoom(slide_id).get_tile(level, (col, row))
    except ValueError:
        raise HTTPException(status_code=404, detail="Invalid tile coordinates")
    buf = io.BytesIO()
    tile.save(buf, format="JPEG", quality=85)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.get("/api/v1/slides/{slide_id}/results")
def slide_results(slide_id: str):
    """Latest outputs for a slide: metrics, stage-1 stats and URLs of the generated images."""
    slide_path(slide_id)
    prefix = output_prefix(OUTPUT_DIR, slide_id)
    if not os.path.exists(f"{prefix}_metrics.json"):
        return {"analyzed": False}
    with open(f"{prefix}_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(f"{prefix}_tumor_rois.json", encoding="utf-8") as f:
        stage1 = {k: v for k, v in json.load(f).items() if k not in ("tumor_rois", "heatmap_scores")}
    name = os.path.basename(prefix)
    files = {
        "heatmap_url": f"{name}_tumor_heatmap.png",
        "overlay_url": f"{name}_tumor_overlay.png",
        "preprocessing_url": f"{name}_preprocessing.png",
        "cell_graph_url": f"{name}_cell_graph.png",
        "nuclei_url": f"{name}_nuclei.geojson",
    }
    # Only advertise files that exist, so the frontend never has to deal with broken image links.
    urls = {k: f"/outputs/{v}" for k, v in files.items() if os.path.exists(os.path.join(OUTPUT_DIR, v))}
    return {"analyzed": True, "metrics": metrics, "stage1": stage1, **urls}


def _run_job(job_id: str, slide_id: str, max_rois: int) -> None:
    job = jobs[job_id]
    path = slide_path(slide_id)

    def set_stage(msg: str) -> None:
        job["stage"] = msg

    job.update(status="running", started=time.perf_counter())
    try:
        result = run_pipeline(path, OUTPUT_DIR, max_rois, progress=set_stage)
        elapsed_ms = round((time.perf_counter() - job["started"]) * 1000, 1)
        metrics = result["metrics"]
        with SessionLocal() as db:
            row = AuditLog(
                slide_id=slide_id,
                sha256_hash=sha256_file(path),
                model_version=MODEL_VERSION,
                stain_norm_method=STAIN_NORM_METHOD,
                tiles_pruned_pct=result["tiles_pruned_pct"],
                tumor_cellularity=metrics.get("tumor_cellularity_pct"),
                til_score=metrics.get("til_edge_ratio"),
                inference_time_ms=elapsed_ms,
            )
            db.add(row)
            db.commit()
            job.update(status="done", stage="Finished", audit_id=row.id, inference_time_ms=elapsed_ms)
    except Exception as exc:  # report any failure to the client instead of losing it in the worker thread
        log.exception("Analysis of %s failed", slide_id)
        job.update(status="failed", error=str(exc))


@app.post("/api/v1/analyze/{slide_id}", status_code=202)
def analyze(slide_id: str, max_rois: int = 100):
    """Queue an analysis and return a job id right away (a full run takes minutes)."""
    slide_path(slide_id)
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {"job_id": job_id, "slide_id": slide_id, "status": "queued", "stage": "Waiting for the GPU"}
    executor.submit(_run_job, job_id, slide_id, max_rois)
    return jobs[job_id]


@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")
    return {k: v for k, v in job.items() if k != "started"}


@app.get("/api/v1/audit-logs")
def list_audit_logs(limit: int = 25):
    with SessionLocal() as db:
        rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 500)).all()
        return [{c.name: getattr(r, c.name) for c in AuditLog.__table__.columns} for r in rows]


@app.get("/")
def viewer_ui():
    """Standalone OpenSeadragon viewer; the Streamlit app embeds it with ?slide=<file>."""
    return FileResponse(os.path.join(SRC_DIR, "index.html"))
