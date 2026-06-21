import asyncio
import json
import logging
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

from src.config import PipelineConfig
from src.photo_restorer import PhotoRestorer
from src.video_restorer import VideoRestorer
from src.video_splitter import VideoSplitter
from src.pipeline_orchestrator import detect_media

logger = logging.getLogger("vhs-restore-web")

app = FastAPI(title="VHS-Restore Web Interface")

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

config = PipelineConfig()


# In-memory log buffer
class LogBuffer:
    def __init__(self, maxlen=500):
        self.maxlen = maxlen
        self.entries = []
        self.lock = Lock()

    def add(self, level: str, msg: str):
        with self.lock:
            self.entries.append({
                "t": datetime.now().strftime("%H:%M:%S"),
                "l": level,
                "msg": msg,
            })
            if len(self.entries) > self.maxlen:
                self.entries = self.entries[-self.maxlen:]

    def get(self, n=100):
        with self.lock:
            return self.entries[-n:]


log_buffer = LogBuffer()


# Pipeline state
class PipelineState:
    def __init__(self):
        self.status = "idle"
        self.progress = 0.0
        self.stage = ""
        self.task_id: Optional[str] = None
        self.error: Optional[str] = None
        self._cancel = False
        self._lock = Lock()

    def reset(self):
        with self._lock:
            self.status = "idle"
            self.progress = 0.0
            self.stage = ""
            self.error = None
            self._cancel = False

    def cancel(self):
        with self._lock:
            self._cancel = True

    def is_cancelled(self):
        with self._lock:
            return self._cancel


pipeline_state = PipelineState()


def log_to_buffer(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            log_buffer.add("error", f"{func.__name__}: {e}")
            raise
    return wrapper


# -------------------- Routes --------------------

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "active_page": "dashboard",
    })


@app.get("/files", response_class=HTMLResponse)
async def files_page(request: Request):
    return templates.TemplateResponse("files.html", {
        "request": request,
        "active_page": "files",
    })


@app.get("/config", response_class=HTMLResponse)
async def config_page(request: Request):
    return templates.TemplateResponse("config.html", {
        "request": request,
        "active_page": "config",
    })


@app.get("/results", response_class=HTMLResponse)
async def results_page(request: Request):
    return templates.TemplateResponse("results.html", {
        "request": request,
        "active_page": "results",
    })


@app.get("/logs", response_class=HTMLResponse)
async def logs_page(request: Request):
    return templates.TemplateResponse("logs.html", {
        "request": request,
        "active_page": "logs",
    })


# -------------------- API --------------------

@app.get("/api/stats")
async def get_stats():
    input_dir = Path(config.input_dir)
    images, videos = detect_media(input_dir) if input_dir.exists() else ([], [])

    output_dir = Path(config.output_dir)
    processed = 0
    if output_dir.exists():
        processed = len(list(output_dir.rglob("*")))

    status_label_map = {
        "idle": "Idle",
        "running": "Running",
        "completed": "Completed",
        "error": "Error",
    }

    return {
        "images": len(images),
        "videos": len(videos),
        "processed": processed,
        "status": pipeline_state.status,
        "status_label": status_label_map.get(pipeline_state.status, "Unknown"),
    }


@app.get("/api/files")
async def get_files():
    input_dir = Path(config.input_dir)
    if not input_dir.exists():
        return {"images": [], "videos": []}

    images, videos = detect_media(input_dir)

    def file_info(path: Path):
        size = path.stat().st_size
        if size < 1024:
            size_str = f"{size} B"
        elif size < 1024**2:
            size_str = f"{size/1024:.1f} KB"
        else:
            size_str = f"{size/1024**2:.1f} MB"
        return {"name": path.name, "path": str(path.relative_to(input_dir.parent)), "size": size_str}

    return {
        "images": [file_info(p) for p in images],
        "videos": [file_info(p) for p in videos],
    }


@app.get("/api/config")
async def get_config():
    return {
        "face_enhancer_model": config.face_enhancer_model,
        "super_resolution_model": config.super_resolution_model,
        "colorization_model": config.colorization_model,
        "denoise_model": config.denoise_model,
        "do_face_enhance": config.do_face_enhance,
        "do_super_resolution": config.do_super_resolution,
        "do_colorization": config.do_colorization,
        "do_denoise": config.do_denoise,
        "do_contrast_enhance": config.do_contrast_enhance,
        "chunk_minutes": config.video_chunk_minutes,
        "video_output_crf": config.video_output_crf,
        "batch_size": config.batch_size,
        "input_dir": str(config.input_dir),
        "output_dir": str(config.output_dir),
        "temp_dir": str(config.temp_dir),
    }


class ConfigUpdate(BaseModel):
    face_enhancer_model: Optional[str] = None
    super_resolution_model: Optional[str] = None
    colorization_model: Optional[str] = None
    denoise_model: Optional[str] = None
    do_face_enhance: Optional[bool] = None
    do_super_resolution: Optional[bool] = None
    do_colorization: Optional[bool] = None
    do_denoise: Optional[bool] = None
    do_contrast_enhance: Optional[bool] = None
    chunk_minutes: Optional[int] = None
    video_output_crf: Optional[int] = None
    batch_size: Optional[int] = None
    input_dir: Optional[str] = None
    output_dir: Optional[str] = None
    temp_dir: Optional[str] = None


@app.post("/api/config")
async def update_config(update: ConfigUpdate):
    for key, value in update.model_dump(exclude_none=True).items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif key == "chunk_minutes":
            config.video_chunk_minutes = value

    log_buffer.add("info", "Configuration updated")
    return {"status": "ok"}


@app.get("/api/results")
async def get_results():
    output_dir = Path(config.output_dir)
    if not output_dir.exists():
        return []

    results = []

    photo_dir = output_dir / "photos"
    if photo_dir.exists():
        for f in sorted(photo_dir.iterdir()):
            if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp"}:
                before_name = "_".join(f.stem.split("_")[:-1]) + f.suffix if "_restored" in f.stem else f.name
                results.append({
                    "name": f.name,
                    "type": "Photo",
                    "before": f"photos/{before_name}",
                    "after": f"photos/{f.name}",
                    "quality": "AI Enhanced",
                    "date": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                })

    video_dir = output_dir / "videos"
    if video_dir.exists():
        for v in video_dir.iterdir():
            if v.is_dir():
                for f in v.glob("*_restored.mp4"):
                    results.append({
                        "name": f.name,
                        "type": "Video",
                        "before": "",
                        "after": f"videos/{v.name}/{f.name}",
                        "quality": "Restored",
                        "date": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                    })

    return results


@app.get("/api/media/{path:path}")
async def serve_media(path: str):
    full_path = Path(config.output_dir) / path
    if not full_path.exists():
        full_path = Path(config.input_dir).parent / path
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(full_path))


@app.get("/api/logs")
async def get_logs(n: int = 100):
    return {"logs": log_buffer.get(n)}


@app.get("/api/pipeline/status")
async def get_pipeline_status():
    return {
        "status": pipeline_state.status,
        "progress": pipeline_state.progress,
        "stage": pipeline_state.stage,
        "error": pipeline_state.error,
        "task_id": pipeline_state.task_id,
    }


@app.post("/api/pipeline/start")
async def start_pipeline():
    if pipeline_state.status == "running":
        raise HTTPException(status_code=409, detail="Pipeline already running")

    pipeline_state.reset()
    pipeline_state.status = "running"
    pipeline_state.task_id = f"task_{int(time.time())}"

    asyncio.create_task(run_pipeline())
    return {"status": "started", "task_id": pipeline_state.task_id}


@app.post("/api/pipeline/stop")
async def stop_pipeline():
    pipeline_state.cancel()
    log_buffer.add("warn", "Pipeline cancellation requested")
    return {"status": "stopping"}


async def run_pipeline():
    try:
        log_buffer.add("info", "Pipeline started")
        pipeline_state.stage = "Scanning input media..."

        input_path = Path(config.input_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"Input path '{input_path}' does not exist")

        images, videos = detect_media(input_path if input_path.is_dir() else input_path.parent)

        if input_path.is_file():
            ext = input_path.suffix.lower()
            image_exts = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}
            video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".ts"}
            if ext in image_exts:
                images = [input_path]
                videos = []
            elif ext in video_exts:
                images = []
                videos = [input_path]

        log_buffer.add("info", f"Found {len(images)} images and {len(videos)} videos")

        config.output_dir.mkdir(parents=True, exist_ok=True)
        config.temp_dir.mkdir(parents=True, exist_ok=True)

        total_items = len(images) + len(videos)
        processed = 0

        # Process photos
        if images:
            log_buffer.add("info", "Starting photo restoration...")
            pipeline_state.stage = "Loading AI models for photo restoration..."
            await asyncio.sleep(0.1)

            restorer = PhotoRestorer(config)
            photo_out = config.output_dir / "photos"
            photo_out.mkdir(parents=True, exist_ok=True)

            for i, img_path in enumerate(images):
                if pipeline_state.is_cancelled():
                    log_buffer.add("warn", "Pipeline cancelled by user")
                    pipeline_state.status = "idle"
                    return

                pipeline_state.stage = f"Restoring photo: {img_path.name}"
                log_buffer.add("info", f"Processing image {i+1}/{len(images)}: {img_path.name}")

                out_path = photo_out / f"{img_path.stem}_restored.{config.output_format}"
                await asyncio.to_thread(restorer.restore, img_path, out_path)

                processed += 1
                pipeline_state.progress = (processed / max(total_items, 1)) * 100

            log_buffer.add("success", f"Restored {len(images)} photos")

        # Process videos
        if videos:
            splitter = VideoSplitter(config)
            video_restorer = VideoRestorer(config)

            for v in videos:
                if pipeline_state.is_cancelled():
                    return

                pipeline_state.stage = f"Splitting video: {v.name}"
                log_buffer.add("info", f"Splitting video: {v.name}")

                chunks_dir = config.temp_dir / "chunks" / v.stem
                await asyncio.to_thread(splitter.split, v, chunks_dir)

                chunks = sorted(chunks_dir.glob("*.mp4"))
                log_buffer.add("info", f"Split into {len(chunks)} chunks of {config.video_chunk_minutes} min")

                restored_chunks = []
                for i, chunk in enumerate(chunks):
                    if pipeline_state.is_cancelled():
                        return

                    pipeline_state.stage = f"Restoring chunk {i+1}/{len(chunks)}: {chunk.name}"
                    log_buffer.add("info", f"Processing chunk {i+1}/{len(chunks)}")

                    chunk_out = config.temp_dir / "restored_chunks" / v.stem / chunk.name
                    chunk_out.parent.mkdir(parents=True, exist_ok=True)

                    await asyncio.to_thread(video_restorer.restore_chunk, chunk, chunk_out)
                    restored_chunks.append(chunk_out)

                    processed += 1
                    pipeline_state.progress = (processed / max(total_items, 1)) * 100

                pipeline_state.stage = f"Merging chunks for: {v.name}"
                log_buffer.add("info", f"Merging {len(restored_chunks)} chunks")

                video_out = config.output_dir / "videos" / v.stem
                video_out.mkdir(parents=True, exist_ok=True)
                final_video = video_out / f"{v.stem}_restored.mp4"

                await asyncio.to_thread(splitter.merge, restored_chunks, final_video)
                log_buffer.add("success", f"Video restored: {final_video.name}")

                shutil.rmtree(config.temp_dir / "chunks" / v.stem, ignore_errors=True)
                shutil.rmtree(config.temp_dir / "restored_chunks" / v.stem, ignore_errors=True)

        pipeline_state.status = "completed"
        pipeline_state.progress = 100.0
        pipeline_state.stage = "Pipeline completed"
        log_buffer.add("success", "Pipeline completed successfully")

    except Exception as e:
        pipeline_state.status = "error"
        pipeline_state.error = str(e)
        log_buffer.add("error", f"Pipeline failed: {e}")
        logger.exception("Pipeline failed")


# WebSocket for real-time updates
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        last_logs = []
        while True:
            data = {
                "status": pipeline_state.status,
                "progress": pipeline_state.progress,
                "stage": pipeline_state.stage,
            }
            await websocket.send_json(data)

            if pipeline_state.status == "completed" or pipeline_state.status == "error":
                await asyncio.sleep(0.5)
                continue

            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass


def start():
    import uvicorn
    log_buffer.add("info", "Web interface starting on port 8080")
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")


if __name__ == "__main__":
    start()
