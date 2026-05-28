import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from server.jobs import JobManager
from server.routes import register_routes

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app(upscale_fn=None, work_dir=None):
    if upscale_fn is None:
        from engine.upscaler import upscale as upscale_fn  # lazy: keeps tests onnx-free
    if work_dir is None:
        work_dir = Path(tempfile.gettempdir()) / "image-upscaler"
    manager = JobManager(work_dir, upscale_fn)
    app = FastAPI(title="Local Image Upscaler")
    register_routes(app, manager)
    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app
