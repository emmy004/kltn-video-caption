"""Ghép API và frontend; không nạp trọng số model trong tầng web."""
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .jobs import JobService
from .routes import create_video_router


def create_app(pipeline, work_dir="/content"):
    """Truyền pipeline có phương thức xu_ly(video, out, progress) từ Colab."""
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    app = FastAPI(title="KLTN Video Caption Web")
    service = JobService(pipeline, work_dir)
    app.state.jobs = service
    app.include_router(create_video_router(service))

    @app.get("/", response_class=FileResponse)
    def home():
        return FileResponse(frontend / "index.html")

    app.mount("/static", StaticFiles(directory=frontend), name="static")
    return app
