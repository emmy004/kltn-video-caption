"""Ghép API và frontend; không nạp trọng số model trong tầng web."""
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .jobs import JobService
from .routes import create_video_router


def create_app(pipeline, work_dir="/content"):
    """Truyền pipeline có phương thức xu_ly(video, out, progress) từ Colab."""
    frontend = Path(__file__).resolve().parents[1] / "frontend"  # Source giao diện ở cạnh thư mục backend.
    app = FastAPI(title="KLTN Video Caption Web")  # Tạo ứng dụng HTTP.
    service = JobService(pipeline, work_dir)  # Dùng pipeline đã nạp, không nạp model trong API.
    app.state.jobs = service  # Giữ dịch vụ để kiểm tra trạng thái trong phiên.
    app.include_router(create_video_router(service))  # Đăng ký API upload, tiến độ và tải file.

    @app.get("/api/tinh-trang")
    def tinh_trang():
        return {
            "san_sang": getattr(pipeline, "san_sang", True),  # Trạng thái của pipeline hiện tại.
            "thoi_gian_nap": getattr(pipeline, "thoi_gian_nap", None),  # Tách thời gian nạp khỏi thời gian xử lý video.
        }

    @app.get("/", response_class=FileResponse)
    def home():
        return FileResponse(frontend / "index.html")  # Gửi trang HTML cho trình duyệt.

    app.mount("/static", StaticFiles(directory=frontend), name="static")  # Phục vụ CSS và JavaScript cùng nguồn với API.
    return app  # Notebook dùng ứng dụng này để mở server.
