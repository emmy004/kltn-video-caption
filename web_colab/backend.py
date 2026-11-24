"""Backend Web Colab: upload, hàng đợi GPU, tiến độ và tải SRT/JSON.
Pipeline được truyền vào, không import hoặc nạp model trong tầng HTTP.
"""
from pathlib import Path
import threading
from uuid import uuid4
import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles


def create_app(pipeline, work_dir="/content"):
    """Tạo server dùng pipeline có phương thức xu_ly(video, out, progress)."""
    WORK = Path(work_dir)
    bo_dieu_phoi = pipeline
    FRONTEND_DIR = Path(__file__).parent / "frontend"
    KHO_CONG_VIEC = {}
    KHOA_LUONG = threading.Lock()
    KHOA_GPU = threading.Lock()
    WEB_UPLOAD_DIR = WORK / "web_uploads"
    WEB_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="KLTN Video Caption Web")

    def _chay_nen(job_id: str, video_path: Path, out_dir: Path):
        try:
            def bao_tien_do(buoc: str):
                with KHOA_LUONG:
                    KHO_CONG_VIEC[job_id]["buoc"] = buoc

            with KHOA_GPU:
                kq = bo_dieu_phoi.xu_ly(video_path, out_dir, bao_tien_do)
            with KHOA_LUONG:
                KHO_CONG_VIEC[job_id]["ket_qua"] = kq
                KHO_CONG_VIEC[job_id]["trang_thai"] = "hoan_thanh"
                KHO_CONG_VIEC[job_id]["buoc"] = "Đã xong"
        except Exception as e:
            with KHOA_LUONG:
                KHO_CONG_VIEC[job_id]["trang_thai"] = "loi"
                KHO_CONG_VIEC[job_id]["loi"] = str(e)

    @app.get("/", response_class=FileResponse)
    def trang_chu():
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.post("/api/video")
    async def tai_len_video(video: UploadFile = File(...)):
        job_id = str(uuid4())
        job_dir = WEB_UPLOAD_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        tep_video = job_dir / (Path(video.filename or "video.mp4").name)
        # Cấu hình và kiểm tra dữ liệu trước khi xử lý.
        size = 0
        with tep_video.open("wb") as output:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                if size > 150 * 1024 * 1024:
                    tep_video.unlink(missing_ok=True)
                    raise HTTPException(413, "Video vượt 150 MiB")
                output.write(chunk)
        cap = cv2.VideoCapture(str(tep_video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        valid = cap.isOpened() and fps > 0 and count > 0
        cap.release()
        if not valid or count / fps > 60.5:
            raise HTTPException(400, "Cần video đọc được, thời lượng không quá 60 giây")

        with KHOA_LUONG:
            KHO_CONG_VIEC[job_id] = {"trang_thai": "dang_xu_ly", "buoc": "Đang xếp hàng...", "ket_qua": None, "loi": None}

        threading.Thread(target=_chay_nen, args=(job_id, tep_video, job_dir / "out"), daemon=True).start()
        return JSONResponse({"ma": job_id})

    @app.get("/api/video/{job_id}")
    def trang_thai_video(job_id: str):
        if job_id not in KHO_CONG_VIEC:
            raise HTTPException(404, "Không tìm thấy job")
        return KHO_CONG_VIEC[job_id]

    @app.get("/api/video/{job_id}/tep/{loai}")
    def tai_ket_qua_tep(job_id: str, loai: str):
        if job_id not in KHO_CONG_VIEC:
            raise HTTPException(404, "Không tìm thấy job")
        job_dir = WEB_UPLOAD_DIR / job_id / "out"
        if loai == "srt" and (job_dir / "phu_de.srt").is_file():
            return Response((job_dir / "phu_de.srt").read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8",
                            headers={"Content-Disposition": 'attachment; filename="phu_de.srt"'})
        if loai == "json" and (job_dir / "ket_qua.json").is_file():
            return Response((job_dir / "ket_qua.json").read_text(encoding="utf-8"), media_type="application/json",
                            headers={"Content-Disposition": 'attachment; filename="ket_qua.json"'})
        raise HTTPException(404, "Chưa có tệp kết quả")

    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
    return app
