"""API upload, trạng thái và tải kết quả; thêm endpoint video tại đây."""
import threading
from pathlib import Path
from uuid import uuid4
import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response


def create_video_router(service):
    router = APIRouter()
    WEB_UPLOAD_DIR = service.upload_dir
    KHO_CONG_VIEC = service.jobs
    KHOA_LUONG = service.state_lock

    @router.post("/api/video")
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

        threading.Thread(target=service.run, args=(job_id, tep_video, job_dir / "out"), daemon=True).start()
        return JSONResponse({"ma": job_id})

    @router.get("/api/video/{job_id}")
    def trang_thai_video(job_id: str):
        if job_id not in KHO_CONG_VIEC:
            raise HTTPException(404, "Không tìm thấy job")
        return KHO_CONG_VIEC[job_id]

    @router.get("/api/video/{job_id}/tep/{loai}")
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

    return router
