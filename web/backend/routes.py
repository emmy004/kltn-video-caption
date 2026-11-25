"""API upload, trạng thái và tải kết quả; thêm endpoint video tại đây."""
import threading
from pathlib import Path
import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse, Response


def create_video_router(service):
    router = APIRouter()
    WEB_UPLOAD_DIR = service.upload_dir
    KHO_CONG_VIEC = service.jobs
    KHOA_LUONG = service.state_lock

    @router.post("/api/video/khoi-tao")
    def khoi_tao_video():
        return {"ma": service.create()}  # Cấp mã trước upload để nút Hủy hoạt động từ đầu.

    @router.post("/api/video/{job_id}/huy")
    def huy_video(job_id: str):
        if job_id not in KHO_CONG_VIEC:
            raise HTTPException(404, "Không tìm thấy job")
        return service.cancel(job_id)

    @router.post("/api/video")
    async def tai_len_video(request: Request, video: UploadFile = File(...), ma: str | None = None):
        job_id = ma if ma is not None else service.create()
        with KHOA_LUONG:
            if job_id not in KHO_CONG_VIEC:
                raise HTTPException(404, "Không tìm thấy job")
            if KHO_CONG_VIEC[job_id]["trang_thai"] != "cho_tai_len":
                raise HTTPException(409, "Công việc đã nhận video hoặc đã hủy")
            KHO_CONG_VIEC[job_id]["trang_thai"] = "dang_tai_len"  # Không nhận hai upload cho cùng mã.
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
            if KHO_CONG_VIEC[job_id]["trang_thai"] == "da_huy":
                return JSONResponse({"ma": job_id})  # Người dùng đã hủy trong lúc tệp đang tải.
            KHO_CONG_VIEC[job_id] = {"trang_thai": "dang_xu_ly", "buoc": "Đang xếp hàng...", "ket_qua": None, "loi": None}

        if await request.is_disconnected():
            service.cancel(job_id)  # Không tự chạy một upload mà trình duyệt đã ngắt.
            return JSONResponse({"ma": job_id})

        threading.Thread(target=service.run, args=(job_id, tep_video, job_dir / "out"), daemon=True).start()
        return JSONResponse({"ma": job_id})

    @router.get("/api/video/{job_id}")
    def trang_thai_video(job_id: str):
        if job_id not in KHO_CONG_VIEC:
            raise HTTPException(404, "Không tìm thấy job")
        with KHOA_LUONG:
            return dict(KHO_CONG_VIEC[job_id])  # Chụp trạng thái dưới khóa, không trả dict đang bị cập nhật.

    @router.get("/api/video/{job_id}/tep/{loai}")
    def tai_ket_qua_tep(job_id: str, loai: str):
        if job_id not in KHO_CONG_VIEC:
            raise HTTPException(404, "Không tìm thấy job")
        if KHO_CONG_VIEC[job_id]["trang_thai"] != "hoan_thanh":
            raise HTTPException(409, "Công việc chưa hoàn thành hoặc đã hủy")
        job_dir = WEB_UPLOAD_DIR / job_id / "out"
        if loai == "srt" and (job_dir / "phu_de.srt").is_file():
            return Response((job_dir / "phu_de.srt").read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8",
                            headers={"Content-Disposition": 'attachment; filename="phu_de.srt"'})
        if loai == "json" and (job_dir / "ket_qua.json").is_file():
            return Response((job_dir / "ket_qua.json").read_text(encoding="utf-8"), media_type="application/json",
                            headers={"Content-Disposition": 'attachment; filename="ket_qua.json"'})
        raise HTTPException(404, "Chưa có tệp kết quả")

    def _xu_ly_tao_lai(job_id: str, goi_service, nhan_loi: str):
        if job_id not in KHO_CONG_VIEC:
            raise HTTPException(404, "Không tìm thấy job")
        try:
            return {"ma": job_id, "ket_qua": goi_service(job_id)}
        except NotImplementedError as loi:
            raise HTTPException(501, str(loi))
        except RuntimeError as loi:
            raise HTTPException(409, str(loi))
        except Exception as loi:
            raise HTTPException(500, f"{nhan_loi}: {loi}")

    @router.post("/api/video/{job_id}/tao-lai-tieu-de")
    def tao_lai_tieu_de(job_id: str):
        return _xu_ly_tao_lai(job_id, service.regenerate_title, "Không tạo lại được tiêu đề")

    @router.post("/api/video/{job_id}/tao-lai-hashtag")
    def tao_lai_hashtag(job_id: str):
        return _xu_ly_tao_lai(job_id, service.regenerate_hashtags, "Không tạo lại được hashtag")

    return router
