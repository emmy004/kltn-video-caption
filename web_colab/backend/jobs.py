"""Quản lý trạng thái công việc và tuần tự hóa suy luận GPU."""
from pathlib import Path
import threading


class JobService:
    """Mỗi ứng dụng có kho job và khóa GPU riêng, dùng chung pipeline đã nạp."""
    def __init__(self, pipeline, work_dir):
        self.pipeline = pipeline
        self.jobs = {}
        self.state_lock = threading.Lock()
        self.gpu_lock = threading.Lock()
        self.upload_dir = Path(work_dir) / "web_uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def run(self, job_id: str, video_path: Path, out_dir: Path):
        try:
            def bao_tien_do(buoc: str):
                with self.state_lock:
                    self.jobs[job_id]["buoc"] = buoc

            with self.gpu_lock:
                kq = self.pipeline.xu_ly(video_path, out_dir, bao_tien_do)
            with self.state_lock:
                self.jobs[job_id]["ket_qua"] = kq
                self.jobs[job_id]["trang_thai"] = "hoan_thanh"
                self.jobs[job_id]["buoc"] = "Đã xong"
        except Exception as e:
            with self.state_lock:
                self.jobs[job_id]["trang_thai"] = "loi"
                self.jobs[job_id]["loi"] = str(e)

