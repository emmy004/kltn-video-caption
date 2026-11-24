"""Quản lý trạng thái công việc và tuần tự hóa suy luận GPU."""
from pathlib import Path
import threading
import json
import time


class JobService:
    """Mỗi ứng dụng có kho job và khóa GPU riêng, dùng chung pipeline đã nạp."""
    def __init__(self, pipeline, work_dir):
        self.pipeline = pipeline  # Giữ cùng instance cho mọi video trong phiên.
        self.jobs = {}  # Lưu tiến độ và kết quả theo mã công việc.
        self.state_lock = threading.Lock()  # Tránh cập nhật đồng thời kho trạng thái.
        self.gpu_lock = threading.Lock()  # Mỗi lúc chỉ một video được dùng pipeline GPU.
        self.upload_dir = Path(work_dir) / "web_uploads"  # Video và kết quả tạm thuộc phiên hiện tại.
        self.upload_dir.mkdir(parents=True, exist_ok=True)  # Tạo thư mục trước khi nhận tệp.

    def run(self, job_id: str, video_path: Path, out_dir: Path):
        bat_dau_cho = time.perf_counter()  # Bắt đầu đo phần chờ khóa GPU.
        try:
            def bao_tien_do(buoc: str):
                with self.state_lock:
                    self.jobs[job_id]["buoc"] = buoc  # Tiến độ thật do pipeline thông báo.

            with self.gpu_lock:
                giay_cho = time.perf_counter() - bat_dau_cho  # Chốt thời gian chờ trước suy luận.
                kq = self.pipeline.xu_ly(video_path, out_dir, bao_tien_do)  # Dùng model có sẵn trong bộ nhớ.
                kq.setdefault("thoi_gian", {})["hang_doi"] = round(giay_cho, 3)  # Không cộng hàng đợi vào thời gian GPU.
                (out_dir / "ket_qua.json").write_text(
                    json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8"  # File tải về có cùng số đo với giao diện.
                )
            with self.state_lock:
                self.jobs[job_id]["ket_qua"] = kq  # Đưa kết quả vào kho job.
                self.jobs[job_id]["trang_thai"] = "hoan_thanh"  # Chỉ hoàn thành sau khi file JSON đã ghi xong.
                self.jobs[job_id]["buoc"] = "Đã xong"  # Nội dung hiển thị ở giao diện.
        except Exception as e:
            with self.state_lock:
                self.jobs[job_id]["trang_thai"] = "loi"  # Không trả kết quả giả khi pipeline lỗi.
                self.jobs[job_id]["loi"] = str(e)  # Giữ thông báo để tìm đúng giai đoạn lỗi.
