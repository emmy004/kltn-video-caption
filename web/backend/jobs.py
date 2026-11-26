"""Quản lý trạng thái công việc và tuần tự hóa suy luận GPU."""
from pathlib import Path
import threading
import json
import time
import inspect
from uuid import uuid4


class JobCancelled(RuntimeError):
    """Yêu cầu hủy được kiểm tra tại các ranh giới an toàn của pipeline."""


class JobService:
    """Mỗi ứng dụng có kho job và khóa GPU riêng, dùng chung pipeline đã nạp."""
    def __init__(self, pipeline, work_dir):
        self.pipeline = pipeline  # Giữ cùng instance cho mọi video trong phiên.
        self.jobs = {}  # Lưu tiến độ và kết quả theo mã công việc.
        self.cancel_events = {}  # Mỗi video có tín hiệu hủy riêng.
        self.running = set()  # Chỉ xác nhận đã hủy khi pipeline đã nhả lượt chạy.
        self.state_lock = threading.Lock()  # Tránh cập nhật đồng thời kho trạng thái.
        self.gpu_lock = threading.Lock()  # Mỗi lúc chỉ một video được dùng pipeline GPU.
        self.upload_dir = Path(work_dir) / "web_uploads"  # Video và kết quả tạm thuộc phiên hiện tại.
        self.upload_dir.mkdir(parents=True, exist_ok=True)  # Tạo thư mục trước khi nhận tệp.

    def create(self):
        job_id = str(uuid4())  # Cấp mã trước upload để có thể hủy cả lúc tải lên.
        with self.state_lock:
            self.jobs[job_id] = {"trang_thai": "cho_tai_len", "buoc": "Chờ tải video", "ket_qua": None, "loi": None}
            self.cancel_events[job_id] = threading.Event()  # Tín hiệu không dùng chung giữa các video.
        return job_id

    def cancel(self, job_id):
        with self.state_lock:
            job = self.jobs[job_id]  # Router đã kiểm tra mã tồn tại.
            if job["trang_thai"] in ("hoan_thanh", "loi", "da_huy"):
                return dict(job)  # Hủy lặp lại không làm mất kết quả đã hoàn thành.
            self.cancel_events.setdefault(job_id, threading.Event()).set()  # Đánh dấu yêu cầu hủy.
            job["trang_thai"] = "yeu_cau_huy" if job_id in self.running else "da_huy"
            job["buoc"] = "Đang hủy…" if job_id in self.running else "Đã hủy"
            return dict(job)

    def run(self, job_id: str, video_path: Path, out_dir: Path, thoi_gian_tai_len: dict | None = None):
        bat_dau_cho = time.perf_counter()  # Bắt đầu đo phần chờ khóa GPU.
        acquired = False  # Chỉ nhả khóa nếu lượt này đã lấy khóa thành công.
        with self.state_lock:
            event = self.cancel_events.setdefault(job_id, threading.Event())

        def kiem_tra_huy():
            if event.is_set():
                raise JobCancelled("Đã hủy")  # Không trả đầu ra một phần như kết quả thành công.

        try:
            def bao_tien_do(buoc: str):
                kiem_tra_huy()  # Notebook cũ vẫn nhận hủy tại các mốc báo tiến độ.
                with self.state_lock:
                    self.jobs[job_id]["buoc"] = buoc  # Tiến độ thật do pipeline thông báo.

            while not acquired:
                kiem_tra_huy()  # Job đang xếp hàng không phải chờ job GPU phía trước chạy xong để hủy.
                acquired = self.gpu_lock.acquire(timeout=0.1)
            with self.state_lock:
                kiem_tra_huy()
                self.running.add(job_id)  # Từ đây hủy phải chờ pipeline thoát.
                self.jobs[job_id]["trang_thai"] = "dang_xu_ly"
            giay_cho = time.perf_counter() - bat_dau_cho
            moc_xep_hang = (thoi_gian_tai_len or {}).get("moc_xep_hang")
            giay_khoi_dong_luong = round(max(0.0, bat_dau_cho - moc_xep_hang), 3) if moc_xep_hang is not None else 0.0
            options = {"kiem_tra_huy": kiem_tra_huy} if "kiem_tra_huy" in inspect.signature(self.pipeline.xu_ly).parameters else {}
            kq = self.pipeline.xu_ly(video_path, out_dir, bao_tien_do, **options)
            kiem_tra_huy()  # Không công bố kết quả nếu người dùng đã hủy trong lần suy luận cuối.
            thoi_gian_kq = kq.setdefault("thoi_gian", {})
            thoi_gian_kq["hang_doi"] = round(giay_cho, 3)
            ngoai_xu_ly = {
                "luu_tep_tam": float((thoi_gian_tai_len or {}).get("luu_tep_tam") or 0.0),
                "kiem_tra_video_cv2": float((thoi_gian_tai_len or {}).get("kiem_tra_video_cv2") or 0.0),
                "khoi_dong_luong": giay_khoi_dong_luong,
                "hang_doi": round(giay_cho, 3),
            }
            thoi_gian_kq["ngoai_xu_ly_chi_tiet"] = ngoai_xu_ly
            bat_dau_luu = time.perf_counter()
            (out_dir / "ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
            ngoai_xu_ly["luu_ket_qua_json"] = round(time.perf_counter() - bat_dau_luu, 3)
            with self.state_lock:
                kiem_tra_huy()  # Giải quyết cả tình huống hủy đúng lúc ghi JSON.
                self.jobs[job_id]["ket_qua"] = kq  # Đưa kết quả vào kho job.
                self.jobs[job_id]["trang_thai"] = "hoan_thanh"  # Chỉ hoàn thành sau khi file JSON đã ghi xong.
                self.jobs[job_id]["buoc"] = "Đã xong"  # Nội dung hiển thị ở giao diện.
                self.jobs[job_id]["_ts_xong_server"] = time.perf_counter()
        except JobCancelled:
            with self.state_lock:
                self.jobs[job_id].update(trang_thai="da_huy", buoc="Đã hủy", ket_qua=None, loi=None)
        except Exception as e:
            with self.state_lock:
                if event.is_set():
                    self.jobs[job_id].update(trang_thai="da_huy", buoc="Đã hủy", ket_qua=None, loi=None)
                else:
                    self.jobs[job_id].update(trang_thai="loi", loi=str(e))  # Giữ lỗi thật nếu không có yêu cầu hủy.
        finally:
            if acquired:
                self.gpu_lock.release()  # Giữ model, nhả lượt chạy cho video tiếp theo.
            with self.state_lock:
                self.running.discard(job_id)

    def _chay_tao_lai(self, job_id: str, ten_ham: str, loi_chua_ho_tro: str) -> dict:
        """Gọi bước tạo lại từ ngữ cảnh đã lưu, tuần tự qua khóa GPU và cập nhật ket_qua.json."""
        with self.state_lock:
            job = self.jobs[job_id]
            if job["trang_thai"] != "hoan_thanh":
                raise RuntimeError("Công việc chưa hoàn thành hoặc đã hủy")
        ham = getattr(self.pipeline, ten_ham, None)
        if not callable(ham):
            raise NotImplementedError(loi_chua_ho_tro)
        out_dir = self.upload_dir / job_id / "out"
        with self.gpu_lock:
            kq_moi = ham(out_dir)
            with self.state_lock:
                cu = self.jobs[job_id].get("ket_qua") or {}
                hang_doi = (cu.get("thoi_gian") or {}).get("hang_doi")
                if hang_doi is not None:
                    kq_moi.setdefault("thoi_gian", {})["hang_doi"] = hang_doi
                (out_dir / "ket_qua.json").write_text(
                    json.dumps(kq_moi, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                self.jobs[job_id]["ket_qua"] = kq_moi
                return dict(kq_moi)

    def regenerate_title(self, job_id: str) -> dict:
        """Chỉ tạo lại tiêu đề từ ngữ cảnh đã trích xuất, giữ nguyên hashtag hiện có."""
        return self._chay_tao_lai(
            job_id, "tao_lai_tieu_de", "Pipeline hiện tại chưa hỗ trợ tạo lại tiêu đề"
        )

    def regenerate_hashtags(self, job_id: str) -> dict:
        """Chỉ tạo lại hashtag từ ngữ cảnh đã trích xuất, giữ nguyên tiêu đề hiện có."""
        return self._chay_tao_lai(
            job_id, "tao_lai_hashtag", "Pipeline hiện tại chưa hỗ trợ tạo lại hashtag"
        )
