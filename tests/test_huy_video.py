"""Hủy job đang tải, đang chờ và đang chạy mà vẫn giữ pipeline cho lượt sau."""
from pathlib import Path
import tempfile
import threading
import time
import unittest
from fastapi.testclient import TestClient
from web_colab.backend import create_app
from web_colab.backend.jobs import JobService


class CancelTest(unittest.TestCase):
    def test_cancel_before_upload_and_repeat_cancel(self):
        with tempfile.TemporaryDirectory() as temp:
            app = create_app(object(), temp)
            with TestClient(app) as client:
                job_id = client.post('/api/video/khoi-tao').json()['ma']
                for _ in range(2):
                    result = client.post(f'/api/video/{job_id}/huy')
                    self.assertEqual(result.json()['trang_thai'], 'da_huy')
                self.assertEqual(client.get(f'/api/video/{job_id}/tep/json').status_code, 409)
                response = client.post('/api/video', params={'ma': job_id}, files={'video': ('a.mp4', b'fake')})
                self.assertEqual(response.status_code, 409)

    def test_waiting_job_cancels_without_waiting_for_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            service = JobService(object(), temp)
            job_id = service.create()
            service.gpu_lock.acquire()
            worker = threading.Thread(target=service.run, args=(job_id, Path('a.mp4'), Path(temp)/'out'))
            worker.start()
            service.cancel(job_id)
            worker.join(timeout=2)
            try:
                self.assertFalse(worker.is_alive())
                self.assertEqual(service.jobs[job_id]['trang_thai'], 'da_huy')
                self.assertTrue(service.gpu_lock.locked())
            finally:
                service.gpu_lock.release()

    def test_active_cancel_then_next_video_reuses_pipeline(self):
        started = threading.Event()

        class Pipeline:
            calls = 0

            def xu_ly(self, video, out, progress, kiem_tra_huy):
                self.calls += 1
                if self.calls == 1:
                    started.set()
                    while True:
                        kiem_tra_huy()
                        time.sleep(0.01)
                kiem_tra_huy()
                out.mkdir()
                return {'caption': 'Lượt tiếp theo'}

        with tempfile.TemporaryDirectory() as temp:
            pipeline = Pipeline()
            service = JobService(pipeline, temp)
            first = service.create()
            worker = threading.Thread(target=service.run, args=(first, Path('a.mp4'), Path(temp)/'first'))
            worker.start()
            self.assertTrue(started.wait(timeout=2))
            self.assertEqual(service.cancel(first)['trang_thai'], 'yeu_cau_huy')
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(service.jobs[first]['trang_thai'], 'da_huy')
            self.assertIsNone(service.jobs[first]['ket_qua'])
            second = service.create()
            service.run(second, Path('b.mp4'), Path(temp)/'second')
            self.assertEqual(service.jobs[second]['trang_thai'], 'hoan_thanh')
            self.assertEqual(service.cancel(second)['trang_thai'], 'hoan_thanh')
            self.assertEqual(pipeline.calls, 2)


if __name__ == '__main__':
    unittest.main()
