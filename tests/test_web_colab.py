"""Kiểm tra HTTP bằng pipeline giả; không đánh giá chất lượng model hoặc tốc độ GPU."""
import tempfile
import time
import unittest
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from web.backend import create_app
from web.backend.jobs import JobService


class Pipeline:
    def xu_ly(self, video, output, progress):
        progress("Đang kiểm thử kết nối")
        output.mkdir(parents=True)
        (output / "ket_qua.json").write_text('{"caption":"test"}', encoding="utf-8")
        (output / "phu_de.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\ntest\n", encoding="utf-8")
        return {"caption": "test", "thoi_gian": {"xu_ly": 0.01}}


class WebTest(unittest.TestCase):
    def test_upload_poll_and_download(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "input.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
            for _ in range(10):
                writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.release()
            with TestClient(create_app(Pipeline(), root)) as client:
                self.assertTrue(client.get("/api/tinh-trang").json()["san_sang"])
                for route in ["/", "/static/style.css", "/static/app.js"]:
                    resp = client.get(route)
                    self.assertEqual(resp.status_code, 200)
                    self.assertNotIn("res-topic", resp.text)
                    self.assertNotIn("tenChuDe", resp.text)
                response = client.post("/api/video", files={"video": ("input.avi", video.read_bytes())})
                self.assertEqual(response.status_code, 200)
                job = response.json()["ma"]
                for _ in range(100):
                    state = client.get(f"/api/video/{job}").json()
                    if state["trang_thai"] in ("hoan_thanh", "loi"):
                        break
                    time.sleep(0.01)
                self.assertEqual(state["trang_thai"], "hoan_thanh", state)
                self.assertEqual(client.get(f"/api/video/{job}/tep/json").json()["caption"], "test")
                self.assertIn("hang_doi", client.get(f"/api/video/{job}/tep/json").json()["thoi_gian"])
                self.assertIn("test", client.get(f"/api/video/{job}/tep/srt").text)
                self.assertEqual(client.get("/api/video/unknown/tep/json").status_code, 404)
                self.assertEqual(client.post("/api/video", files={"video": ("bad.mp4", b"invalid")}).status_code, 400)
                self.assertEqual(client.post(f"/api/video/{job}/tao-lai-tieu-de").status_code, 501)
                self.assertEqual(client.post(f"/api/video/{job}/tao-lai-hashtag").status_code, 501)
                html = client.get("/").text
                js = client.get("/static/app.js").text
                css = client.get("/static/style.css").text
                self.assertIn("btn-regen-tags", html)
                self.assertIn("Video tải lên: tối đa 60 giây · 150 MB", html)
                self.assertIn("wait-breakdown", html)
                self.assertIn("wait-latency-list", html)
                self.assertIn("internvideo-calls", html)
                self.assertIn("Chi tiết công việc mô tả cảnh (InternVideo2)", html)
                self.assertNotIn("btn-copy", html)
                self.assertNotIn("Sao chép bài đăng", html)
                self.assertIn("tao-lai-hashtag", js)
                self.assertIn("Khoảng lệch ", js)
                self.assertIn("wait-latency-list", js)
                self.assertIn("vram_mo_hinh", js)
                self.assertIn("internvideo-calls", js)
                self.assertIn("internvideo_num_beams", js)
                self.assertIn("Khoảng lặng (giữ SRT)", js)
                self.assertIn(".iv-desc", css)
                self.assertIn("ngoai_xu_ly_chi_tiet", client.get(f"/api/video/{job}/tep/json").json()["thoi_gian"])
                self.assertNotIn("btn-copy", js)
                self.assertNotIn("Sao chép bài đăng", js)

    def test_regenerate_title_endpoint_updates_result_and_json(self):
        class RegenPipeline(Pipeline):
            def tao_lai_tieu_de(self, out_dir):
                return {
                    "caption": "Tiêu đề mới thu hút hơn",
                    "hashtag": ["#amthuc", "#trainghiem"],
                    "lich_su_tieu_de": ["test", "Tiêu đề mới thu hút hơn"],
                    "thoi_gian": {"xu_ly": 0.01, "tao_lai_tieu_de": 0.02},
                }

            def tao_lai_hashtag(self, out_dir):
                return {
                    "caption": "Tiêu đề mới thu hút hơn",
                    "hashtag": ["#comtam", "#saigon"],
                    "lich_su_tieu_de": ["test", "Tiêu đề mới thu hút hơn"],
                    "lich_su_hashtag": [["#amthuc", "#trainghiem"], ["#comtam", "#saigon"]],
                    "thoi_gian": {"xu_ly": 0.01, "tao_lai_tieu_de": 0.02, "tao_lai_hashtag": 0.01},
                }

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "input.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
            for _ in range(10):
                writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.release()
            with TestClient(create_app(RegenPipeline(), root)) as client:
                unstarted = client.post("/api/video/khoi-tao").json()["ma"]
                self.assertEqual(client.post(f"/api/video/{unstarted}/tao-lai-tieu-de").status_code, 409)
                self.assertEqual(client.post("/api/video/khong-ton-tai/tao-lai-tieu-de").status_code, 404)
                self.assertEqual(client.post(f"/api/video/{unstarted}/tao-lai-hashtag").status_code, 409)
                self.assertEqual(client.post("/api/video/khong-ton-tai/tao-lai-hashtag").status_code, 404)
                job = client.post("/api/video", files={"video": ("input.avi", video.read_bytes())}).json()["ma"]
                for _ in range(100):
                    if client.get(f"/api/video/{job}").json()["trang_thai"] == "hoan_thanh":
                        break
                    time.sleep(0.01)
                regen = client.post(f"/api/video/{job}/tao-lai-tieu-de")
                self.assertEqual(regen.status_code, 200)
                self.assertEqual(regen.json()["ket_qua"]["caption"], "Tiêu đề mới thu hút hơn")
                self.assertEqual(client.get(f"/api/video/{job}/tep/json").json()["caption"], "Tiêu đề mới thu hút hơn")
                self.assertIn("hang_doi", client.get(f"/api/video/{job}/tep/json").json()["thoi_gian"])
                regen_tags = client.post(f"/api/video/{job}/tao-lai-hashtag")
                self.assertEqual(regen_tags.status_code, 200)
                self.assertEqual(regen_tags.json()["ket_qua"]["hashtag"], ["#comtam", "#saigon"])
                self.assertEqual(regen_tags.json()["ket_qua"]["caption"], "Tiêu đề mới thu hút hơn")

    def test_jobs_never_run_gpu_pipeline_concurrently(self):
        first_started = threading.Event()
        release_first = threading.Event()
        running = []

        class SerialPipeline(Pipeline):
            active = 0
            maximum = 0

            def xu_ly(self, video, output, progress):
                self.active += 1
                self.maximum = max(self.maximum, self.active)
                running.append(video.name)
                if video.name == "first.mp4":
                    first_started.set()
                    release_first.wait(timeout=5)
                result = super().xu_ly(video, output, progress)
                self.active -= 1
                return result

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pipeline = SerialPipeline()
            service = JobService(pipeline, root)
            service.jobs = {name: {} for name in ["first", "second"]}
            first = threading.Thread(target=service.run, args=("first", root / "first.mp4", root / "first"))
            second = threading.Thread(target=service.run, args=("second", root / "second.mp4", root / "second"))
            first.start()
            self.assertTrue(first_started.wait(timeout=5))
            second.start()
            release_first.set()
            first.join(timeout=5)
            second.join(timeout=5)
            self.assertFalse(first.is_alive() or second.is_alive())
            self.assertEqual(pipeline.maximum, 1)
            self.assertEqual(running, ["first.mp4", "second.mp4"])
            self.assertTrue(all(job["trang_thai"] == "hoan_thanh" for job in service.jobs.values()))


if __name__ == "__main__":
    unittest.main()
