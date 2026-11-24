"""Kiểm tra HTTP bằng pipeline giả; không đánh giá chất lượng model hoặc tốc độ GPU."""
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from web_colab.backend import create_app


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
                for route in ["/", "/static/style.css", "/static/app.js"]:
                    self.assertEqual(client.get(route).status_code, 200)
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
                self.assertIn("test", client.get(f"/api/video/{job}/tep/srt").text)
                self.assertEqual(client.get("/api/video/unknown/tep/json").status_code, 404)
                self.assertEqual(client.post("/api/video", files={"video": ("bad.mp4", b"invalid")}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
