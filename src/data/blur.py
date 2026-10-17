"""Làm mờ khuôn mặt trước mọi bước phân tích (Mục 3.1.2). Chạy trên máy cá nhân (CPU).

Input : raw_videos/<video_id>.mp4
Output: blurred_videos/<video_id>.mp4 — H.264 + AAC (decord đọc được), giữ nguyên âm thanh gốc
Mô hình: OpenCV FaceDetectorYN (YuNet), file models/face_detection_yunet_2023mar.onnx.

Giới hạn (ghi vào Mục 4.7): mới làm mờ khuôn mặt; biển số, số điện thoại chưa được phát hiện tự động.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


def blur_video(in_path: str, out_path: str, model_path: str, score_threshold: float = 0.6,
               pad: float = 0.15) -> dict:
    """Trả về thống kê: số khung, số khung có mặt, số bbox đã làm mờ."""
    import cv2

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise IOError(f"Không mở được {in_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detector = cv2.FaceDetectorYN.create(model_path, "", (w, h), score_threshold=score_threshold)

    stats = {"frames": 0, "frames_with_face": 0, "boxes": 0}
    with tempfile.TemporaryDirectory() as tmp:
        silent = str(Path(tmp) / "video.mp4")
        writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            stats["frames"] += 1
            _, faces = detector.detect(frame)
            if faces is not None:
                stats["frames_with_face"] += 1
                for face in faces:
                    _blur_box(frame, face[:4], pad)
                    stats["boxes"] += 1
            writer.write(frame)
        writer.release()
        cap.release()

        # Ghép lại âm thanh gốc (nếu có) và mã hóa H.264 để decord/InternVideo2 đọc ổn định
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", in_path,
             "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", out_path],
            check=True,
        )
    return stats


def _blur_box(frame, box, pad: float) -> None:
    import cv2

    x, y, bw, bh = (float(v) for v in box)
    x0 = max(0, int(x - bw * pad))
    y0 = max(0, int(y - bh * pad))
    x1 = min(frame.shape[1], int(x + bw * (1 + pad)))
    y1 = min(frame.shape[0], int(y + bh * (1 + pad)))
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    k = max(15, (min(x1 - x0, y1 - y0) // 3) | 1)  # kernel lẻ, tỉ lệ với kích thước mặt
    frame[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
