"""Lấy mẫu khung hình theo từng đoạn Si (Mục 3.1.4). Chạy trên máy cá nhân.

Input : video đã làm mờ + segments.json
Output: frames/<video_id>/<seg_idx>_<k>.jpg và danh sách thời điểm lấy mẫu
"""

from __future__ import annotations

from src.common.schema import Segment


def num_frames_for(seg: Segment, min_frames: int, max_frames: int, sec_per_frame: float) -> int:
    """Số khung tỉ lệ với độ dài đoạn, kẹp trong [min_frames, max_frames]."""
    n = round(seg.duration / sec_per_frame)
    return max(min_frames, min(max_frames, n))


def sample_times(seg: Segment, n: int) -> list[float]:
    """Lấy n thời điểm cách đều, tránh sát biên đoạn (lấy tâm của n khoảng con)."""
    step = seg.duration / n
    return [seg.start + step * (i + 0.5) for i in range(n)]


def extract_frames(video_path: str, seg: Segment, times: list[float], out_dir: str) -> list[str]:
    """Trích khung tại các thời điểm bằng OpenCV, lưu JPG (dùng cho gán nhãn mô tả cảnh,
    hình minh họa báo cáo). InternVideo2 đọc thẳng từ video theo cùng các thời điểm này."""
    from pathlib import Path

    import cv2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    paths = []
    try:
        for k, t in enumerate(times):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            path = out / f"{seg.idx:03d}_{k}.jpg"
            cv2.imwrite(str(path), frame)
            paths.append(str(path))
    finally:
        cap.release()
    return paths
