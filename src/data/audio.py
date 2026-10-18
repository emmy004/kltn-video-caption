"""Tách và chuẩn hóa âm thanh (Mục 3.1.3). Chạy trên máy cá nhân.

Input : blurred_videos/<video_id>.mp4
Output: audio/<video_id>.wav (mono, 16 kHz, PCM s16le, đã chuẩn hóa âm lượng)

Video không có luồng âm thanh (vd file tải từ YouTube chỉ có luồng hình) được ghi thành WAV im lặng
cùng thời lượng: VAD không thấy giọng nói nên cả video được xử lý như video không lời.
"""

from __future__ import annotations

import logging
import subprocess

from src.data.collect import probe_video

log = logging.getLogger(__name__)


def extract_audio(video_path: str, wav_path: str, sample_rate: int = 16000, loudnorm: bool = True) -> bool:
    """Trả về False nếu video không có âm thanh (đã ghi WAV im lặng thay thế)."""
    info = probe_video(video_path)
    if not info["has_audio"]:
        log.warning("%s không có luồng âm thanh, ghi WAV im lặng %.1fs", video_path, info["duration_sec"])
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                        "-i", f"anullsrc=r={sample_rate}:cl=mono", "-t", f"{info['duration_sec']:.3f}",
                        "-acodec", "pcm_s16le", wav_path], check=True)
        return False
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn"]
    if loudnorm:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1", wav_path]
    subprocess.run(cmd, check=True)
    return True
