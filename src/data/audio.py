"""Tách và chuẩn hóa âm thanh (Mục 3.1.3). Chạy trên máy cá nhân.

Input : blurred_videos/<video_id>.mp4
Output: audio/<video_id>.wav (mono, 16 kHz, PCM s16le, đã chuẩn hóa âm lượng)
"""

from __future__ import annotations

import subprocess


def extract_audio(video_path: str, wav_path: str, sample_rate: int = 16000, loudnorm: bool = True) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn"]
    if loudnorm:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1", wav_path]
    subprocess.run(cmd, check=True)
