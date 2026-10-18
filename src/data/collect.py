"""Kiểm tra metadata và file video (Mục 3.1.1). Chạy trên máy cá nhân.

Input : data/metadata.csv, thư mục raw_videos/
Output: báo cáo video thiếu file, quá 60 giây, sai định dạng; thống kê theo chủ đề/có giọng nói
"""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "video_id", "source_url", "platform", "topic", "has_speech",
    "duration_sec", "width", "height",
]
TOPICS = {"am_thuc", "du_lich", "vlog", "giao_duc"}
PLATFORMS = {"tiktok", "facebook_reels", "youtube_shorts"}
MAX_DURATION = 60.0


def load_metadata(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"video_id": str}, encoding="utf-8-sig")
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv thiếu cột: {sorted(missing)}")
    return df


def probe_video(path: str) -> dict:
    """Dùng ffprobe lấy thời lượng, độ phân giải, fps, codec, có luồng âm thanh hay không."""
    import json
    import subprocess

    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        # utf-8: metadata của video YouTube có tiêu đề tiếng Việt; Windows mặc định đọc cp1252 sẽ lỗi
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    info = json.loads(out.stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError(f"{path}: không có luồng hình ảnh")
    num, den = (int(x) for x in video.get("avg_frame_rate", "0/1").split("/"))
    return {
        "duration_sec": float(info["format"]["duration"]),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": num / den if den else 0.0,
        "video_codec": video["codec_name"],
        "has_audio": any(s["codec_type"] == "audio" for s in info["streams"]),
    }


def validate(df: pd.DataFrame, raw_dir: str) -> pd.DataFrame:
    """Trả về DataFrame các dòng lỗi (video_id, error); rỗng nghĩa là dữ liệu hợp lệ."""
    from pathlib import Path

    errors: list[tuple[str, str]] = []
    for vid in df.loc[df["video_id"].duplicated(), "video_id"]:
        errors.append((vid, "video_id bị trùng"))
    for row in df.itertuples(index=False):
        if row.topic not in TOPICS:
            errors.append((row.video_id, f"topic không hợp lệ: {row.topic}"))
        if row.platform not in PLATFORMS:
            errors.append((row.video_id, f"platform không hợp lệ: {row.platform}"))
        if row.has_speech not in (0, 1):
            errors.append((row.video_id, f"has_speech phải là 0/1: {row.has_speech}"))
        path = Path(raw_dir) / f"{row.video_id}.mp4"
        if not path.is_file():
            errors.append((row.video_id, f"thiếu file {path.name}"))
            continue
        try:
            info = probe_video(str(path))
        except Exception as e:  # noqa: BLE001 — ghi lỗi của từng file, không dừng cả lượt kiểm tra
            errors.append((row.video_id, f"ffprobe lỗi: {e}"))
            continue
        if info["duration_sec"] > MAX_DURATION + 0.5:
            errors.append((row.video_id, f"dài {info['duration_sec']:.1f}s > {MAX_DURATION:.0f}s"))
        if not info["has_audio"]:
            errors.append((row.video_id, "không có luồng âm thanh (thêm âm thanh im lặng khi prep)"))
        if abs(info["duration_sec"] - float(row.duration_sec)) > 1.0:
            errors.append((row.video_id, f"duration_sec trong CSV ({row.duration_sec}) lệch file "
                                         f"({info['duration_sec']:.1f})"))
    return pd.DataFrame(errors, columns=["video_id", "error"])


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng đếm theo topic x has_speech, dùng cho Bảng 1.1 và Mục 4.2."""
    return df.pivot_table(index="topic", columns="has_speech", values="video_id",
                          aggfunc="count", fill_value=0, margins=True)
