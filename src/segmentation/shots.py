"""Phát hiện chuyển cảnh bằng PySceneDetect (Mục 2.4.4, 3.2.1). Chạy trên máy cá nhân (CPU).

Input : blurred_videos/<video_id>.mp4
Output: danh sách thời điểm chuyển cảnh (giây), không gồm 0 và thời lượng video
"""

from __future__ import annotations


def shot_boundaries(video_path: str, detector: str = "adaptive", threshold: float = 3.0,
                    min_scene_len_sec: float = 0.6) -> list[float]:
    from scenedetect import AdaptiveDetector, ContentDetector, detect, open_video

    fps = open_video(video_path).frame_rate
    min_len = max(1, round(min_scene_len_sec * fps))
    if detector == "adaptive":
        det = AdaptiveDetector(adaptive_threshold=threshold, min_scene_len=min_len)
    elif detector == "content":
        det = ContentDetector(threshold=threshold, min_scene_len=min_len)
    else:
        raise ValueError(f"detector không hợp lệ: {detector}")

    scenes = detect(video_path, det)
    # Mỗi scene là (start, end); ranh giới = thời điểm bắt đầu của các cảnh từ cảnh thứ 2
    return [start.get_seconds() for start, _ in scenes[1:]]
