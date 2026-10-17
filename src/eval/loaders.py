"""Đọc cache pipeline và file tham chiếu cho bước đánh giá."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common import io
from src.common.schema import Segment
from src.gate.similarity import speech_context


class VideoData:
    """Mọi kết quả pipeline của một video, đọc lười từ cache."""

    def __init__(self, cache_dir: str, video_id: str):
        self.cache_dir = cache_dir
        self.video_id = video_id
        seg = io.load_json(io.cache_path(cache_dir, video_id, "segments"))
        self.duration: float = seg["duration"]
        self.segments = [Segment(**s) for s in seg["segments"]]
        self.asr = self._optional("asr", default={"results": []})
        self.visual = self._optional("visual", default={"results": []})
        self.gate = self._optional("gate", default={"scores": {}})

    def _optional(self, stage: str, variant: str | None = None, default=None):
        path = io.cache_path(self.cache_dir, self.video_id, stage, variant)
        return io.load_json(path) if io.exists(path) else default

    @property
    def transcripts(self) -> dict[int, str]:
        return {r["segment_idx"]: r["norm_text"] for r in self.asr["results"] if r["norm_text"]}

    @property
    def visuals(self) -> dict[int, str]:
        return {r["segment_idx"]: r["text"] for r in self.visual["results"]}

    def raw_transcript(self) -> str:
        return " ".join(r["norm_text"] for r in self.asr["results"] if r["norm_text"])

    def fusion(self, variant: str) -> dict | None:
        return self._optional("fusion", variant)

    def speech_subtitles(self, variant: str) -> str | None:
        """Ghép phụ đề của các đoạn speech theo thứ tự thời gian (dùng tính WER sau hiệu chỉnh)."""
        f = self.fusion(variant)
        if f is None:
            return None
        speech = {s.idx for s in self.segments if s.type == "speech"}
        return " ".join(o["subtitle_segment"] for o in f["segments"]
                        if o["segment_idx"] in speech and o.get("subtitle_segment"))

    def scene_subtitles(self, variant: str) -> list[tuple[float, float, str]]:
        f = self.fusion(variant)
        if f is None:
            return []
        by_idx = {s.idx: s for s in self.segments}
        return [(by_idx[o["segment_idx"]].start, by_idx[o["segment_idx"]].end, o["subtitle_segment"])
                for o in f["segments"]
                if o.get("subtitle_segment") and by_idx[o["segment_idx"]].type == "non_speech"]

    def gaps(self) -> list[tuple[int, Segment, str]]:
        """(vị trí, đoạn, ngữ cảnh lời thoại) cho mọi khoảng lặng."""
        t = self.transcripts
        return [(i, s, speech_context(self.segments, t, i)) for i, s in enumerate(self.segments) if s.is_gap]


def read_csv(path: str | Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.is_file():
        return None
    return pd.read_csv(path, dtype={"video_id": str}, encoding="utf-8-sig", keep_default_na=False)


def load_videos(cache_dir: str, ids: list[str]) -> dict[str, VideoData]:
    out = {}
    for vid in ids:
        if io.exists(io.cache_path(cache_dir, vid, "segments")):
            out[vid] = VideoData(cache_dir, vid)
    return out
