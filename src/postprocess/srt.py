"""Ghép phụ đề và xuất SRT, kiểm tra hợp lệ (Mục 3.4.1, 3.4.4). Chạy trên máy cá nhân."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Cue:
    start: float
    end: float
    text: str
    kind: str  # "speech" | "scene"


def format_ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def scene_text(text: str) -> str:
    """Phụ đề mô tả cảnh đặt trong ngoặc vuông."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return text
    return f"[{text.rstrip('.')}]"


def split_cue(text: str, start: float, end: float, kind: str, max_chars: int = 84) -> list[Cue]:
    """Chia câu phụ đề dài thành nhiều cue (≤ max_chars ký tự, ~2 dòng), thời gian chia theo
    tỉ lệ số ký tự. Ưu tiên cắt sau dấu câu, nếu không thì cắt theo từ."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [Cue(start, end, text, kind)]
    chunks, cur = [], ""
    for word in text.split(" "):
        candidate = f"{cur} {word}".strip()
        if len(candidate) > max_chars and cur:
            chunks.append(cur)
            cur = word
        else:
            cur = candidate
            if cur.endswith((".", "!", "?", ";")) and len(cur) >= max_chars // 2:
                chunks.append(cur)
                cur = ""
    if cur:
        chunks.append(cur)
    total = sum(len(c) for c in chunks)
    cues, t = [], start
    for i, c in enumerate(chunks):
        t_end = end if i == len(chunks) - 1 else t + (end - start) * len(c) / total
        cues.append(Cue(t, t_end, c, kind))
        t = t_end
    return cues


def to_srt(cues: list[Cue]) -> str:
    blocks = []
    for i, c in enumerate(sorted(cues, key=lambda c: c.start), start=1):
        blocks.append(f"{i}\n{format_ts(c.start)} --> {format_ts(c.end)}\n{c.text.strip()}\n")
    return "\n".join(blocks)


def validate(cues: list[Cue], duration: float) -> list[str]:
    """Trả về danh sách lỗi; rỗng nghĩa là hợp lệ."""
    errors = []
    ordered = sorted(cues, key=lambda c: c.start)
    for i, c in enumerate(ordered):
        if c.end <= c.start:
            errors.append(f"cue {i + 1}: end <= start")
        if c.start < 0 or c.end > duration + 1e-3:
            errors.append(f"cue {i + 1}: nằm ngoài thời lượng video")
        if not c.text.strip():
            errors.append(f"cue {i + 1}: nội dung rỗng")
        if i and c.start < ordered[i - 1].end - 1e-3:
            errors.append(f"cue {i + 1}: chồng lấn cue trước")
    return errors
