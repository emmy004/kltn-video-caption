"""Hậu xử lý văn bản do mô hình ngôn ngữ sinh ra (Mục 3.3.5, 3.4.2, 3.4.3).

Rút ra từ lần chạy thử ngày 19/10/2026: mô hình ngôn ngữ
  - bỏ bớt câu và tên địa điểm khi biên tập transcript (làm tăng WER thay vì giảm),
  - tự khai danh sách từ đã sửa không khớp với câu nó viết ra,
  - chèn emoji và hashtag vào caption, có lúc viết hai caption,
  - sinh hashtag bịa đặt và viết lẫn có dấu, không dấu.
Các hàm dưới đây kiểm soát những lỗi đó bằng quy tắc, không phụ thuộc mô hình cụ thể.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

from src.asr.normalize import normalize_for_wer

MAX_DELETION_RATIO = 0.15  # mất quá 15% số từ của transcript thì coi là mô hình đã cắt bớt lời
# Mất liền từ 2 từ trở lên cũng coi là cắt bớt: chạy thử cho thấy mô hình xóa đúng tên riêng ngắn
# ("Bầu Trắng", "Kê Gà") mà tỉ lệ từ bị mất vẫn dưới ngưỡng; bỏ lẻ một từ đệm ("thì", "nó") vẫn chấp nhận.
MAX_DELETED_SPAN = 1


@dataclass
class EditDiff:
    """So khớp từng từ giữa transcript và phụ đề (sau chuẩn hóa chữ thường, bỏ dấu câu)."""

    corrections: list[tuple[str, str]] = field(default_factory=list)  # cụm từ bị thay
    deleted: int = 0   # số từ của transcript không còn trong phụ đề
    inserted: int = 0  # số từ phụ đề có thêm
    source_words: int = 0
    max_deleted_span: int = 0  # cụm từ liền nhau dài nhất bị xóa

    @property
    def deletion_ratio(self) -> float:
        return self.deleted / self.source_words if self.source_words else 0.0


def word_diff(source: str, output: str) -> EditDiff:
    a, b = normalize_for_wer(source).split(), normalize_for_wer(output).split()
    diff = EditDiff(source_words=len(a))
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "replace":
            diff.corrections.append((" ".join(a[i1:i2]), " ".join(b[j1:j2])))
            lost = max(0, (i2 - i1) - (j2 - j1))
            diff.deleted += lost
            diff.inserted += max(0, (j2 - j1) - (i2 - i1))
            diff.max_deleted_span = max(diff.max_deleted_span, lost)
        elif op == "delete":
            diff.deleted += i2 - i1
            diff.max_deleted_span = max(diff.max_deleted_span, i2 - i1)
        elif op == "insert":
            diff.inserted += j2 - j1
    return diff


def guard_subtitle(transcript: str, subtitle: str | None, max_deletion: float = MAX_DELETION_RATIO,
                   max_span: int = MAX_DELETED_SPAN) -> tuple[str, EditDiff, bool]:
    """Trả về (phụ đề dùng được, diff, đã thay bằng transcript hay chưa).
    Phụ đề rỗng, làm mất quá max_deletion số từ, hoặc xóa liền hơn max_span từ thì dùng lại transcript gốc."""
    if not subtitle or not subtitle.strip():
        return transcript, word_diff(transcript, transcript), True
    diff = word_diff(transcript, subtitle)
    if diff.source_words >= 4 and (diff.deletion_ratio > max_deletion or diff.max_deleted_span > max_span):
        return transcript, word_diff(transcript, transcript), True
    return subtitle.strip(), diff, False


_HASHTAG = re.compile(r"#\S+")
_EMOJI = re.compile("[\U0001F000-\U0001FFFF☀-➿⬀-⯿️‍⃣]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def clean_caption(text: str, max_sentences: int = 3) -> str:
    """Bỏ hashtag và emoji khỏi caption, chỉ giữ đoạn đầu tiên, tối đa max_sentences câu."""
    text = _EMOJI.sub("", _HASHTAG.sub("", text or ""))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = " ".join((lines[0] if lines else "").split())
    sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
    return " ".join(sentences[:max_sentences]).strip(" ,;:")


def fold_vietnamese(text: str) -> str:
    """Bỏ dấu tiếng Việt: 'Bánh Canh Đà Nẵng' -> 'Banh Canh Da Nang'."""
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def clean_hashtags(tags, max_tags: int = 10) -> list[str]:
    """Chuẩn hóa hashtag về một kiểu: '#' + chữ thường không dấu viết liền; bỏ trùng; tối đa max_tags."""
    if isinstance(tags, str):
        tags = tags.replace(",", " ").split()
    out, seen = [], set()
    for t in tags or []:
        body = re.sub(r"[^a-z0-9]", "", fold_vietnamese(str(t)).lower())
        if len(body) >= 2 and body not in seen:
            seen.add(body)
            out.append("#" + body)
    return out[:max_tags]
