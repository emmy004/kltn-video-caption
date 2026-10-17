"""Chuẩn hóa transcript tiếng Việt (Mục 3.1.5). Chạy trên máy cá nhân.

Dùng chung cho transcript hệ thống VÀ transcript tham chiếu trước khi tính WER,
để hai phía được chuẩn hóa giống nhau.
"""

from __future__ import annotations

import re
import unicodedata

FILLERS = {"ừm", "ừ", "à", "ờ", "ơ", "um", "uh", "hmm"}
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def remove_fillers(text: str) -> str:
    return " ".join(w for w in text.split() if w.lower().strip(".,!?") not in FILLERS)


def collapse_repeats(text: str) -> str:
    """Bỏ từ lặp liền nhau do nói vấp: 'thì thì' → 'thì'."""
    out: list[str] = []
    for w in text.split():
        if not out or out[-1].lower() != w.lower():
            out.append(w)
    return " ".join(out)


def normalize_display(text: str) -> str:
    """Bản dùng làm Ti cho prompt: giữ dấu câu, bỏ từ đệm, gộp khoảng trắng."""
    text = nfc(text)
    text = remove_fillers(text)
    text = collapse_repeats(text)
    return _SPACES.sub(" ", text).strip()


def normalize_for_wer(text: str) -> str:
    """Bản dùng để tính WER: chữ thường, bỏ dấu câu, NFC. Đơn vị = âm tiết (tách theo khoảng trắng).
    Ghi rõ lựa chọn này ở Mục 4.2."""
    text = nfc(text).lower()
    text = _PUNCT.sub(" ", text)
    text = remove_fillers(text)
    return _SPACES.sub(" ", text).strip()
