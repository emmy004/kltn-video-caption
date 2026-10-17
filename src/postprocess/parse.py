"""Phân tích JSON từ đầu ra LLM, thử lại khi sai định dạng (Mục 3.4.4). Chạy trên máy cá nhân."""

from __future__ import annotations

import json
import re
from typing import Callable

_JSON_BLOCK = re.compile(r"\{.*\}", flags=re.DOTALL)

FORMAT_REMINDER = "Câu trả lời trước không đúng định dạng. Chỉ trả về đúng MỘT đối tượng JSON, không giải thích."


def extract_json(text: str, required: tuple[str, ...]) -> dict | None:
    """Lấy đối tượng JSON đầu tiên trong text; None nếu không parse được hoặc thiếu trường bắt buộc."""
    match = _JSON_BLOCK.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or any(k not in data for k in required):
        return None
    return data


def generate_json(generate: Callable[[list[dict]], str], messages: list[dict],
                  required: tuple[str, ...], max_retries: int = 2) -> tuple[dict | None, int]:
    """Gọi LLM, nếu sai định dạng thì gửi lại kèm nhắc nhở. Trả về (data, số lần thử lại)."""
    msgs = list(messages)
    for attempt in range(max_retries + 1):
        out = generate(msgs)
        data = extract_json(out, required)
        if data is not None:
            return data, attempt
        msgs = msgs + [{"role": "assistant", "content": out}, {"role": "user", "content": FORMAT_REMINDER}]
    return None, max_retries
