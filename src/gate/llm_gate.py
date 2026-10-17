"""Cổng mô hình ngôn ngữ cho khoảng lặng (Mục 3.3.4). Chạy trên Kaggle/Colab cùng Vistral.

Vistral nhận [VISUAL] = Vi và [SPEECH_CONTEXT] = Tctx qua mẫu non_speech.yaml,
trả về "needed". Điều kiện d_min vẫn áp dụng trước, giống cổng độ tương đồng.
"""

from __future__ import annotations

from src.common.schema import Segment
from src.gate.similarity import GateDecision


def precheck(seg: Segment, d_min: float) -> GateDecision | None:
    """Quyết định được ngay mà không cần gọi LLM; None nghĩa là phải hỏi LLM."""
    if not seg.is_gap:
        return GateDecision(seg.idx, keep=True, reason="not_gap")
    if seg.duration < d_min:
        return GateDecision(seg.idx, keep=False, reason="too_short")
    return None


def decide_from_llm(seg: Segment, needed: bool | None) -> GateDecision:
    keep = bool(needed)
    return GateDecision(seg.idx, keep=keep, reason="new_info" if keep else "redundant")
