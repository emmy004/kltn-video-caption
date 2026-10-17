"""Các cấu hình thí nghiệm (Mục 3.6.2, 3.6.5). Chọn bằng --variant trên dòng lệnh.

Mỗi variant ghi ra results/cache/<video_id>/fusion.<variant>.json, dùng chung asr.json và visual.json.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GateMode = Literal["always", "similarity", "llm"]


@dataclass(frozen=True)
class FusionVariant:
    name: str
    use_transcript: bool = True
    use_visual: bool = True
    # Hiệu chỉnh transcript: "raw" = không qua LLM, "text" = LLM chỉ nhận Ti, "visual" = Ti + Vi
    correction: Literal["raw", "text", "visual"] = "visual"
    gate: GateMode = "similarity"


VARIANTS: dict[str, FusionVariant] = {
    # Hệ thống đầy đủ (demo, khảo sát người dùng): T + V, hiệu chỉnh có hình ảnh, cổng độ tương đồng
    "full": FusionVariant("full"),
    # Ablation (Mục 3.6.2) — đo caption (dùng toàn bộ Vi) nên không phụ thuộc cổng khoảng lặng
    "ablation_t": FusionVariant("ablation_t", use_visual=False, correction="text", gate="always"),
    "ablation_v": FusionVariant("ablation_v", use_transcript=False, gate="always"),
    "ablation_tv": FusionVariant("ablation_tv", gate="always"),
    # Bộ quyết định mô tả bổ sung (Mục 3.6.5)
    "gate_always": FusionVariant("gate_always", gate="always"),
    "gate_similarity": FusionVariant("gate_similarity", gate="similarity"),
    "gate_llm": FusionVariant("gate_llm", gate="llm"),
    # Hiệu chỉnh transcript (Mục 3.6.5) — đo WER nên không phụ thuộc cổng khoảng lặng
    "corr_raw": FusionVariant("corr_raw", correction="raw", gate="always"),
    "corr_text": FusionVariant("corr_text", correction="text", gate="always"),
    "corr_visual": FusionVariant("corr_visual", correction="visual", gate="always"),
}
