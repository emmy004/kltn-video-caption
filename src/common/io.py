"""Đọc/ghi cache JSON cho từng video và từng bước."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STAGES = ("segments", "asr", "visual", "fusion")


def cache_path(cache_dir: str | Path, video_id: str, stage: str, variant: str | None = None) -> Path:
    """results/cache/<video_id>/<stage>[.<variant>].json

    variant dùng cho các cấu hình thí nghiệm, ví dụ fusion.ablation_tv.json.
    """
    name = stage if variant is None else f"{stage}.{variant}"
    return Path(cache_dir) / video_id / f"{name}.json"


def save_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)  # ghi nguyên tử, tránh file hỏng khi Colab ngắt giữa chừng


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def exists(path: str | Path) -> bool:
    return Path(path).is_file()
