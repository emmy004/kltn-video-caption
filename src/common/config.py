"""Nạp file cấu hình YAML, cho phép ghi đè bằng biến môi trường KLTN_DATA_ROOT."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    # Trên Colab đặt KLTN_DATA_ROOT=/content/drive/MyDrive/... để dùng dữ liệu trên Drive
    root = os.environ.get("KLTN_DATA_ROOT")
    if root:
        cfg["paths"]["data_root"] = root
    base = Path(cfg["paths"]["data_root"])
    for key in ("raw_videos", "blurred_videos", "audio", "frames", "cache", "outputs",
                "annotations", "results"):
        cfg["paths"][key] = str(base / cfg["paths"][key])
    return cfg
