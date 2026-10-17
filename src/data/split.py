"""Chia tập dev/test phân tầng theo topic và has_speech (Mục 3.6.5). Chạy trên máy cá nhân.

Input : data/metadata.csv
Output: data/splits/dev.txt, data/splits/test.txt (mỗi dòng một video_id)
Tập test chỉ chạy MỘT lần ở cuối; mọi tham số chọn trên dev.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def stratified_split(df: pd.DataFrame, dev_size: int, seed: int) -> tuple[list[str], list[str]]:
    """Lấy dev theo tỉ lệ của từng nhóm (topic, has_speech), phần còn lại là test."""
    frac = dev_size / len(df)
    dev = (
        df.groupby(["topic", "has_speech"], group_keys=False)
        .apply(lambda g: g.sample(n=max(1, round(len(g) * frac)), random_state=seed))
    )
    test = df.drop(dev.index)
    return sorted(dev["video_id"]), sorted(test["video_id"])


def write_splits(dev: list[str], test: list[str], out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev.txt").write_text("\n".join(dev) + "\n", encoding="utf-8")
    (out / "test.txt").write_text("\n".join(test) + "\n", encoding="utf-8")


def read_split(path: str) -> list[str]:
    # utf-8-sig: bỏ BOM nếu file được tạo bằng Notepad/Excel/PowerShell trên Windows
    text = Path(path).read_text(encoding="utf-8-sig")
    return [line.strip() for line in text.splitlines() if line.strip()]
