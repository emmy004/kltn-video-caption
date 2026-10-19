"""Test chọn video và kiểm tra file sau khi tải (không gọi mạng)."""

from types import SimpleNamespace

import pandas as pd

from src.tools import download_videos as dv


def _meta():
    return pd.DataFrame({"video_id": ["v001", "v002", "v141"], "source_url": ["u1", "u2", "u3"],
                         "duration_sec": [28, 51, 15], "has_speech": [1, 1, 0]})


def test_select_rows_by_split_and_ids(tmp_path):
    (tmp_path / "dev.txt").write_text("﻿v002\nv141\n", encoding="utf-8")
    cfg = {"paths": {"splits_dir": str(tmp_path)}}
    assert list(dv.select_rows(_meta(), cfg, "dev", None)["video_id"]) == ["v002", "v141"]
    assert list(dv.select_rows(_meta(), cfg, "all", None)["video_id"]) == ["v001", "v002", "v141"]
    assert list(dv.select_rows(_meta(), cfg, "dev", ["v001"])["video_id"]) == ["v001"]


def test_check_file_warns_on_duration_and_missing_audio(monkeypatch):
    info = {"duration_sec": 33.0, "width": 1080, "height": 1920, "has_audio": False}
    monkeypatch.setattr(dv, "probe_video", lambda path: info)
    _, warnings = dv.check_file("x.mp4", SimpleNamespace(duration_sec=28, has_speech=1))
    assert len(warnings) == 2
    _, warnings = dv.check_file("x.mp4", SimpleNamespace(duration_sec=33, has_speech=0))
    assert warnings == []
