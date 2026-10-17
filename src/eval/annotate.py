"""Xuất file mẫu cho người gán nhãn (định dạng: docs/ANNOTATION.md).

KHÔNG BAO GIỜ ghi đè file đã có — tránh mất công gán nhãn. File đã tồn tại thì ghi
<tên>.new.csv bên cạnh để người gán nhãn tự đối chiếu phần mới.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.eval.loaders import VideoData


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path if not path.exists() else path.with_suffix(".new.csv")
    df.to_csv(target, index=False, encoding="utf-8-sig")  # BOM để Excel hiển thị đúng tiếng Việt
    return target


def export_templates(videos: dict[str, VideoData], has_speech: dict[str, int], out_dir: str) -> list[Path]:
    out = Path(out_dir)
    written = []

    rows = [{"video_id": v, "transcript": d.raw_transcript()}
            for v, d in videos.items() if has_speech.get(v) == 1]
    written.append(_write(pd.DataFrame(rows, columns=["video_id", "transcript"]), out / "ref_transcripts.csv"))

    rows = [{"video_id": v, "caption_1": "", "caption_2": ""} for v in videos]
    written.append(_write(pd.DataFrame(rows, columns=["video_id", "caption_1", "caption_2"]),
                          out / "ref_captions.csv"))

    rows = [{"video_id": v, "start": round(s.start, 2), "end": round(s.end, 2), "description": ""}
            for v, d in videos.items() if has_speech.get(v) == 0
            for s in d.segments if s.type == "non_speech"]
    written.append(_write(pd.DataFrame(rows, columns=["video_id", "start", "end", "description"]),
                          out / "ref_scenes.csv"))

    rows = []
    for v, d in videos.items():
        vis = d.visuals
        for _, s, ctx in d.gaps():
            rows.append({"video_id": v, "segment_idx": s.idx, "start": round(s.start, 2),
                         "end": round(s.end, 2), "speech_context": ctx, "visual": vis.get(s.idx, ""),
                         "label_a": "", "label_b": "", "gold": ""})
    cols = ["video_id", "segment_idx", "start", "end", "speech_context", "visual", "label_a", "label_b", "gold"]
    written.append(_write(pd.DataFrame(rows, columns=cols), out / "gap_labels.csv"))

    rows = []
    for v, d in videos.items():
        f = d.fusion("corr_visual")
        if not f:
            continue
        t, vis = d.transcripts, d.visuals
        for o in f["segments"]:
            for c in o.get("corrections") or []:
                if c["original"] != c["corrected"]:
                    rows.append({"video_id": v, "segment_idx": o["segment_idx"], "original": c["original"],
                                 "corrected": c["corrected"], "transcript": t.get(o["segment_idx"], ""),
                                 "visual": vis.get(o["segment_idx"], ""), "verdict": ""})
    cols = ["video_id", "segment_idx", "original", "corrected", "transcript", "visual", "verdict"]
    written.append(_write(pd.DataFrame(rows, columns=cols), out / "corrections_review.csv"))
    return written
