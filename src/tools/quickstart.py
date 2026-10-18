"""Chuẩn bị một lần chạy thử nhanh trên vài video (ví dụ trên Kaggle).

Từ một thư mục chứa file .mp4, tạo cấu trúc dữ liệu mà pipeline cần:
  <data-root>/raw_videos/<video_id>.mp4   (cắt còn 60 giây nếu dài hơn)
  <data-root>/metadata.csv                 (thời lượng, độ phân giải đọc bằng ffprobe)
  <data-root>/splits/dev.txt               (tất cả video)
  <config-out>                             (configs/default.yaml với đường dẫn trỏ về data-root)

Tên file dạng v0001.mp4 được giữ làm video_id; tên khác được đặt lại thành q001, q002, ...
Chủ đề và has_speech lấy từ --meta (CSV có cột filename hoặc video_id, topic, has_speech) nếu có;
không có thì topic = "vlog", has_speech = 1 (chỉ để chạy thử, KHÔNG dùng cho đánh giá).

Ví dụ:
  python -m src.tools.quickstart --videos /kaggle/input/kltn-thu --data-root /kaggle/working/data \
      --config-out /kaggle/working/run.yaml --asr-compute-type float16
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from src.data.collect import MAX_DURATION, probe_video

ID_PATTERN = re.compile(r"^v\d{4}$")


def _read_meta(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    key = "filename" if "filename" in df.columns else "video_id"
    return {Path(r[key]).stem: r for r in df.to_dict("records")}


def prepare(videos_dir: str, data_root: str, meta_csv: str | None = None, limit: int | None = None) -> pd.DataFrame:
    root = Path(data_root)
    raw = root / "raw_videos"
    raw.mkdir(parents=True, exist_ok=True)
    (root / "splits").mkdir(parents=True, exist_ok=True)
    meta = _read_meta(meta_csv)

    files = sorted(p for p in Path(videos_dir).rglob("*") if p.suffix.lower() == ".mp4")
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"Không tìm thấy file .mp4 nào trong {videos_dir}")

    rows = []
    for i, src in enumerate(files, start=1):
        vid = src.stem if ID_PATTERN.match(src.stem) else f"q{i:03d}"
        dst = raw / f"{vid}.mp4"
        info = probe_video(str(src))
        if info["duration_sec"] > MAX_DURATION:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-t", str(int(MAX_DURATION)),
                            "-c", "copy", str(dst)], check=True)
            info = probe_video(str(dst))
        else:
            shutil.copyfile(src, dst)
        m = meta.get(src.stem) or meta.get(vid) or {}
        rows.append({
            "video_id": vid, "source_url": m.get("source_url", src.name), "platform": m.get("platform", "youtube_shorts"),
            "topic": m.get("topic") or "vlog", "has_speech": int(m.get("has_speech") or 1),
            "duration_sec": round(info["duration_sec"], 2), "width": info["width"], "height": info["height"],
            "collected_by": m.get("collected_by", "quickstart"), "collected_date": m.get("collected_date", ""),
        })
        print(f"{src.name} -> {vid}.mp4 ({info['duration_sec']:.1f}s, {info['width']}x{info['height']},"
              f" âm thanh: {'có' if info['has_audio'] else 'KHÔNG'})")

    df = pd.DataFrame(rows)
    df.to_csv(root / "metadata.csv", index=False, encoding="utf-8")
    (root / "splits" / "dev.txt").write_text("\n".join(df["video_id"]) + "\n", encoding="utf-8")
    return df


def write_config(base_config: str, data_root: str, out_path: str, asr_compute_type: str | None,
                 asr_device: str | None, fusion_model: str | None = None) -> dict:
    cfg = yaml.safe_load(Path(base_config).read_text(encoding="utf-8"))
    root = Path(data_root).as_posix()
    cfg["paths"]["data_root"] = root
    cfg["paths"]["metadata"] = f"{root}/metadata.csv"
    cfg["paths"]["splits_dir"] = f"{root}/splits"
    if asr_compute_type:
        cfg["asr"]["compute_type"] = asr_compute_type
    if asr_device:
        cfg["asr"]["device"] = asr_device
    if fusion_model:  # chỉ để chạy thử khi chưa có quyền tải Vistral; không dùng cho kết quả báo cáo
        cfg["fusion"]["model"] = fusion_model
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True, help="thư mục chứa file .mp4 (tìm cả thư mục con)")
    p.add_argument("--data-root", required=True)
    p.add_argument("--config-out", required=True)
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--meta", help="CSV tùy chọn: filename|video_id, topic, has_speech, ...")
    p.add_argument("--limit", type=int, help="chỉ lấy N video đầu tiên")
    p.add_argument("--asr-compute-type", help="vd float16 trên Kaggle/Colab")
    p.add_argument("--asr-device", help="cuda | cpu")
    p.add_argument("--fusion-model", help="đổi LLM tạm thời (mặc định Vistral-7B-Chat trong config)")
    args = p.parse_args()

    df = prepare(args.videos, args.data_root, args.meta, args.limit)
    write_config(args.base_config, args.data_root, args.config_out, args.asr_compute_type, args.asr_device,
                 args.fusion_model)
    print(f"\n{len(df)} video sẵn sàng. Config: {args.config_out}")
    if not args.meta:
        print("Chưa có --meta: topic='vlog', has_speech=1 cho mọi video (chỉ dùng chạy thử).")


if __name__ == "__main__":
    main()
