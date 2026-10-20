"""Tải video của bộ dữ liệu từ cột source_url trong metadata (Mục 3.1.1). Chạy trên máy cá nhân.

Input : data/metadata.csv (video_id, source_url, duration_sec, has_speech)
Output: <raw_videos>/<video_id>.mp4 và <raw_videos>/_download_log.csv
        (--update-metadata: điền width, height đọc bằng ffprobe vào metadata.csv)

Video đã có file hợp lệ thì bỏ qua, nên chạy lại nhiều lần để tải tiếp phần lỗi.
Cần: pip install yt-dlp, và ffmpeg trong PATH (ghép luồng hình + tiếng).

Ví dụ:
  python -m src.tools.download_videos --dry-run
  python -m src.tools.download_videos --split dev
  python -m src.tools.download_videos --split all --update-metadata
  python -m src.tools.download_videos --ids v005 v182
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from src.common.config import load_config
from src.data.collect import load_metadata, probe_video

# mp4 (H.264 + AAC) để OpenCV, decord, ffmpeg đều đọc được; tối đa 1080p cho nhẹ
FORMAT = ("bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/"
          "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b")
DURATION_TOL = 1.5  # giây; lệch hơn thì ghi cảnh báo (metadata ghi số nguyên)
LOG_COLUMNS = ["video_id", "source_url", "status", "message", "duration_sec", "width", "height", "has_audio"]


def check_file(path: Path, row) -> tuple[dict, list[str]]:
    """Đọc thông tin file bằng ffprobe và so với metadata; trả về (thông tin, danh sách cảnh báo)."""
    info = probe_video(str(path))
    warnings = []
    if abs(info["duration_sec"] - float(row.duration_sec)) > DURATION_TOL:
        warnings.append(f"dài {info['duration_sec']:.1f}s, metadata ghi {row.duration_sec}s")
    if int(row.has_speech) == 1 and not info["has_audio"]:
        warnings.append("video có lời nhưng file không có luồng âm thanh")
    return info, warnings


def find_deno() -> str | None:
    """yt-dlp bản mới cần Deno để giải mã trang YouTube (thiếu thì lỗi "The page needs to be reloaded").
    winget cài Deno vào thư mục riêng, VS Code mở từ trước chưa có trong PATH, nên tìm thêm ở đó."""
    import os
    import shutil

    found = shutil.which("deno")
    if found:
        return found
    candidates = [Path.home() / ".deno" / "bin" / "deno.exe"]
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget.is_dir():
        candidates += sorted(winget.glob("DenoLand.Deno*/deno.exe"))
    return next((str(p) for p in candidates if p.is_file()), None)


def download_one(url: str, out: Path, cookies_from_browser: str | None, cookies_file: str | None = None) -> None:
    import yt_dlp

    tmp = out.with_suffix(".part.mp4")
    opts = {
        "format": FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": str(out.with_suffix("")) + ".part.%(ext)s",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "overwrites": True,
    }
    deno = find_deno()
    if deno:
        opts["js_runtimes"] = {"deno": {"path": deno}}
    if cookies_file:
        opts["cookiefile"] = cookies_file
    elif cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    if not tmp.is_file():
        parts = sorted(out.parent.glob(out.stem + ".part.*"))
        raise RuntimeError(f"không thấy file tải về (có: {[p.name for p in parts]})")
    tmp.replace(out)


def select_rows(df: pd.DataFrame, cfg: dict, split: str, ids: list[str] | None) -> pd.DataFrame:
    if ids:
        return df[df["video_id"].isin(ids)]
    if split == "all":
        return df
    from src.data.split import read_split

    keep = set(read_split(str(Path(cfg["paths"]["splits_dir"]) / f"{split}.txt")))
    return df[df["video_id"].isin(keep)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="all", help="dev | test | all (mặc định all)")
    ap.add_argument("--ids", nargs="*", help="chỉ tải các video_id này")
    ap.add_argument("--sleep", type=float, default=2.0, help="nghỉ giữa hai lần tải (giây)")
    ap.add_argument("--cookies-from-browser", help="chrome | edge | firefox, khi YouTube đòi đăng nhập")
    # Chrome/Edge bản mới mã hóa cookie nên yt-dlp có thể không đọc được: xuất cookies.txt bằng tiện ích trình duyệt
    ap.add_argument("--cookies", help="file cookies.txt (định dạng Netscape); KHÔNG commit file này")
    ap.add_argument("--update-metadata", action="store_true", help="điền width, height vào metadata.csv")
    ap.add_argument("--dry-run", action="store_true", help="chỉ liệt kê video sẽ tải")
    args = ap.parse_args()
    # Windows console mặc định cp1252, in tiếng Việt sẽ lỗi
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config(args.config)
    meta_path = cfg["paths"]["metadata"]
    df = load_metadata(meta_path)
    rows = select_rows(df, cfg, args.split, args.ids)
    raw = Path(cfg["paths"]["raw_videos"])
    raw.mkdir(parents=True, exist_ok=True)

    todo = [r for r in rows.itertuples(index=False) if not (raw / f"{r.video_id}.mp4").is_file()]
    print(f"{len(rows)} video trong lựa chọn, {len(rows) - len(todo)} đã có file, cần tải {len(todo)}.")
    print("Deno:", find_deno() or "KHÔNG TÌM THẤY → winget install DenoLand.Deno (YouTube sẽ báo lỗi)")
    if args.dry_run:
        for r in todo:
            print(f"  {r.video_id}  {r.source_url}")
        return

    log_rows = []
    for i, r in enumerate(rows.itertuples(index=False), 1):
        out = raw / f"{r.video_id}.mp4"
        status, message = "co_san", ""
        if not out.is_file():
            try:
                download_one(r.source_url, out, args.cookies_from_browser, args.cookies)
                status = "da_tai"
            except Exception as e:  # noqa: BLE001 — ghi lỗi từng video, tải tiếp video khác
                status, message = "loi", str(e).splitlines()[0][:300]
            time.sleep(args.sleep)
        info = {}
        if out.is_file():
            try:
                info, warnings = check_file(out, r)
                if warnings:
                    status = "canh_bao" if status != "loi" else status
                    message = "; ".join(warnings)
            except Exception as e:  # noqa: BLE001
                status, message = "loi", f"ffprobe: {e}"
        log_rows.append({"video_id": r.video_id, "source_url": r.source_url, "status": status, "message": message,
                         "duration_sec": round(info.get("duration_sec", 0.0), 2) if info else "",
                         "width": info.get("width", ""), "height": info.get("height", ""),
                         "has_audio": info.get("has_audio", "")})
        print(f"[{i}/{len(rows)}] {r.video_id} {status} {message}")

    log = pd.DataFrame(log_rows, columns=LOG_COLUMNS)
    log.to_csv(raw / "_download_log.csv", index=False, encoding="utf-8-sig")
    print(log["status"].value_counts().to_string())
    print(f"Nhật ký: {raw / '_download_log.csv'}")

    if args.update_metadata:
        ok = log[log["width"] != ""].set_index("video_id")
        full = pd.read_csv(meta_path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
        for col in ("width", "height"):
            full[col] = [str(ok.at[v, col]) if v in ok.index else full.at[i, col]
                         for i, v in enumerate(full["video_id"])]
        full.to_csv(meta_path, index=False, encoding="utf-8-sig")
        print(f"Đã điền width, height cho {len(ok)} video vào {meta_path}")


if __name__ == "__main__":
    main()
