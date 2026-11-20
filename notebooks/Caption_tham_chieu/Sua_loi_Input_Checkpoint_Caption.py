# Dán toàn bộ đoạn này vào một ô code mới, chạy trước khi chạy lại ô 2.
import json
import zipfile
from pathlib import Path

def checkpoint_input(split, pattern):
    matches = list(INPUT.rglob(pattern))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Có nhiều ZIP, chọn đường dẫn cụ thể: {matches}")
    ids = set((data_root / "splits" / f"{split}.txt").read_text(encoding="utf-8-sig").split())
    files = {}
    for asr in INPUT.rglob("asr.json"):
        vid = asr.parent.name
        segments = asr.with_name("segments.json")
        if vid not in ids or "candidates" in asr.parts or not segments.is_file():
            continue
        pair = (segments, asr)
        if vid in files and any(
            json.loads(a.read_text(encoding="utf-8-sig")) != json.loads(b.read_text(encoding="utf-8-sig"))
            for a, b in zip(files[vid], pair)
        ):
            raise ValueError(f"{vid}: nhiều bản cache khác nhau; chọn đúng dataset Input.")
        files[vid] = pair
    if ids - files.keys():
        raise ValueError(f"Input chưa đủ cache {split}; thiếu {len(ids-files.keys())} video. Cần Add Input dataset kết quả.")
    out = Path("/kaggle/working") / f"checkpoint_caption_{split}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for vid, pair in sorted(files.items()):
            for path in pair:
                archive.write(path, f"cache/{vid}/{path.name}")
    return out

DEV_CHECKPOINT = checkpoint_input("dev", "dev40_checkpoint*.zip")
TEST_CHECKPOINT = checkpoint_input("test", "bang_4_1_checkpoint_160*.zip")
print("DEV_CHECKPOINT =", DEV_CHECKPOINT)
print("TEST_CHECKPOINT =", TEST_CHECKPOINT)
