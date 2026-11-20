"""Chuẩn bị bộ viết caption tham chiếu, chia 100 video/người và ghép CSV đã duyệt."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import shutil
import subprocess
import zipfile
from contextlib import ExitStack
from pathlib import Path

PEOPLE = ("long", "dat")
TOPICS = ("am_thuc", "du_lich", "vlog", "giao_duc")
FIELDS = ("video_id", "split", "topic", "has_speech", "assigned_to", "batch", "source_url",
          "caption_1", "caption_2", "reviewer", "reviewed", "caption_source", "notes")
RULES = """# Quy tắc viết caption tham chiếu

Mỗi người phụ trách 100 video, mỗi chủ đề 25 video. Mỗi video có hai caption tham chiếu
do người phụ trách viết hoặc chỉnh từ bản nháp AI. Cách chia này có một người duyệt mỗi video.

1. Mỗi caption gồm 1–2 câu tiếng Việt, thường khoảng 20–50 từ. Video ngắn có thể ít hơn.
2. Nêu nội dung chính của toàn video, gồm đối tượng, hành động hoặc thông điệp chính.
3. Chỉ dùng thông tin có căn cứ trong hình ảnh hoặc lời thoại. Kiểm tra video đầy đủ trước khi duyệt.
4. Giữ tên riêng và số liệu khi xác nhận được. Chỗ chưa rõ dùng cách mô tả chung và ghi notes.
5. Văn phong tự nhiên, trung tính, có dấu. Tránh thêm lời quảng cáo, cảm nhận hoặc lời kêu gọi.
6. Không emoji hoặc hashtag trong caption. Giữ mỗi caption trong một ô CSV.
7. Với video không lời, tóm tắt diễn biến hình ảnh. Transcript của nhạc nền cần được phân biệt.
8. caption_1 và caption_2 có cùng nội dung đúng, khác cách diễn đạt.
9. Dùng video gốc, khung hình và transcript làm căn cứ. Caption của hệ thống đang được chấm
   và tiêu đề tác giả được tách khỏi gói tham khảo để giảm ảnh hưởng đến đáp án.
10. reviewed=1 nghĩa là người phụ trách đã xem video và xác nhận nội dung.
    Điền reviewer và caption_source, ví dụ AI_assisted_human_review hoặc human_written.

Khung hình được trích mẫu theo thời gian. Transcript và SRT trong gói có thể còn lỗi nhận dạng.
Các gói này chuẩn bị dữ liệu cho công cụ AI do mỗi người chọn; caption nháp được điền vào CSV.
Khi đưa gói vào AI, có thể yêu cầu tạo nháp cho cả 20 video, rồi kiểm tra từng video.
"""
PROMPT = """Bạn hỗ trợ viết caption tham chiếu cho một video.

Hãy đọc quy_tac_caption.md và xem contact_sheet.jpg cùng transcript.txt.
Viết hai caption tiếng Việt, mỗi caption 1–2 câu, thường 20–50 từ, có thể ngắn hơn nếu video ngắn.
Tóm tắt nội dung chính và chỉ sử dụng chi tiết có căn cứ trong hình ảnh hoặc lời thoại.
Hai caption cùng đúng nội dung, khác cách diễn đạt.
Không tự suy đoán tên món, địa danh, nguyên liệu, số liệu hoặc tên người.
Nếu khung hình và transcript mâu thuẫn, diễn đạt trung tính và ghi rõ vấn đề trong notes.
Không emoji, hashtag hoặc lời quảng cáo. Giữ video_id trong câu trả lời.
Trả về JSON với video_id, caption_1, caption_2, notes.
Đây là bản nháp để người phụ trách kiểm tra lại bằng video đầy đủ.
"""


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def make_assignment(data_root, seed=42):
    data = Path(data_root)
    rows = read_csv(data / "metadata.csv")
    by_id = {r["video_id"]: r for r in rows}
    if len(rows) != 200 or len(by_id) != 200:
        raise ValueError("Metadata cần đúng 200 video_id khác nhau.")
    splits = {name: (data / "splits" / f"{name}.txt").read_text(encoding="utf-8-sig").split()
              for name in ("dev", "test")}
    if (len(splits["dev"]) != 40 or len(set(splits["dev"])) != 40
            or len(splits["test"]) != 160 or len(set(splits["test"])) != 160
            or set(splits["dev"]) & set(splits["test"])
            or set(splits["dev"] + splits["test"]) != set(by_id)):
        raise ValueError("Cần phân chia dev=40, test=160, đủ ID và không giao nhau.")
    rng = random.Random(seed)
    result = []
    groups = {(person, topic, split): [] for person in PEOPLE for topic in TOPICS for split in splits}
    for t, topic in enumerate(TOPICS):
        for split in ("dev", "test"):
            for speech in (1, 0):
                ids = sorted(v for v in splits[split] if by_id[v]["topic"] == topic
                             and by_id[v]["has_speech"].strip() == str(speech))
                expected = (7 if speech else 3) if split == "dev" else (28 if speech else 12)
                if len(ids) != expected:
                    raise ValueError(f"Nhóm {topic}/{split}/{speech} cần {expected} video.")
                rng.shuffle(ids)
                if split == "test":
                    take = len(ids) // 2
                else:
                    take = (4 if t % 2 == 0 else 3) if speech else (1 if t % 2 == 0 else 2)
                groups[("long", topic, split)].extend(ids[:take])
                groups[("dat", topic, split)].extend(ids[take:])
    for person in PEOPLE:
        for topic in TOPICS:
            for split in ("dev", "test"):
                rng.shuffle(groups[(person, topic, split)])
        for batch in range(1, 6):
            for topic in TOPICS:
                selected = [(groups[(person, topic, "dev")][batch - 1], "dev")]
                selected += [(vid, "test") for vid in groups[(person, topic, "test")][(batch-1)*4:batch*4]]
                for vid, split in selected:
                    r = by_id[vid]
                    result.append(dict(video_id=vid, split=split, topic=topic, has_speech=r["has_speech"],
                                       assigned_to=person, batch=str(batch), source_url=r["source_url"]))
    return result


def assignment_hash(rows):
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_assignment(rows, out):
    out = Path(out)
    path = out / "phan_cong_200_video.csv"
    if path.exists() and read_csv(path) != rows:
        raise ValueError("Danh sách phân công đã thay đổi. Dùng thư mục đầu ra mới.")
    write_csv(path, rows, tuple(rows[0]))
    write_text(out / "quy_tac_caption.md", RULES)
    return path


def resolve_checkpoint(input_root, ids, out_dir, override=None, pattern=None):
    """Nhận ZIP nguyên gốc hoặc đóng lại thư mục cache được Kaggle giải nén."""
    input_root = Path(input_root)
    ids = set(ids)
    if override:
        chosen = Path(override)
        if chosen.is_file():
            if not zipfile.is_zipfile(chosen):
                raise ValueError(f"Checkpoint cần là ZIP hoặc thư mục cache: {chosen}")
            return chosen
        if not chosen.is_dir():
            raise FileNotFoundError(chosen)
        search_root = chosen
    else:
        matches = sorted(input_root.rglob(pattern)) if pattern else []
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Có nhiều ZIP checkpoint. Điền đường dẫn cụ thể: {matches}")
        search_root = input_root
    found = {}
    for asr in search_root.rglob("asr.json"):
        vid = asr.parent.name
        if vid not in ids or "candidates" in asr.relative_to(search_root).parts:
            continue
        segments = asr.with_name("segments.json")
        if not segments.is_file():
            continue
        pair = (segments, asr)
        if vid in found:
            previous = found[vid]
            if any(json.loads(a.read_text(encoding="utf-8-sig")) != json.loads(b.read_text(encoding="utf-8-sig"))
                   for a, b in zip(previous, pair)):
                raise ValueError(f"{vid}: nhiều bản cache khác nhau. Điền thư mục checkpoint cụ thể.")
        found[vid] = pair
    missing = ids - set(found)
    if missing:
        visible = [str(p.relative_to(input_root)) for p in input_root.iterdir()]
        raise FileNotFoundError(
            f"Chưa tìm đủ cache của {len(ids)} video, thiếu {len(missing)} ID, ví dụ {sorted(missing)[:5]}. "
            f"Cần gắn dataset checkpoint hoặc chọn đúng phiên bản. Input hiện có: {visible}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / f"checkpoint_repacked_{len(ids)}.zip"
    temp = destination.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for vid in sorted(ids):
            for source in found[vid]:
                archive.write(source, f"cache/{vid}/{source.name}")
    temp.replace(destination)
    return destination


class Sources:
    def __init__(self, checkpoint_paths, transcripts=None):
        self.paths = [Path(p) for p in checkpoint_paths]
        self.transcripts_path = Path(transcripts) if transcripts else None
        references = read_csv(transcripts) if transcripts else []
        self.references = {r["video_id"]: r for r in references}
        if len(self.references) != len(references):
            raise ValueError("CSV transcript có video_id trùng nhau.")

    def __enter__(self):
        self.stack = ExitStack()
        try:
            self.archives = [self.stack.enter_context(zipfile.ZipFile(p)) for p in self.paths]
        except BaseException:
            self.stack.close()
            raise
        self.names = [set(a.namelist()) for a in self.archives]
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def json(self, vid, stage):
        found = []
        for archive, names in zip(self.archives, self.names):
            for name in (f"data/cache/{vid}/{stage}.json", f"cache/{vid}/{stage}.json"):
                if name in names:
                    found.append(archive.read(name))
        if not found:
            raise FileNotFoundError(f"Thiếu {stage}.json của {vid}. Gắn checkpoint dev và test.")
        documents = [json.loads(raw) for raw in found]
        if any(doc != documents[0] for doc in documents[1:]):
            raise ValueError(f"Các checkpoint có cache khác nhau cho {vid}/{stage}. Chọn đúng bản.")
        return documents[0]

    def transcript(self, row):
        if row["has_speech"] == "0":
            return "", "metadata_non_speech", []
        vid = row["video_id"]
        segments = self.json(vid, "segments")
        asr = self.json(vid, "asr")
        timeline = {s["idx"]: s for s in segments["segments"]}
        cues = []
        texts = []
        for r in asr["results"]:
            seg = timeline[r["segment_idx"]]
            text = (r.get("raw_text") or r.get("norm_text") or "").strip()
            if text:
                cues.append((seg["start"], seg["end"], text))
                texts.append(text)
        ref = self.references.get(vid)
        if ref and ref.get("transcript", "").strip():
            provenance = "CSV tham khảo"
            if ref.get("audio_verified") == "1":
                provenance += "; audio_verified=1 do người cung cấp xác nhận"
            elif ref.get("reviewed") == "1":
                provenance += "; đã gắn reviewed=1, chưa xác nhận đối chiếu âm thanh"
            else:
                provenance += "; chưa xác nhận đối chiếu âm thanh"
            return ref["transcript"].strip(), provenance, cues
        note = "Whisper ASR; cần đối chiếu âm thanh"
        if not texts:
            note = "Whisper ASR chưa nhận được lời thoại; cần nghe trực tiếp video khi viết caption"
        return " ".join(texts), note, cues


def timestamp(seconds):
    millis = round(seconds * 1000)
    hours, rest = divmod(millis, 3600000)
    minutes, rest = divmod(rest, 60000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"


def duration(video, ffmpeg, ffprobe=None):
    if ffprobe:
        value = subprocess.check_output([str(ffprobe), "-v", "error", "-show_entries", "format=duration",
                                        "-of", "default=nw=1:nk=1", str(video)], text=True)
        seconds = float(value.strip())
    else:
        result = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(video)], capture_output=True, text=True)
        match = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", result.stderr)
        if not match:
            raise ValueError(f"Không đọc được thời lượng {video}.")
        h, m, s = match.groups()
        seconds = int(h)*3600 + int(m)*60 + float(s)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Thời lượng không hợp lệ: {video}.")
    return seconds


def contact_sheet(video, destination, seconds, ffmpeg, frame_count=6):
    from PIL import Image, ImageDraw

    tile_w, tile_h = 320, 600
    sheet = Image.new("RGB", (tile_w*3, tile_h*math.ceil(frame_count/3)), "white")
    draw = ImageDraw.Draw(sheet)
    times = [seconds*(i+0.5)/frame_count for i in range(frame_count)]
    for i, t in enumerate(times):
        raw = subprocess.check_output([
            str(ffmpeg), "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1",
            "-vf", "scale=320:560:force_original_aspect_ratio=decrease",
            "-f", "image2pipe", "-vcodec", "png", "-",
        ])
        with Image.open(io.BytesIO(raw)) as frame:
            x, y = (i % 3)*tile_w, (i // 3)*tile_h
            sheet.paste(frame.convert("RGB"), (x + (tile_w-frame.width)//2, y+30))
            draw.text((x+8, y+8), f"{video.stem} | frame {i+1} | {t:.2f}s", fill="black")
    temp = destination.with_suffix(".tmp.jpg")
    sheet.save(temp, format="JPEG", quality=92)
    temp.replace(destination)
    return times


def prepare_batch(data_root, assignments, person, batch, sources, out, ffmpeg="ffmpeg", ffprobe=None):
    if person not in PEOPLE or batch not in range(1, 6):
        raise ValueError("Người phụ trách là long/dat, đợt từ 1 đến 5.")
    selected = [r for r in assignments if r["assigned_to"] == person and r["batch"] == str(batch)]
    if len(selected) != 20:
        raise ValueError("Mỗi đợt cần đúng 20 video.")
    out = Path(out)
    save_assignment(assignments, out)
    folder = out / f"caption_{person}_batch{batch:02d}"
    folder.mkdir(exist_ok=True)
    work_csv = folder / f"caption_{person}_batch{batch:02d}.csv"
    expected_rows = [{**r, "caption_1": "", "caption_2": "", "reviewer": "", "reviewed": "0",
                      "caption_source": "", "notes": ""} for r in selected]
    if work_csv.exists():
        existing = read_csv(work_csv)
        protected = tuple(selected[0])
        if ([{k: r.get(k) for k in protected} for r in existing] != selected):
            raise ValueError("CSV đang có không khớp phân công. Dùng thư mục mới.")
    else:
        write_csv(work_csv, expected_rows, FIELDS)
    write_text(folder / "quy_tac_caption.md", RULES)
    write_text(folder / "prompt_chung.txt", PROMPT)
    write_csv(folder / "phan_cong_200_video.csv", assignments, tuple(assignments[0]))
    for index, row in enumerate(selected, 1):
        vid = row["video_id"]
        video = Path(data_root) / "raw_videos" / f"{vid}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        transcript, source_note, cues = sources.transcript(row)
        seconds = duration(video, ffmpeg, ffprobe)
        data = dict(video_id=vid, split=row["split"], topic=row["topic"], has_speech=row["has_speech"],
                    source_url=row["source_url"], transcript=transcript, transcript_source=source_note,
                    raw_video_size=video.stat().st_size, raw_video_mtime_ns=video.stat().st_mtime_ns,
                    duration=seconds, frame_count=6)
        fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        target = folder / vid
        target.mkdir(exist_ok=True)
        manifest = target / "source.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if previous["fingerprint"] != fingerprint:
                raise ValueError(f"{vid}: dữ liệu tham khảo thay đổi. Dùng thư mục đầu ra mới.")
        if not manifest.exists() or not (target / "contact_sheet.jpg").is_file():
            times = contact_sheet(video, target / "contact_sheet.jpg", seconds, ffmpeg)
            data.update(fingerprint=fingerprint, frame_times=times)
            write_text(manifest, json.dumps(data, ensure_ascii=False, indent=2))
        note = f"Video: {vid}\nNguồn transcript: {source_note}\n\n"
        if row["has_speech"] == "0":
            note += "Transcript để trống theo nhãn video không lời. Xem hình ảnh và video gốc để viết caption.\n"
        else:
            note += transcript + "\n"
        write_text(target / "transcript.txt", note)
        srt = "\n\n".join(f"{i}\n{timestamp(a)} --> {timestamp(b)}\n{text}"
                          for i, (a, b, text) in enumerate(cues, 1))
        write_text(target / "asr_tham_khao.srt", srt + ("\n" if srt else ""))
        write_text(target / "prompt.txt", PROMPT + f"\nvideo_id = {vid}\n")
        print(f"{person} đợt {batch}: {index}/20 — {vid}", flush=True)
    destination = out / f"caption_{person}_batch{batch:02d}.zip"
    temp = destination.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and ".tmp" not in p.name:
                archive.write(p, p.relative_to(folder))
    temp.replace(destination)
    return destination


def merge_reviews(assignments, paths, out, required_captions=2, person=None):
    if required_captions not in (1, 2):
        raise ValueError("Số caption yêu cầu là 1 hoặc 2.")
    if person is not None and person not in PEOPLE:
        raise ValueError("Người phụ trách là long hoặc dat.")
    expected = {r["video_id"]: r for r in assignments if person is None or r["assigned_to"] == person}
    if len(expected) != (100 if person else 200):
        raise ValueError("Danh sách phân công thiếu hoặc trùng ID.")
    supplied = {}
    for path in paths:
        for row in read_csv(path):
            vid = row.get("video_id", "").strip()
            if vid in supplied:
                raise ValueError(f"Trùng video_id {vid} giữa các CSV.")
            if vid not in expected:
                raise ValueError(f"ID ngoài bộ dữ liệu: {vid}.")
            for field in ("split", "topic", "has_speech", "assigned_to", "batch"):
                if row.get(field) != expected[vid][field]:
                    raise ValueError(f"{vid}: cột {field} khác danh sách phân công.")
            if row.get("reviewed", "").strip() != "1" or not row.get("reviewer", "").strip():
                raise ValueError(f"{vid}: cần tên reviewer và reviewed=1 sau khi xem video.")
            if row.get("caption_source") not in ("human_written", "AI_assisted_human_review"):
                raise ValueError(f"{vid}: caption_source là human_written hoặc AI_assisted_human_review.")
            for i in range(1, required_captions+1):
                if not row.get(f"caption_{i}", "").strip():
                    raise ValueError(f"{vid}: thiếu caption_{i}.")
            normalize = lambda text: re.sub(r"\W+", "", text.casefold())
            if required_captions == 2 and normalize(row["caption_1"]) == normalize(row["caption_2"]):
                raise ValueError(f"{vid}: hai caption cần khác cách diễn đạt.")
            supplied[vid] = row
    if set(supplied) != set(expected):
        raise ValueError(f"Chưa đủ {len(expected)} video, còn thiếu {len(set(expected)-set(supplied))} ID.")
    rows = [supplied[vid] for vid in sorted(expected)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ("video_id",) + tuple(f"caption_{i}" for i in range(1, required_captions+1))
    references = [{k: r[k].strip() for k in fields} for r in rows]
    warnings = []
    for row in references:
        for key in fields[1:]:
            text = row[key]
            if "#" in text:
                warnings.append(dict(video_id=row["video_id"], field=key, issue="Có ký tự #; kiểm tra hashtag."))
            if len(text.split()) > 50:
                warnings.append(dict(video_id=row["video_id"], field=key, issue="Dài hơn 50 đơn vị cách trắng."))
            if re.search(r"[\U0001F300-\U0001FAFF]", text):
                warnings.append(dict(video_id=row["video_id"], field=key, issue="Có ký tự emoji."))
    if person is None:
        write_csv(out / "ref_captions.csv", references, fields)
    reviewed_path = out / ("caption_reviewed_200.csv" if person is None else f"caption_{person}_reviewed.csv")
    write_csv(reviewed_path, rows, FIELDS)
    write_csv(out / "caption_quality_flags.csv", warnings, ("video_id", "field", "issue"))
    write_text(out / "reference_manifest.json", json.dumps(dict(
        n_videos=len(rows), dev=sum(r["split"] == "dev" for r in rows),
        test=sum(r["split"] == "test" for r in rows), required_captions=required_captions,
        assignment_sha256=assignment_hash(assignments),
        source_csv_sha256={str(Path(p)): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        counts_as_independent_reviewers_per_video=1,
    ), ensure_ascii=False, indent=2))
    return out / "ref_captions.csv" if person is None else reviewed_path, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("assign", "prepare", "collect", "merge"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--person", choices=PEOPLE)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--transcripts")
    parser.add_argument("--reviews", nargs="+", default=[])
    parser.add_argument("--required-captions", type=int, default=2)
    args = parser.parse_args()
    assignments = make_assignment(args.data_root)
    if args.action == "assign":
        print(save_assignment(assignments, args.out))
    elif args.action == "prepare":
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if not ffmpeg:
            raise RuntimeError("Cần ffmpeg trên PATH.")
        with Sources(args.checkpoint, args.transcripts) as sources:
            print(prepare_batch(args.data_root, assignments, args.person, args.batch,
                                sources, args.out, ffmpeg, ffprobe))
    else:
        if args.action == "collect" and args.person not in PEOPLE:
            raise ValueError("Bước collect cần --person long hoặc dat.")
        person = args.person if args.action == "collect" else None
        path, warnings = merge_reviews(assignments, args.reviews, args.out, args.required_captions, person)
        print(path)
        print(f"Có {len(warnings)} ghi chú kiểm tra độ dài/định dạng.")


if __name__ == "__main__":
    main()
