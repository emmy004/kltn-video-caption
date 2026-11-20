"""Chọn ngưỡng trên 40 video dev và lưu cấu hình/prompt có thể kiểm tra lại."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from src.asr.normalize import normalize_for_wer
from src.common import io
from src.common.schema import Segment
from src.eval.metrics import prf
from src.gate.similarity import decide, speech_context

PROMPTS = ("baseline", "conservative")


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dev_metadata(cfg):
    paths = cfg["paths"]
    splits = Path(paths["splits_dir"])
    ids = (splits / "dev.txt").read_text(encoding="utf-8-sig").split()
    test_ids = (splits / "test.txt").read_text(encoding="utf-8-sig").split()
    if (len(ids) != 40 or len(set(ids)) != 40 or len(test_ids) != 160
            or len(set(test_ids)) != 160 or set(ids).intersection(test_ids)):
        raise ValueError("Cần đúng 40 ID dev khác nhau và không giao với test.")
    rows = read_rows(paths["metadata"])
    meta = {row["video_id"]: row for row in rows}
    if len(meta) != len(rows) or not set(ids).issubset(meta):
        raise ValueError("Metadata trùng ID hoặc thiếu video dev.")
    selected = {vid: meta[vid] for vid in ids}
    if sum(int(row["has_speech"]) for row in selected.values()) != 28:
        raise ValueError("Tập dev cần có 28 video có lời và 12 video không lời.")
    for topic in ("am_thuc", "du_lich", "vlog", "giao_duc"):
        group = [row for row in selected.values() if row["topic"] == topic]
        if len(group) != 10 or sum(int(row["has_speech"]) for row in group) != 7:
            raise ValueError(f"Chủ đề {topic} cần 7 video có lời và 3 video không lời.")
    return selected


def timeline(cfg, vid):
    cache = Path(cfg["paths"]["cache"]) / vid
    segments = [Segment(**s) for s in io.load_json(cache / "segments.json")["segments"]]
    transcripts = {r["segment_idx"]: r["norm_text"] for r in io.load_json(cache / "asr.json")["results"]}
    visuals = {r["segment_idx"]: r["text"] for r in io.load_json(cache / "visual.json")["results"]}
    return cache, segments, transcripts, visuals


def gap_items(cfg):
    result = {}
    for vid in dev_metadata(cfg):
        cache, segments, transcripts, visuals = timeline(cfg, vid)
        gate = io.load_json(cache / "gate.json")
        if gate["model"] != cfg["gate"]["embedding_model"]:
            raise ValueError(f"{vid}: mô hình embedding khác cấu hình.")
        for index, seg in enumerate(segments):
            if not seg.is_gap:
                continue
            key = str(seg.idx)
            context = speech_context(segments, transcripts, index)
            if key not in gate["scores"] or not visuals.get(seg.idx, "").strip():
                raise ValueError(f"{vid}/{key}: thiếu mô tả hoặc điểm cổng. Chạy đủ visual và gate.")
            score = gate["scores"][key]
            if score is not None and (not isinstance(score, (int, float)) or not math.isfinite(score) or not -1.0001 <= score <= 1.0001):
                raise ValueError(f"{vid}/{key}: điểm cosine không hợp lệ.")
            if context and score is None:
                raise ValueError(f"{vid}/{key}: thiếu điểm cosine dù có ngữ cảnh.")
            fingerprint = hashlib.sha256("".join(sha(cache / f"{s}.json") for s in
                ("segments", "asr", "visual", "gate")).encode()).hexdigest()
            result[(vid, seg.idx)] = dict(segment=seg, score=score,
                speech_context=context, visual=visuals[seg.idx], source_sha256=fingerprint)
    return result


def write_forms(cfg, out_dir, draft_refs=None):
    """Chỉ tạo file mẫu chưa tồn tại để giữ nhãn nhóm đã duyệt."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reference = {r["video_id"]: r["transcript"] for r in read_rows(draft_refs)} if draft_refs else {}
    transcripts = []
    for vid, row in dev_metadata(cfg).items():
        cache, segments, words, _ = timeline(cfg, vid)
        if int(row["has_speech"]):
            transcripts.append(dict(video_id=vid, topic=row["topic"], source_url=row["source_url"],
                transcript=reference.get(vid, " ".join(words.get(s.idx, "") for s in segments)),
                reviewed="", segments_sha256=sha(cache / "segments.json")))
    gaps = [dict(video_id=vid, segment_idx=idx, start=item["segment"].start,
                 end=item["segment"].end, speech_context=item["speech_context"],
                 visual=item["visual"], label_a="", label_b="", gold="",
                 source_sha256=item["source_sha256"])
            for (vid, idx), item in gap_items(cfg).items()]
    for name, rows in (("dev_transcripts_reviewed.csv", transcripts), ("dev_gap_labels.csv", gaps)):
        path = out / name
        if not rows:
            raise ValueError(f"Không có hàng để tạo {name}. Kiểm tra dữ liệu dev.")
        if not path.exists():
            write_rows(path, rows)
    return out


def labels_for(cfg, path):
    items = gap_items(cfg)
    labels = read_rows(path)
    keyed = {(r["video_id"], int(r["segment_idx"])): r for r in labels}
    if len(keyed) != len(labels) or set(keyed) != set(items):
        raise ValueError("File nhãn cần có đủ, duy nhất các khoảng lặng dev hiện tại.")
    truth = {}
    for key, item in items.items():
        row = keyed[key]
        if row["source_sha256"] != item["source_sha256"]:
            raise ValueError(f"{key}: nhãn được tạo từ cache khác. Cần rà soát lại.")
        a, b, gold = (row.get(k, "").strip() for k in ("label_a", "label_b", "gold"))
        if any(x not in ("", "0", "1") for x in (a, b, gold)):
            raise ValueError(f"{key}: chỉ chấp nhận nhãn 0 hoặc 1.")
        if gold in ("0", "1"):
            truth[key] = bool(int(gold))
        elif a in ("0", "1") and a == b:
            truth[key] = bool(int(a))
        else:
            raise ValueError(f"{key}: cần gold hoặc hai người gán nhãn đồng thuận.")
    if set(truth.values()) != {False, True}:
        raise ValueError("Cần kiểm tra nhãn: chưa có đủ hai loại cần/không cần mô tả để chọn ngưỡng bằng F1.")
    return items, truth


def sweep(cfg, labels_path, out_dir):
    items, truth = labels_for(cfg, labels_path)
    rows = []
    for d_min in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        for tick in range(30, 91, 5):
            theta = tick / 100
            pred = [decide(item["segment"], item["score"], d_min, theta).keep for item in items.values()]
            rows.append(dict(d_min=d_min, theta=theta, n_gaps=len(items),
                             **prf(list(truth.values()), pred)))
    # So sánh điểm chưa làm tròn. Hòa thì ưu tiên precision, d_min nhỏ, theta lớn.
    rows.sort(key=lambda r: (-r["f1"], -r["precision"], r["d_min"], -r["theta"]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "dev_gate_grid.csv", rows)
    best = dict(rows[0], split="dev", video_ids=list(dev_metadata(cfg)),
                labels_sha256=sha(labels_path), n_tied=sum(r["f1"] == rows[0]["f1"] for r in rows))
    io.save_json(out / "gate_selection.json", best)
    return best


def reviewed_transcripts(cfg, path):
    meta = dev_metadata(cfg)
    rows = read_rows(path)
    expected = {vid for vid, row in meta.items() if int(row["has_speech"])}
    by_id = {row["video_id"]: row for row in rows}
    if len(rows) != len(by_id) or set(by_id) != expected:
        raise ValueError("Cần đúng 28 transcript dev có lời, không trùng hoặc lẫn test.")
    for vid, row in by_id.items():
        if row.get("reviewed", "").strip() != "1" or not normalize_for_wer(row["transcript"]):
            raise ValueError(f"{vid}: nghe và sửa transcript, rồi điền reviewed=1.")
        if row["segments_sha256"] != sha(Path(cfg["paths"]["cache"]) / vid / "segments.json"):
            raise ValueError(f"{vid}: timeline thay đổi sau khi tạo mẫu transcript.")
    return by_id


def candidate_manifest(cfg, candidate, out_dir):
    candidate = Path(candidate)
    return dict(
        gate_sha256=sha(Path(out_dir) / "gate_selection.json"),
        inputs={f"{vid}/{stage}": sha(Path(cfg["paths"]["cache"]) / vid / f"{stage}.json")
                for vid in dev_metadata(cfg) for stage in ("segments", "asr", "visual", "gate")},
        prompts={p.name: sha(p) for p in sorted((candidate / "prompts").glob("*.yaml"))},
        configuration={k: cfg[k] for k in ("segmentation", "asr", "visual", "fusion")},
    )


def compare_prompts(cfg, candidates_dir, transcripts_path, out_dir):
    import jiwer

    meta = dev_metadata(cfg)
    references = reviewed_transcripts(cfg, transcripts_path)
    rows, reviews = [], []
    for name in PROMPTS:
        candidate = Path(candidates_dir) / name
        if io.load_json(candidate / "manifest.json") != candidate_manifest(cfg, candidate, out_dir):
            raise ValueError(f"{name}: cấu hình, nhãn, prompt hoặc cache thay đổi. Chạy lại candidate ở thư mục mới.")
        refs, hyps, fallback, total_speech, srt_errors = [], [], 0, 0, 0
        for vid, row in meta.items():
            fusion_path = candidate / "cache" / vid / "fusion.full.json"
            export_path = candidate / "outputs/full" / f"{vid}.json"
            fusion, output = io.load_json(fusion_path), io.load_json(export_path)
            _, segments, _, _ = timeline(cfg, vid)
            speech_ids = {s.idx for s in segments if s.type == "speech"}
            utterances = [s for s in fusion["segments"] if s["segment_idx"] in speech_ids]
            if len(utterances) != len(speech_ids) or {s["segment_idx"] for s in utterances} != speech_ids:
                raise ValueError(f"{name}/{vid}: đầu ra thiếu hoặc trùng đoạn có lời.")
            fallback += sum(bool(s.get("fallback")) for s in utterances)
            total_speech += len(utterances)
            srt_errors += len(output["srt_errors"])
            if int(row["has_speech"]):
                refs.append(normalize_for_wer(references[vid]["transcript"]))
                hyps.append(normalize_for_wer(" ".join(s.get("subtitle_segment") or "" for s in utterances)))
            reviews.append(dict(prompt=name, video_id=vid, source_url=row["source_url"],
                caption=output["caption"], hashtags=" ".join(output["hashtags"]),
                subtitles=" | ".join(s["text"] for s in output["segments"]),
                quality_1_5="", reviewed="", notes="", output_sha256=sha(export_path)))
        counts = jiwer.process_words(refs, hyps)
        rows.append(dict(prompt=name, n_videos=40, n_speech_videos=len(refs),
            wer=counts.wer, substitutions=counts.substitutions, deletions=counts.deletions,
            insertions=counts.insertions, fallback_segments=fallback, speech_segments=total_speech,
            srt_errors=srt_errors))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "dev_prompt_metrics.csv", rows)
    path = out / "dev_prompt_review.csv"
    if not path.exists():
        write_rows(path, reviews)
    return rows


def freeze(cfg, candidates_dir, transcripts_path, gap_labels_path, review_path, selected, out_dir):
    """Chỉ xuất cấu hình sau khi có nhãn dev và người dùng chọn prompt."""
    if selected not in PROMPTS:
        raise ValueError("Điền SELECTED_PROMPT là baseline hoặc conservative sau khi so sánh.")
    out = Path(out_dir)
    best = sweep(cfg, gap_labels_path, out)
    metrics = compare_prompts(cfg, candidates_dir, transcripts_path, out)
    reviews = read_rows(review_path)
    keyed = {(r["prompt"], r["video_id"]): r for r in reviews}
    expected = {(name, vid) for name in PROMPTS for vid in dev_metadata(cfg)}
    if len(keyed) != len(reviews) or set(keyed) != expected:
        raise ValueError("Cần đánh giá đủ hai prompt trên cùng 40 video dev (80 hàng).")
    for (name, vid), row in keyed.items():
        if row.get("reviewed", "").strip() != "1" or row.get("quality_1_5", "").strip() not in ("1", "2", "3", "4", "5"):
            raise ValueError(f"{name}/{vid}: cần điểm quality_1_5 và reviewed=1 sau khi xem video.")
        export = Path(candidates_dir) / name / "outputs/full" / f"{vid}.json"
        if row["output_sha256"] != sha(export):
            raise ValueError(f"{name}/{vid}: đầu ra thay đổi sau khi chấm. Cần đánh giá lại.")
    for row in metrics:
        row["human_quality_mean"] = sum(int(keyed[(row["prompt"], vid)]["quality_1_5"]) for vid in dev_metadata(cfg)) / 40
    selection = dict(split="dev", video_ids=list(dev_metadata(cfg)), selected_prompt=selected,
        gate=best, prompt_comparison=metrics, references_sha256=sha(transcripts_path),
        prompt_review_sha256=sha(review_path),
        prompt_hashes={f"{name}/{p.name}": sha(p) for name in PROMPTS
                       for p in sorted((Path(candidates_dir) / name / "prompts").glob("*.yaml"))})
    io.save_json(out / "selection.json", selection)
    write_rows(out / "dev_prompt_metrics.csv", metrics)
    return selection
