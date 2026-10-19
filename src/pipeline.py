"""Điều phối pipeline theo từng BƯỚC trên cả tập dữ liệu (Mục 3.5.3).

Mỗi bước chạy cho mọi video trong split, bỏ qua video đã có cache (trừ khi --force),
nạp mô hình MỘT lần cho cả bước rồi giải phóng. Nhờ vậy Colab ngắt giữa chừng vẫn chạy tiếp được.

Ví dụ:
  python -m src.pipeline --stage check
  python -m src.pipeline --stage split
  python -m src.pipeline --stage prep    --split dev
  python -m src.pipeline --stage segment --split dev
  python -m src.pipeline --stage asr     --split dev
  python -m src.pipeline --stage frames  --split dev
  python -m src.pipeline --stage visual  --split dev            # Colab (hoặc --mock trên máy)
  python -m src.pipeline --stage fusion  --split dev --variant ablation_tv   # Colab
  python -m src.pipeline --stage export  --split dev --variant ablation_tv
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from src.common import io
from src.common.config import load_config

log = logging.getLogger("pipeline")

STAGES = ("check", "split", "prep", "segment", "asr", "frames", "visual", "reclean", "gate", "fusion", "repost", "export",
          "annotate", "eval")


def video_ids(cfg: dict, split: str) -> list[str]:
    from src.data.split import read_split

    if split == "all":
        from src.data.collect import load_metadata

        return sorted(load_metadata(cfg["paths"]["metadata"])["video_id"])
    return read_split(str(Path(cfg["paths"]["splits_dir"]) / f"{split}.txt"))


def todo(cfg: dict, ids: list[str], stage: str, variant: str | None, force: bool) -> list[str]:
    if force:
        return ids
    return [v for v in ids if not io.exists(io.cache_path(cfg["paths"]["cache"], v, stage, variant))]


# ---------------------------------------------------------------- stages
def stage_check(cfg: dict, args) -> None:
    from src.data.collect import load_metadata, summary, validate

    df = load_metadata(cfg["paths"]["metadata"])
    errors = validate(df, cfg["paths"]["raw_videos"])
    print(summary(df))
    if len(errors):
        print(errors.to_string(index=False))
        print(f"{len(errors)} lỗi")
    else:
        print("Metadata hợp lệ.")


def stage_split(cfg: dict, args) -> None:
    from src.data.collect import load_metadata
    from src.data.split import stratified_split, write_splits

    df = load_metadata(cfg["paths"]["metadata"])
    dev, test = stratified_split(df, cfg["split"]["dev_size"], cfg["seed"])
    write_splits(dev, test, cfg["paths"]["splits_dir"])
    print(f"dev={len(dev)} test={len(test)}")


def stage_prep(cfg: dict, args) -> None:
    from src.data.audio import extract_audio
    from src.data.blur import blur_video

    p = cfg["paths"]
    for vid in video_ids(cfg, args.split):
        blurred = Path(p["blurred_videos"]) / f"{vid}.mp4"
        wav = Path(p["audio"]) / f"{vid}.wav"
        if args.force or not blurred.exists():
            blurred.parent.mkdir(parents=True, exist_ok=True)
            blur_video(str(Path(p["raw_videos"]) / f"{vid}.mp4"), str(blurred), **cfg["blur"])
        if args.force or not wav.exists():
            wav.parent.mkdir(parents=True, exist_ok=True)
            extract_audio(str(blurred), str(wav))
        log.info("prep %s xong", vid)


def stage_segment(cfg: dict, args) -> None:
    from src.common.schema import to_dict
    from src.segmentation.merge import build_timeline
    from src.segmentation.shots import shot_boundaries
    from src.segmentation.vad import speech_intervals

    p, s = cfg["paths"], cfg["segmentation"]
    for vid in todo(cfg, video_ids(cfg, args.split), "segments", None, args.force):
        speech = speech_intervals(str(Path(p["audio"]) / f"{vid}.wav"), s["vad_threshold"],
                                  s["min_speech_ms"], s["min_silence_ms"])
        video = str(Path(p["blurred_videos"]) / f"{vid}.mp4")
        shots = shot_boundaries(video, s["shot_detector"], s["shot_threshold"], s["min_scene_len_sec"])
        duration = _duration(video)
        segs = build_timeline(speech, shots, duration, s["merge_tol"], s["min_segment"], s["speech_ratio"],
                              s.get("max_nonspeech"), s.get("min_nonspeech"))
        io.save_json(io.cache_path(p["cache"], vid, "segments"),
                     {"duration": duration, "segments": [to_dict(x) for x in segs]})
        log.info("segment %s: %d đoạn", vid, len(segs))


def stage_asr(cfg: dict, args) -> None:
    from src.asr.whisper_asr import WhisperASR, load_audio
    from src.common.schema import to_dict

    p, a = cfg["paths"], cfg["asr"]
    ids = todo(cfg, video_ids(cfg, args.split), "asr", None, args.force)
    # Video không có đoạn lời nào: ghi asr.json rỗng, không cần nạp Whisper
    silent = [v for v in ids if not any(s.type == "speech" for s in _load_segments(cfg, v))]
    for vid in silent:
        io.save_json(io.cache_path(p["cache"], vid, "asr"), {"results": [], "elapsed_sec": 0.0})
        log.info("asr %s: không có đoạn lời, bỏ qua", vid)
    ids = [v for v in ids if v not in silent]
    if not ids:
        return
    from src.asr.whisper_asr import result_from_pieces
    from src.segmentation.merge import mark_gaps, split_speech_by_pieces

    max_speech = cfg["segmentation"].get("max_speech")
    asr = WhisperASR(a["model"], a["device"], a["compute_type"], a["language"], a["beam_size"])
    try:
        for vid in ids:
            t0 = time.time()
            seg_path = io.cache_path(p["cache"], vid, "segments")
            seg_data = io.load_json(seg_path)
            segs = _load_segments(cfg, vid)
            audio = load_audio(str(Path(p["audio"]) / f"{vid}.wav"))
            new_segs, results = [], []
            for s in segs:
                if s.type != "speech":
                    new_segs.append(s)
                    continue
                # Bước 6: đoạn lời dài được chia tại ranh giới câu Whisper (Mục 3.2.1)
                for sub, pieces in split_speech_by_pieces(s, asr.transcribe_pieces(audio, s), max_speech):
                    new_segs.append(sub)
                    results.append((sub, pieces))
            for i, s in enumerate(new_segs):
                s.idx = i
            mark_gaps(new_segs)
            if len(new_segs) != len(segs):  # timeline thay đổi → ghi lại segments.json
                seg_data["segments"] = [to_dict(s) for s in new_segs]
                io.save_json(seg_path, seg_data)
            io.save_json(io.cache_path(p["cache"], vid, "asr"), {
                "results": [to_dict(result_from_pieces(sub.idx, pieces)) for sub, pieces in results],
                "elapsed_sec": time.time() - t0})
            log.info("asr %s: %d đoạn lời (%d đoạn trước khi chia), %.1fs", vid, len(results),
                     sum(s.type == "speech" for s in segs), time.time() - t0)
    finally:
        asr.unload()


def stage_frames(cfg: dict, args) -> None:
    from src.data.frames import extract_frames, num_frames_for, sample_times

    p, f = cfg["paths"], cfg["frames"]
    for vid in video_ids(cfg, args.split):
        video = str(Path(p["blurred_videos"]) / f"{vid}.mp4")
        for seg in _load_segments(cfg, vid):
            n = num_frames_for(seg, f["min_frames"], f["max_frames"], f["sec_per_frame"])
            extract_frames(video, seg, sample_times(seg, n), str(Path(p["frames"]) / vid))


def stage_visual(cfg: dict, args) -> None:
    """Kaggle/Colab (hoặc --mock trên máy cá nhân)."""
    from src.common.schema import to_dict
    from src.data.frames import num_frames_for, sample_times
    from src.visual.internvideo import InternVideoDescriber, MockVisual

    p, v, f = cfg["paths"], cfg["visual"], cfg["frames"]
    ids = todo(cfg, video_ids(cfg, args.split), "visual", None, args.force)
    if not ids:
        return
    if args.mock or v["backend"] == "mock":
        model = MockVisual(lang=v["lang"])
    else:
        model = InternVideoDescriber(v["model"], v["load_in_4bit"], v["lang"], v["max_new_tokens"],
                                     v.get("repetition_penalty", 1.3))
    try:
        for vid in ids:
            t0 = time.time()
            video = str(Path(p["blurred_videos"]) / f"{vid}.mp4")
            results = []
            for seg in _load_segments(cfg, vid):
                # InternVideo2 nhận số khung cố định; config cũ không có num_frames thì lấy theo độ dài đoạn
                n = v.get("num_frames") or num_frames_for(seg, f["min_frames"], f["max_frames"], f["sec_per_frame"])
                results.append(to_dict(model.describe(video, seg, sample_times(seg, n))))
            io.save_json(io.cache_path(p["cache"], vid, "visual"),
                         {"results": results, "elapsed_sec": time.time() - t0})
            log.info("visual %s: %d đoạn, %.1fs", vid, len(results), time.time() - t0)
    finally:
        model.unload()


def stage_reclean(cfg: dict, args) -> None:
    """Máy cá nhân: áp dụng lại quy tắc làm sạch mô tả InternVideo2 lên visual.json đã có, không cần GPU.
    Dùng raw_text nếu có (kết quả mới), nếu không thì làm sạch lại text cũ."""
    from src.visual.internvideo import clean_description

    for vid in video_ids(cfg, args.split):
        path = io.cache_path(cfg["paths"]["cache"], vid, "visual")
        if not io.exists(path):
            continue
        data = io.load_json(path)
        changed = 0
        for r in data["results"]:
            new = clean_description(r.get("raw_text") or r["text"])
            if new != r["text"]:
                r.setdefault("raw_text", r["text"])
                r["text"], changed = new, changed + 1
        io.save_json(path, data)
        log.info("reclean %s: sửa %d/%d mô tả", vid, changed, len(data["results"]))


def stage_gate(cfg: dict, args) -> None:
    """Máy cá nhân: tính điểm cos BGE-M3 giữa Vi và Tctx cho mọi khoảng lặng (cần asr + visual)."""
    from src.gate.similarity import MockScorer, SimilarityScorer, speech_context

    p, g = cfg["paths"], cfg["gate"]
    ids = todo(cfg, video_ids(cfg, args.split), "gate", None, args.force)
    if not ids:
        return
    scorer = MockScorer() if args.mock else SimilarityScorer(g["embedding_model"], cfg["asr"]["device"])
    try:
        for vid in ids:
            segs = _load_segments(cfg, vid)
            transcripts, visuals = _load_texts(cfg, vid)
            scores = {}
            for i, seg in enumerate(segs):
                if not seg.is_gap or not visuals.get(seg.idx):
                    continue
                ctx = speech_context(segs, transcripts, i)
                scores[str(seg.idx)] = scorer.score(visuals[seg.idx], ctx) if ctx else None
            io.save_json(io.cache_path(p["cache"], vid, "gate"),
                         {"model": "mock" if args.mock else g["embedding_model"], "scores": scores})
    finally:
        scorer.unload()


def stage_fusion(cfg: dict, args) -> None:
    """Kaggle/Colab (hoặc --mock). Cấu hình theo --variant (src/fusion/configs.py)."""
    from src.fusion.configs import VARIANTS
    from src.fusion.run import fuse_video
    from src.fusion.vistral import MockLLM, VistralFusion

    p, fz, g = cfg["paths"], cfg["fusion"], cfg["gate"]
    variant = VARIANTS[args.variant]
    ids = todo(cfg, video_ids(cfg, args.split), "fusion", args.variant, args.force)
    if not ids:
        return
    topics = _topics(cfg)
    if args.mock or fz["backend"] == "mock":
        llm = MockLLM()
    else:
        llm = VistralFusion(fz["model"], fz["load_in_4bit"], fz["max_new_tokens"], fz["temperature"])
    try:
        for vid in ids:
            t0 = time.time()
            segs = _load_segments(cfg, vid)
            transcripts, visuals = _load_texts(cfg, vid)
            scores = {}
            if variant.gate == "similarity":
                raw = io.load_json(io.cache_path(p["cache"], vid, "gate"))["scores"]
                scores = {int(k): val for k, val in raw.items()}
            result = fuse_video(segs, transcripts, visuals, variant, llm, topic=topics.get(vid),
                                gate_scores=scores, d_min=g["d_min"], theta=g["theta"],
                                max_retries=fz["max_retries"])
            result["elapsed_sec"] = time.time() - t0
            result["llm_stats"] = llm.pop_stats()
            io.save_json(io.cache_path(p["cache"], vid, "fusion", args.variant), result)
            st = result["llm_stats"]
            log.info("fusion[%s] %s: %d phụ đề, %.1fs, %s lượt gọi, %s token sinh, %s token/s, %s lượt chạm max_new_tokens",
                     args.variant, vid, len(result["segments"]), time.time() - t0, st.get("calls"),
                     st.get("new_tokens"), st.get("tokens_per_sec"), st.get("hit_max_new_tokens"))
    finally:
        llm.unload()


def stage_repost(cfg: dict, args) -> None:
    """Máy cá nhân: áp dụng lại hậu xử lý (chặn cắt bớt lời, tự tính từ đã sửa, làm sạch caption và hashtag)
    lên fusion.<variant>.json đã có, không gọi lại mô hình ngôn ngữ."""
    from src.fusion.configs import VARIANTS
    from src.fusion.run import repost

    p = cfg["paths"]
    variants = [args.variant] if args.variant != "all" else sorted(VARIANTS)
    for vid in video_ids(cfg, args.split):
        segs = _load_segments(cfg, vid)
        transcripts, visuals = _load_texts(cfg, vid)
        for v in variants:
            path = io.cache_path(p["cache"], vid, "fusion", v)
            if not io.exists(path):
                continue
            result = repost(io.load_json(path), segs, transcripts, visuals, VARIANTS[v])
            io.save_json(path, result)
            fb = sum(1 for o in result["segments"] if o.get("fallback"))
            log.info("repost[%s] %s: %d đoạn dùng lại transcript, caption %s", v, vid, fb,
                     "bỏ qua (không có đầu vào)" if result["video"].get("skipped") else "ok")


def stage_export(cfg: dict, args) -> None:
    """Máy cá nhân: fusion.<variant>.json → outputs/<variant>/<vid>.srt + .json."""
    from src.postprocess.srt import scene_text, split_cue, to_srt, validate

    p = cfg["paths"]
    out_dir = Path(p["outputs"]) / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    for vid in video_ids(cfg, args.split):
        seg_data = io.load_json(io.cache_path(p["cache"], vid, "segments"))
        segs = {s["idx"]: s for s in seg_data["segments"]}
        fusion = io.load_json(io.cache_path(p["cache"], vid, "fusion", args.variant))
        cues = []
        for out in fusion["segments"]:
            text = out.get("subtitle_segment")
            if not text:
                continue
            seg = segs[out["segment_idx"]]
            if seg["type"] == "speech":
                cues += split_cue(text, seg["start"], seg["end"], "speech")
            else:
                cues += split_cue(scene_text(text), seg["start"], seg["end"], "scene")
        errors = validate(cues, seg_data["duration"])
        (out_dir / f"{vid}.srt").write_text(to_srt(cues), encoding="utf-8")
        io.save_json(out_dir / f"{vid}.json", {
            "video_id": vid, "variant": args.variant, "caption": fusion["video"]["caption"],
            "hashtags": fusion["video"]["hashtags"], "srt_errors": errors,
            "segments": [{"start": c.start, "end": c.end, "kind": c.kind, "text": c.text} for c in cues],
        })
        level = logging.WARNING if errors else logging.INFO
        log.log(level, "export[%s] %s: %d cue, %d lỗi SRT", args.variant, vid, len(cues), len(errors))


def stage_annotate(cfg: dict, args) -> None:
    """Máy cá nhân: xuất file mẫu cho người gán nhãn (docs/ANNOTATION.md). Không ghi đè file đã có."""
    from src.data.collect import load_metadata
    from src.eval.annotate import export_templates
    from src.eval.loaders import load_videos

    meta = load_metadata(cfg["paths"]["metadata"])
    videos = load_videos(cfg["paths"]["cache"], video_ids(cfg, args.split))
    for path in export_templates(videos, dict(zip(meta["video_id"], meta["has_speech"])),
                                 cfg["paths"]["annotations"]):
        print("Đã ghi", path)


def stage_eval(cfg: dict, args) -> None:
    """Máy cá nhân: tổng hợp bảng kết quả Chương 4 → results/<split>/report.md."""
    from src.data.collect import load_metadata
    from src.eval.loaders import load_videos
    from src.eval.report import Evaluator, write_report

    bert_fn = None
    if args.bertscore:
        from src.eval.metrics import bertscore

        e = cfg["eval"]
        bert_fn = lambda refs, hyps: bertscore(refs, hyps, e["bertscore_model"], e["bertscore_layers"])["F1"]  # noqa: E731
    meta = load_metadata(cfg["paths"]["metadata"])
    videos = load_videos(cfg["paths"]["cache"], video_ids(cfg, args.split))
    report = Evaluator(videos, meta, cfg["paths"]["annotations"], bert_fn).run()
    path = write_report(report, str(Path(cfg["paths"]["results"]) / args.split), args.split)
    print(f"{len(report.tables)} bảng → {path}")
    for reason in report.skipped:
        print("  bỏ qua:", reason)


# ---------------------------------------------------------------- helpers
def _load_segments(cfg: dict, vid: str):
    from src.common.schema import Segment

    data = io.load_json(io.cache_path(cfg["paths"]["cache"], vid, "segments"))
    return [Segment(**s) for s in data["segments"]]


def _load_texts(cfg: dict, vid: str) -> tuple[dict[int, str], dict[int, str]]:
    """(transcripts, visuals) theo segment_idx; thiếu asr.json (video không lời) → rỗng."""
    asr_path = io.cache_path(cfg["paths"]["cache"], vid, "asr")
    transcripts = {}
    if io.exists(asr_path):
        transcripts = {r["segment_idx"]: r["norm_text"] for r in io.load_json(asr_path)["results"] if r["norm_text"]}
    visuals = {r["segment_idx"]: r["text"]
               for r in io.load_json(io.cache_path(cfg["paths"]["cache"], vid, "visual"))["results"]}
    return transcripts, visuals


def _topics(cfg: dict) -> dict[str, str]:
    from src.data.collect import load_metadata

    try:
        df = load_metadata(cfg["paths"]["metadata"])
    except (FileNotFoundError, ValueError):
        return {}
    return dict(zip(df["video_id"], df["topic"]))


def _duration(video_path: str) -> float:
    import subprocess

    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", video_path],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return float(out.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--split", default="dev", help="dev | test | all")
    parser.add_argument("--variant", default="full", help="xem src/fusion/configs.py; bước repost nhận thêm \"all\"")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--mock", action="store_true", help="dùng MockVisual/MockLLM trên máy cá nhân")
    parser.add_argument("--force", action="store_true", help="chạy lại kể cả khi đã có cache")
    parser.add_argument("--bertscore", action="store_true",
                        help="bước eval: tính thêm BERTScore (tải mô hình ~2GB lần đầu)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    globals()[f"stage_{args.stage}"](cfg, args)


if __name__ == "__main__":
    main()
