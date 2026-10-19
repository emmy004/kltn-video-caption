"""Prompt Fusion cho một video theo một cấu hình thí nghiệm (Mục 3.2.4, 3.3, 3.4).

Không phụ thuộc mô hình cụ thể: `llm` là bất kỳ đối tượng nào có generate(messages) -> str
(VistralFusion trên Kaggle/Colab, MockLLM trên máy cá nhân).

Luồng mỗi đoạn Si:
  speech      → mẫu speech (TRANSCRIPT [+ VISUAL]) → subtitle_segment + corrections
                (correction="raw": dùng nguyên transcript, không gọi LLM)
  non_speech  → nếu là khoảng lặng: qua bộ quyết định (always / similarity / llm)
              → mẫu non_speech (VISUAL [+ SPEECH_CONTEXT với cổng llm]) → câu mô tả cảnh
Sau đó một lượt mẫu video (TRANSCRIPT tổng hợp + VISUAL tổng hợp) → caption + hashtags.
"""

from __future__ import annotations

from src.common.schema import Correction, FusionSegmentOutput, FusionVideoOutput, Segment, to_dict
from src.fusion.configs import FusionVariant
from src.fusion.vistral import build_messages, load_template
from src.gate import llm_gate
from src.gate.similarity import GateDecision, decide, speech_context
from src.postprocess.parse import generate_json
from src.postprocess.text import clean_caption, clean_hashtags, ground_hashtags, guard_subtitle


def fuse_video(segments: list[Segment], transcripts: dict[int, str], visuals: dict[int, str],
               variant: FusionVariant, llm, *, topic: str | None, gate_scores: dict[int, float | None],
               d_min: float, theta: float, max_retries: int = 2) -> dict:
    tpl = {name: load_template(name) for name in ("speech", "non_speech", "video")}
    seg_out: list[FusionSegmentOutput] = []
    decisions: list[GateDecision] = []
    retries = 0

    def ask(name: str, context: dict, required: tuple[str, ...]):
        nonlocal retries
        data, n = generate_json(llm.generate, build_messages(tpl[name], context, topic), required, max_retries)
        retries += n
        return data

    for seg in segments:
        transcript = transcripts.get(seg.idx, "") if variant.use_transcript else ""
        visual = visuals.get(seg.idx, "") if variant.use_visual else ""

        if seg.type == "speech" and transcript:
            if variant.correction == "raw":
                seg_out.append(FusionSegmentOutput(seg.idx, transcript))
                continue
            ctx = {"transcript": transcript, "visual": visual if variant.correction == "visual" else ""}
            data = ask("speech", ctx, ("subtitle_segment",))
            seg_out.append(_segment_output(seg.idx, data, transcript=transcript))
            continue

        # đoạn không lời (hoặc đoạn có lời nhưng cấu hình không dùng transcript)
        if not visual:
            continue
        decision, context = _gate(seg, segments, transcripts, variant, gate_scores, d_min, theta)
        if decision is not None:
            decisions.append(decision)
            if not decision.keep:
                continue
        required = ("subtitle_segment", "needed") if context else ("subtitle_segment",)
        data = ask("non_speech", {"visual": visual, "speech_context": context}, required)
        if context:  # cổng llm: LLM vừa quyết định vừa sinh câu
            decision = llm_gate.decide_from_llm(seg, data.get("needed") if data else None)
            decisions.append(decision)
            if not decision.keep:
                continue
        seg_out.append(_segment_output(seg.idx, data, transcript=None))

    video = _video_level(segments, transcripts, visuals, variant, ask,
                         [s.subtitle_segment for s in seg_out if s.subtitle_segment])
    return {
        "variant": variant.name,
        "segments": [to_dict(s) for s in seg_out],
        "gate": [to_dict(d) for d in decisions],
        "video": to_dict(video),
        "llm_retries": retries,
    }


def _gate(seg, segments, transcripts, variant, gate_scores, d_min, theta):
    """Trả về (quyết định nếu đã quyết được, ngữ cảnh lời thoại nếu cần LLM quyết)."""
    if not seg.is_gap:
        return None, ""
    if variant.gate == "always":
        return GateDecision(seg.idx, keep=True, reason="always"), ""
    if variant.gate == "similarity":
        if seg.idx not in gate_scores:
            raise KeyError(f"Thiếu điểm cổng cho đoạn {seg.idx}: chạy bước `gate` trước (trên máy cá nhân)")
        return decide(seg, gate_scores[seg.idx], d_min, theta), ""
    # gate == "llm"
    pre = llm_gate.precheck(seg, d_min)
    if pre is not None:
        return pre, ""
    return None, speech_context(segments, transcripts, segments.index(seg)) or "(không có)"


def _segment_output(idx: int, data: dict | None, transcript: str | None) -> FusionSegmentOutput:
    """Đoạn có lời (transcript khác None): kiểm tra mô hình không cắt bớt hay bịa thêm lời, tự tính từ đã sửa.
    Đoạn mô tả cảnh (transcript None): dùng nguyên câu mô hình viết."""
    if data is None:
        return FusionSegmentOutput(idx, transcript, parse_ok=False, fallback=transcript is not None)
    raw = str(data.get("subtitle_segment") or "").strip()
    llm_corr = [Correction(str(c.get("original", "")), str(c.get("corrected", "")))
                for c in data.get("corrections") or [] if isinstance(c, dict)]
    if transcript is None:
        return FusionSegmentOutput(idx, raw or None, needed=data.get("needed"), subtitle_raw=raw,
                                   llm_corrections=llm_corr)
    text, diff, fell_back = guard_subtitle(transcript, raw)
    applied = [] if fell_back else [Correction(a, b) for a, b in diff.corrections]
    return FusionSegmentOutput(
        idx, text, applied, needed=data.get("needed"),
        subtitle_raw=raw, llm_corrections=llm_corr, fallback=fell_back,
        deleted_words=diff.deleted, inserted_words=diff.inserted)


def _video_inputs(segments, transcripts, visuals, variant) -> tuple[str, str]:
    transcript_all = " ".join(transcripts[s.idx] for s in segments
                              if s.type == "speech" and transcripts.get(s.idx)) if variant.use_transcript else ""
    visual_all = "\n".join(f"[{_mmss(s.start)}-{_mmss(s.end)}] {visuals[s.idx]}" for s in segments
                           if visuals.get(s.idx)) if variant.use_visual else ""
    return transcript_all, visual_all


def _video_level(segments, transcripts, visuals, variant, ask, subtitles: list[str]) -> FusionVideoOutput:
    transcript_all, visual_all = _video_inputs(segments, transcripts, visuals, variant)
    if not transcript_all and not visual_all:
        # Không có thông tin để viết caption (vd cấu hình chỉ transcript với video không lời): không gọi mô hình
        return FusionVideoOutput(caption="", hashtags=[], skipped=True)
    data = ask("video", {"transcript": transcript_all, "visual": visual_all}, ("caption", "hashtags"))
    if data is None:
        return FusionVideoOutput(caption="", hashtags=[], parse_ok=False)
    return _video_output(str(data["caption"]), data["hashtags"], _evidence(transcript_all, visual_all, subtitles))


def _evidence(transcript_all: str, visual_all: str, subtitles: list[str]) -> str:
    """Văn bản dùng để kiểm hashtag: lời thoại, mô tả hình ảnh và phụ đề đã qua kiểm tra (không gồm caption,
    vì caption có thể chép chi tiết sai)."""
    return "\n".join([transcript_all, visual_all, *subtitles])


def _video_output(caption_raw: str, hashtags_raw, evidence: str) -> FusionVideoOutput:
    tags_raw = hashtags_raw if isinstance(hashtags_raw, list) else [hashtags_raw]
    kept, dropped = ground_hashtags(clean_hashtags(hashtags_raw), evidence)
    return FusionVideoOutput(caption=clean_caption(caption_raw), hashtags=kept[:8],
                             caption_raw=caption_raw.strip(), hashtags_raw=[str(t) for t in tags_raw],
                             hashtags_dropped=dropped)


def repost(result: dict, segments: list[Segment], transcripts: dict[int, str], visuals: dict[int, str],
           variant: FusionVariant) -> dict:
    """Áp dụng lại hậu xử lý lên kết quả fusion đã lưu, không gọi lại mô hình.
    Dùng nguyên văn mô hình trả về (subtitle_raw, caption_raw); với file cũ chưa có các trường đó thì
    lấy giá trị đã lưu, vốn chính là đầu ra mô hình."""
    by_idx = {s.idx: s for s in segments}
    new_segments = []
    for o in result["segments"]:
        seg = by_idx[o["segment_idx"]]
        llm_text = o.get("subtitle_raw") if o.get("subtitle_raw") is not None else o.get("subtitle_segment")
        transcript = transcripts.get(seg.idx, "") if variant.use_transcript else ""
        from_speech_prompt = seg.type == "speech" and transcript and variant.correction != "raw"
        if seg.type == "speech" and transcript and variant.correction == "raw":
            new_segments.append(o)  # cấu hình transcript thô: không có đầu ra mô hình
            continue
        data = {"subtitle_segment": llm_text, "needed": o.get("needed"),
                "corrections": [c for c in (o.get("llm_corrections") or o.get("corrections") or [])]}
        new_segments.append(to_dict(_segment_output(seg.idx, data, transcript if from_speech_prompt else None)))
    video = result["video"]
    transcript_all, visual_all = _video_inputs(segments, transcripts, visuals, variant)
    if not transcript_all and not visual_all:
        new_video = FusionVideoOutput(caption="", hashtags=[], skipped=True)
    elif not video.get("parse_ok", True):
        new_video = FusionVideoOutput(caption="", hashtags=[], parse_ok=False)
    else:
        subtitles = [o["subtitle_segment"] for o in new_segments if o.get("subtitle_segment")]
        new_video = _video_output(video.get("caption_raw") or video["caption"],
                                  video.get("hashtags_raw") or video["hashtags"],
                                  _evidence(transcript_all, visual_all, subtitles))
    return {**result, "segments": new_segments, "video": to_dict(new_video)}


def _mmss(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"
