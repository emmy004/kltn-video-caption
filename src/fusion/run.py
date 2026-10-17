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
            seg_out.append(_segment_output(seg.idx, data, fallback=transcript))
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
        seg_out.append(_segment_output(seg.idx, data, fallback=None))

    video = _video_level(segments, transcripts, visuals, variant, ask)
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


def _segment_output(idx: int, data: dict | None, fallback: str | None) -> FusionSegmentOutput:
    if data is None:
        return FusionSegmentOutput(idx, fallback, parse_ok=False)
    corrections = [Correction(str(c.get("original", "")), str(c.get("corrected", "")))
                   for c in data.get("corrections") or [] if isinstance(c, dict)]
    text = str(data.get("subtitle_segment") or "").strip() or fallback
    return FusionSegmentOutput(idx, text, corrections, needed=data.get("needed"))


def _video_level(segments, transcripts, visuals, variant, ask) -> FusionVideoOutput:
    transcript_all = " ".join(transcripts[s.idx] for s in segments
                              if s.type == "speech" and transcripts.get(s.idx)) if variant.use_transcript else ""
    visual_all = "\n".join(f"[{_mmss(s.start)}-{_mmss(s.end)}] {visuals[s.idx]}" for s in segments
                           if visuals.get(s.idx)) if variant.use_visual else ""
    data = ask("video", {"transcript": transcript_all, "visual": visual_all}, ("caption", "hashtags"))
    if data is None:
        return FusionVideoOutput(caption="", hashtags=[], parse_ok=False)
    return FusionVideoOutput(caption=str(data["caption"]).strip(), hashtags=clean_hashtags(data["hashtags"]))


def clean_hashtags(tags, max_tags: int = 10) -> list[str]:
    """Chuẩn hóa '#tag', bỏ trùng (không phân biệt hoa thường), giữ tối đa max_tags (Mục 3.4.3)."""
    if isinstance(tags, str):
        tags = tags.replace(",", " ").split()
    out, seen = [], set()
    for t in tags:
        t = "#" + "".join(str(t).strip().lstrip("#").split())
        key = t.lower()
        if len(t) > 1 and key not in seen:
            seen.add(key)
            out.append(t)
    return out[:max_tags]


def _mmss(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"
