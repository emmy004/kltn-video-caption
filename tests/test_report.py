"""Test tổng hợp bảng kết quả trên cache giả lập có đáp án biết trước."""

import pandas as pd
import pytest

from src.common import io
from src.eval.annotate import export_templates
from src.eval.loaders import load_videos
from src.eval.report import Evaluator, match_by_overlap, write_report

REF_T = "hôm nay mình nấu bánh xèo"


def seg(idx, start, end, kind, gap=False):
    return {"idx": idx, "start": start, "end": end, "type": kind, "is_gap": gap}


def fusion(variant, speech_text, keep_gap, caption):
    out = [{"segment_idx": 0, "subtitle_segment": speech_text, "corrections":
            [{"original": "sèo", "corrected": "xèo"}] if "xèo" in speech_text else [], "parse_ok": True}]
    if keep_gap:
        out.append({"segment_idx": 1, "subtitle_segment": "Chảo bánh trên bếp.", "corrections": [], "parse_ok": True})
    return {"variant": variant, "segments": out, "elapsed_sec": 2.0, "llm_retries": 0,
            "gate": [{"segment_idx": 1, "keep": keep_gap, "reason": "x", "score": None}],
            "video": {"caption": caption, "hashtags": ["#a"], "parse_ok": True}}


@pytest.fixture
def setup(tmp_path):
    cache, ann = tmp_path / "cache", tmp_path / "ann"
    # v1: có lời, một khoảng lặng; v2: không lời
    io.save_json(io.cache_path(cache, "v1", "segments"), {"duration": 10.0, "segments": [
        seg(0, 0, 4, "speech"), seg(1, 4, 7, "non_speech", True), seg(2, 7, 10, "speech")]})
    io.save_json(io.cache_path(cache, "v1", "asr"), {"elapsed_sec": 1.0, "results": [
        {"segment_idx": 0, "raw_text": "", "norm_text": "hôm nay mình nấu bánh sèo", "no_speech_prob": 0, "words": []}]})
    io.save_json(io.cache_path(cache, "v1", "visual"), {"elapsed_sec": 5.0, "results": [
        {"segment_idx": i, "lang": "en", "text": f"clip {i}", "frame_times": []} for i in range(3)]})
    io.save_json(io.cache_path(cache, "v1", "gate"), {"scores": {"1": 0.2}})
    io.save_json(io.cache_path(cache, "v2", "segments"), {"duration": 8.0, "segments": [seg(0, 0, 8, "non_speech")]})
    io.save_json(io.cache_path(cache, "v2", "visual"), {"elapsed_sec": 4.0, "results": [
        {"segment_idx": 0, "lang": "en", "text": "a beach", "frame_times": []}]})

    for v in ("corr_raw",):
        io.save_json(io.cache_path(cache, "v1", "fusion", v), fusion(v, "hôm nay mình nấu bánh sèo", True, "x"))
    for v in ("corr_visual", "full", "gate_similarity"):
        io.save_json(io.cache_path(cache, "v1", "fusion", v), fusion(v, REF_T + ".", True, "Nấu bánh xèo tại nhà."))
    io.save_json(io.cache_path(cache, "v1", "fusion", "gate_always"), fusion("gate_always", REF_T, True, "c"))
    v2_full = {"variant": "full", "elapsed_sec": 1.0, "llm_retries": 1, "gate": [],
               "segments": [{"segment_idx": 0, "subtitle_segment": "Bãi biển lúc hoàng hôn.", "corrections": []}],
               "video": {"caption": "Bãi biển đẹp.", "hashtags": ["#bien"], "parse_ok": True}}
    io.save_json(io.cache_path(cache, "v2", "fusion", "full"), v2_full)

    meta = pd.DataFrame({"video_id": ["v1", "v2"], "topic": ["am_thuc", "du_lich"], "has_speech": [1, 0]})
    videos = load_videos(str(cache), ["v1", "v2"])
    return videos, meta, ann


def write_refs(ann, gap_a="1", gap_b="1", gold=""):
    ann.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"video_id": ["v1"], "transcript": [REF_T]}).to_csv(ann / "ref_transcripts.csv", index=False)
    pd.DataFrame({"video_id": ["v1", "v2"], "caption_1": ["Nấu bánh xèo tại nhà.", "Bãi biển đẹp."],
                  "caption_2": ["", ""]}).to_csv(ann / "ref_captions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"video_id": ["v2"], "start": [0], "end": [8], "description": ["Bãi biển lúc hoàng hôn."]}) \
        .to_csv(ann / "ref_scenes.csv", index=False)
    pd.DataFrame({"video_id": ["v1"], "segment_idx": [1], "start": [4], "end": [7], "speech_context": [""],
                  "visual": [""], "label_a": [gap_a], "label_b": [gap_b], "gold": [gold]}) \
        .to_csv(ann / "gap_labels.csv", index=False)


def tables(report):
    return {t.key: t for t in report.tables}


def test_skips_without_annotations(setup):
    videos, meta, ann = setup
    rep = Evaluator(videos, meta, str(ann)).run()
    assert set(tables(rep)) == {"4_2_dataset", "runtime"}
    assert any("ref_transcripts" in s for s in rep.skipped)


def test_full_report(setup, tmp_path):
    videos, meta, ann = setup
    write_refs(ann)
    rep = Evaluator(videos, meta, str(ann), bertscore_fn=lambda refs, hyps: 1.0).run()
    t = tables(rep)

    wer = t["4_3_wer"].df.set_index("Chủ đề")
    assert wer.loc["Tổng", "WER (%)"] == pytest.approx(100 / 6, abs=0.01)  # 1 lỗi / 6 âm tiết

    corr = t["4_5_correction"].df.set_index("Cấu hình")
    assert corr.loc["(c) Hiệu chỉnh có ngữ cảnh hình ảnh", "WER (%)"] == 0
    assert corr.loc["(c) Hiệu chỉnh có ngữ cảnh hình ảnh", "Số cụm từ đã sửa"] == 1

    cap = t["4_4_caption"].df
    row = cap[(cap["Cấu hình"].str.contains("đầy đủ")) & (cap["Tập con"] == "Toàn bộ")].iloc[0]
    assert row["Số video"] == 2 and row["BLEU-1"] == pytest.approx(100, abs=0.5)
    assert row["BERTScore-F1"] == 100

    scene = t["4_4_scene"].df
    assert scene.iloc[0]["Có phụ đề tương ứng (%)"] == 100

    gate = t["4_5_gate"].df.set_index("Cấu hình")
    assert gate.loc["(b) Cổng độ tương đồng", "F1"] == 100
    assert any("kappa = không xác định" in n for n in t["4_5_gate"].notes)  # chỉ một nhãn

    sweep = t["sweep_gate"].df
    assert sweep.iloc[0]["f1"] == 100

    assert "Prompt Fusion [full]" in set(t["runtime"].df["Bước"])
    assert any("thử lại JSON 1" in n for n in t["runtime"].notes)

    path = write_report(rep, str(tmp_path / "out"), "dev")
    text = path.read_text(encoding="utf-8")
    assert "WER" in text and (tmp_path / "out" / "tables" / "4_4_caption.csv").exists()
    assert set(rep.per_video["video_id"]) == {"v1", "v2"}


def test_unresolved_disagreement_excluded(setup):
    videos, meta, ann = setup
    write_refs(ann, gap_a="1", gap_b="0", gold="")
    rep = Evaluator(videos, meta, str(ann)).run()
    assert "4_5_gate" not in tables(rep)


def test_annotate_never_overwrites(setup, tmp_path):
    videos, _, ann = setup
    first = export_templates(videos, {"v1": 1, "v2": 0}, str(ann))
    gaps = pd.read_csv(ann / "gap_labels.csv", encoding="utf-8-sig")
    assert list(gaps["segment_idx"]) == [1]
    assert pd.read_csv(ann / "ref_transcripts.csv", encoding="utf-8-sig")["transcript"][0] == "hôm nay mình nấu bánh sèo"
    second = export_templates(videos, {"v1": 1, "v2": 0}, str(ann))
    assert all(p.name.endswith(".new.csv") for p in second) and first != second


def test_match_by_overlap():
    cues = [(0, 4, "a"), (4, 8, "b")]
    assert match_by_overlap(3.5, 8, cues) == "b"
    assert match_by_overlap(10, 12, cues) is None
