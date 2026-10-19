"""Test luồng Prompt Fusion với LLM giả lập (Mục 3.3, 3.4, 3.6)."""

import json

import pytest

from src.common.schema import Segment
from src.fusion.configs import VARIANTS
from src.fusion.run import clean_hashtags, fuse_video
from src.postprocess.srt import split_cue
from src.segmentation.merge import mark_gaps


class RecordingLLM:
    """Ghi lại prompt, trả JSON theo loại prompt; needed điều khiển được cho cổng LLM."""

    def __init__(self, needed=True):
        self.calls, self.needed = [], needed

    def generate(self, messages):
        last = messages[-1]["content"]
        self.calls.append(last)
        if "hashtags" in last:
            return json.dumps({"caption": "Nấu mì tại nhà.", "hashtags": ["#amthuc", "mi", "#AmThuc"]})
        if "[TRANSCRIPT]" in last:
            return json.dumps({"subtitle_segment": "Hôm nay mình nấu mì.",
                               "corrections": [{"original": "mì", "corrected": "mì"}]})
        return json.dumps({"subtitle_segment": "Cận cảnh nồi mì đang sôi.", "needed": self.needed})


SEGS = mark_gaps([Segment(0, 0, 4, "speech"), Segment(1, 4, 7, "non_speech"),
                  Segment(2, 7, 7.5, "non_speech"), Segment(3, 7.5, 12, "speech")])
T = {0: "hôm nay mình nấu mì", 3: "cho rau vào"}
V = {0: "a man cooks", 1: "a pot of boiling noodles", 2: "close-up", 3: "vegetables added"}
KW = dict(topic="am_thuc", d_min=1.0, theta=0.6)


def run(variant, llm=None, scores=None):
    llm = llm or RecordingLLM()
    return fuse_video(SEGS, T, V, VARIANTS[variant], llm, gate_scores=scores or {}, **KW), llm


def subtitled(result):
    return [s["segment_idx"] for s in result["segments"]]


def test_full_with_similarity_gate():
    # đoạn 1: điểm thấp → giữ; đoạn 2: ngắn hơn d_min → bỏ
    out, llm = run("gate_similarity", scores={1: 0.2, 2: 0.1})
    assert subtitled(out) == [0, 1, 3]
    assert {d["segment_idx"]: d["reason"] for d in out["gate"]} == {1: "new_info", 2: "too_short"}
    assert out["video"]["hashtags"] == ["#amthuc", "#mi"]


def test_similarity_gate_drops_redundant():
    out, _ = run("gate_similarity", scores={1: 0.9, 2: 0.1})
    assert subtitled(out) == [0, 3]


def test_similarity_gate_needs_scores():
    with pytest.raises(KeyError):
        run("gate_similarity")


def test_gate_always_describes_every_gap():
    out, _ = run("gate_always")
    assert subtitled(out) == [0, 1, 2, 3]


def test_llm_gate_uses_speech_context():
    out, llm = run("gate_llm", llm=RecordingLLM(needed=False))
    assert subtitled(out) == [0, 3]
    assert any("[SPEECH_CONTEXT]" in c and "cho rau vào" in c for c in llm.calls)


def test_correction_variants():
    raw, llm = run("corr_raw")
    assert raw["segments"][0]["subtitle_segment"] == "hôm nay mình nấu mì"
    # không có lượt gọi LLM ở mức đoạn cho lời thoại (chỉ còn lượt caption toàn video)
    assert not any("[TRANSCRIPT]" in c and "hashtags" not in c for c in llm.calls)
    _, llm_text = run("corr_text")
    speech_prompts = [c for c in llm_text.calls if "[TRANSCRIPT]" in c and "hashtags" not in c]
    assert speech_prompts and not any("[VISUAL]" in c for c in speech_prompts)


def test_ablation_inputs():
    _, llm_t = run("ablation_t")
    assert not any("[VISUAL]" in c for c in llm_t.calls)
    out_v, llm_v = run("ablation_v")
    assert not any("[TRANSCRIPT]" in c for c in llm_v.calls)
    # đoạn speech được mô tả bằng hình ảnh; ablation không qua cổng nên mọi khoảng lặng đều có
    assert subtitled(out_v) == [0, 1, 2, 3]


def test_video_without_speech():
    segs = mark_gaps([Segment(0, 0, 5, "non_speech"), Segment(1, 5, 10, "non_speech")])
    out = fuse_video(segs, {}, {0: "a beach", 1: "a sunset"}, VARIANTS["full"], RecordingLLM(),
                     gate_scores={}, **KW)
    assert subtitled(out) == [0, 1] and out["gate"] == []


def test_clean_hashtags():
    assert clean_hashtags("#pho, bun  #PHO #chả cá") == ["#pho", "#bun", "#cha", "#ca"]
    assert len(clean_hashtags([f"t{i}" for i in range(20)])) == 10


def test_split_cue():
    text = "Hôm nay mình sẽ làm món bánh xèo miền Tây. " * 4
    cues = split_cue(text, 0.0, 12.0, "speech", max_chars=84)
    assert len(cues) > 1 and all(len(c.text) <= 84 for c in cues)
    assert cues[0].start == 0.0 and cues[-1].end == 12.0
    assert all(a.end == pytest.approx(b.start) for a, b in zip(cues, cues[1:]))
