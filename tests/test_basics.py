"""Test cho các phần đã hiện thực. Chạy: pytest -q"""

from src.asr.normalize import normalize_display, normalize_for_wer
from src.common.schema import Segment
from src.data.frames import num_frames_for, sample_times
from src.fusion.configs import VARIANTS
from src.fusion.vistral import MockLLM, build_messages, load_template
from src.gate.similarity import speech_context
from src.postprocess.parse import extract_json, generate_json
from src.postprocess.srt import Cue, format_ts, scene_text, to_srt, validate
from src.segmentation.merge import mark_gaps


def test_normalize():
    assert normalize_display("ừm  hôm nay nay mình đi chợ") == "hôm nay mình đi chợ"
    assert normalize_for_wer("Xin chào, Việt Nam!") == "xin chào việt nam"


def test_srt_format_and_validate():
    assert format_ts(3725.5) == "01:02:05,500"
    cues = [Cue(0.0, 2.0, "Xin chào", "speech"), Cue(2.0, 4.0, scene_text("Cảnh biển."), "scene")]
    assert validate(cues, duration=5.0) == []
    assert "[Cảnh biển]" in to_srt(cues)
    assert scene_text("[Đã có ngoặc]") == "[Đã có ngoặc]"
    assert scene_text("[MOCK] cảnh") == "[[MOCK] cảnh]"
    assert validate([Cue(0, 3, "a", "speech"), Cue(2, 4, "b", "speech")], 5.0)


def test_parse_retry():
    assert extract_json('ok {"subtitle_segment": "x"} xong', ("subtitle_segment",)) == {"subtitle_segment": "x"}
    outputs = iter(["không phải json", '{"caption": "c", "hashtags": []}'])
    data, retries = generate_json(lambda m: next(outputs), [], ("caption", "hashtags"))
    assert data["caption"] == "c" and retries == 1


def test_gaps_and_context():
    segs = mark_gaps([Segment(0, 0, 2, "speech"), Segment(1, 2, 4, "non_speech"),
                      Segment(2, 4, 6, "speech"), Segment(3, 6, 8, "non_speech")])
    assert [s.is_gap for s in segs] == [False, True, False, False]
    assert speech_context(segs, {0: "trước", 2: "sau"}, 1) == "trước sau"
    no_speech = mark_gaps([Segment(0, 0, 2, "non_speech"), Segment(1, 2, 4, "non_speech")])
    assert not any(s.is_gap for s in no_speech)


def test_kappa():
    from src.eval.metrics import cohen_kappa

    assert cohen_kappa([True, False, True], [True, False, True]) == 1.0
    assert cohen_kappa([True, True], [True, True]) is None


def test_frames_sampling():
    seg = Segment(0, 10.0, 16.0, "speech")
    assert num_frames_for(seg, 2, 8, 1.5) == 4
    assert sample_times(seg, 2) == [11.5, 14.5]


def test_prompts_and_mock():
    for name in ("speech", "non_speech", "video"):
        tpl = load_template(name)
        msgs = build_messages(tpl, {"transcript": "t", "visual": "v"})
        assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    assert extract_json(MockLLM().generate([{"content": "x"}]), ("subtitle_segment",))
    assert {"ablation_t", "ablation_v", "ablation_tv", "gate_llm", "corr_visual", "full"} <= VARIANTS.keys()
