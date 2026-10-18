"""Test thuật toán hợp nhất ranh giới (Mục 3.2.1)."""

import pytest

from src.segmentation.merge import build_timeline, collect_cut_points, label_segments
from src.segmentation.vad import refine_with_whisper

PARAMS = dict(merge_tol=0.4, min_segment=0.8, speech_ratio=0.5)


def check_cover(segs, duration):
    """Các đoạn liền kề, không chồng lấn, phủ kín [0, duration]."""
    assert segs[0].start == 0.0 and segs[-1].end == pytest.approx(duration)
    for a, b in zip(segs, segs[1:]):
        assert a.end == pytest.approx(b.start)
    assert [s.idx for s in segs] == list(range(len(segs)))


def test_cut_points_prefer_speech_boundary():
    # chuyển cảnh 5.1 gần biên giọng nói 5.0 → giữ 5.0
    cuts = collect_cut_points([(1.0, 5.0)], [5.1, 8.0], 10.0, merge_tol=0.4)
    assert cuts == [0.0, 1.0, 5.0, 8.0, 10.0]


def test_cut_points_edges_forced():
    cuts = collect_cut_points([(0.1, 9.9)], [], 10.0, merge_tol=0.4)
    assert cuts == [0.0, 10.0]


def test_label_by_speech_ratio():
    segs = label_segments([0.0, 2.0, 4.0], [(0.0, 1.5), (3.8, 4.0)], speech_ratio=0.5)
    assert [s.type for s in segs] == ["speech", "non_speech"]


def test_speech_gap_speech():
    segs = build_timeline([(0.0, 4.0), (7.0, 10.0)], [], 10.0, **PARAMS)
    check_cover(segs, 10.0)
    assert [(s.type, s.is_gap) for s in segs] == [
        ("speech", False), ("non_speech", True), ("speech", False)]


def test_shot_splits_long_silence():
    # cảnh thay đổi giữa khoảng lặng → khoảng lặng thành 2 đoạn, cả hai là gap
    segs = build_timeline([(0.0, 3.0), (9.0, 12.0)], [6.0], 12.0, **PARAMS)
    check_cover(segs, 12.0)
    assert [s.type for s in segs] == ["speech", "non_speech", "non_speech", "speech"]
    assert [s.is_gap for s in segs] == [False, True, True, False]


def test_short_silence_absorbed_into_speech():
    # im lặng 0.5s giữa hai câu → không tạo đoạn riêng
    segs = build_timeline([(0.0, 3.0), (3.5, 6.0)], [], 6.0, **PARAMS)
    check_cover(segs, 6.0)
    assert len(segs) == 1 and segs[0].type == "speech"


def test_short_speech_not_lost():
    # câu nói 0.5s giữa hai đoạn nhạc nền dài → vẫn có đoạn speech
    segs = build_timeline([(5.0, 5.5)], [], 10.0, **PARAMS)
    check_cover(segs, 10.0)
    assert any(s.type == "speech" for s in segs)


def test_video_without_speech():
    segs = build_timeline([], [3.0, 7.0], 10.0, **PARAMS)
    check_cover(segs, 10.0)
    assert [s.type for s in segs] == ["non_speech"] * 3
    assert not any(s.is_gap for s in segs)


def test_long_nonspeech_split_evenly():
    segs = build_timeline([], [], 20.0, **PARAMS, max_nonspeech=8.0)
    check_cover(segs, 20.0)
    assert len(segs) == 3 and all(s.type == "non_speech" for s in segs)
    assert all(abs(s.duration - 20 / 3) < 1e-6 for s in segs)


def test_long_speech_not_split():
    segs = build_timeline([(0.0, 20.0)], [], 20.0, **PARAMS, max_nonspeech=8.0)
    assert len(segs) == 1 and segs[0].type == "speech"


def test_split_gap_stays_gap():
    segs = build_timeline([(0.0, 3.0), (20.0, 23.0)], [], 23.0, **PARAMS, max_nonspeech=8.0)
    gaps = [s for s in segs if s.is_gap]
    assert len(gaps) == 3  # 17s lặng → 3 đoạn, đều nằm giữa hai đoạn lời


def test_fast_cuts_merged_in_silent_video():
    # 13.5s, cắt cảnh mỗi giây (như q001 trên Kaggle: trước đây ra 13 đoạn)
    shots = [float(t) for t in range(1, 14)]
    segs = build_timeline([], shots, 13.5, **PARAMS, max_nonspeech=8.0, min_nonspeech=2.5)
    check_cover(segs, 13.5)
    assert all(s.duration >= 2.5 for s in segs)
    assert 3 <= len(segs) <= 5


def test_fast_cuts_do_not_swallow_speech():
    shots = [float(t) for t in range(1, 12)]
    segs = build_timeline([(4.0, 7.0)], shots, 12.0, **PARAMS, max_nonspeech=8.0, min_nonspeech=2.5)
    check_cover(segs, 12.0)
    speech = [s for s in segs if s.type == "speech"]
    assert len(speech) == 1 and speech[0].start == 4.0 and speech[0].end == 7.0


def test_refine_with_whisper_drops_music():
    speech = [(0.0, 3.0), (5.0, 8.0)]
    whisper = [{"start": 0.0, "end": 3.0, "no_speech_prob": 0.1},
               {"start": 5.0, "end": 8.0, "no_speech_prob": 0.9}]
    assert refine_with_whisper(speech, whisper, 0.6) == [(0.0, 3.0)]
