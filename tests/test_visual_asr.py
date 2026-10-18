"""Test làm sạch mô tả InternVideo2 (dữ liệu là đầu ra thật trên Kaggle) và chia đoạn lời theo câu Whisper."""

from src.common.schema import Segment
from src.segmentation.merge import split_speech_by_pieces
from src.visual.internvideo import clean_description

# Đầu ra thật của InternVideo2 trên Kaggle (3 video tiếng Việt, 18/10/2026)
RAW_Q001 = ("food is being prepared and served in a street setting. A person prepares fried chicken, rice noodles "
            "with vegetables on plates while another serves the dish to customers at an outdoor restaurant table "
            "under blue umbrellas. The video shows various dishes of Thai cuisine including stir-fried pork belly "
            "(moo ping), green curry soup made from coconut milk mixed together for cooking purposes as well other "
            "types such us fish cakes or shrimp balls that are cooked by boiling them first before adding into hot oil")
RAW_Q002 = ("a video clip showing various locations in vietnam, including beaches and mountains with people riding "
            "atv's on the beach. there are also some buildings that look like they were built out of bamboo or wood. "
            "the setting is a tropical island paradise where palm trees line both sides along an oceanfront roadway "
            "leading to several different destinations such as sandy shores filled w/people playing volleyball & "
            "swimming; lush green hills covered by dense foliage dotted throughout scenic coast")
RAW_Q003B = ("The video clip shows a person driving and then the camera pans out to show trees, mountains in "
             "silhouette against an orange sunset sky. The setting is at dusk near water with boats docked on it "
             "This description matches my observation of this scene as I watched your provided footage. I hope you "
             "find these details helpful! Let me know if there's anything else that standsout or any other "
             "questions for assistance! Have fun watching videos today 😊 If")


def test_clean_keeps_two_complete_sentences():
    out = clean_description(RAW_Q001)
    assert out.startswith("Food is being prepared")  # viết hoa chữ đầu
    assert out.count(".") == 2 and "Thai" not in out  # câu thứ 3 (bịa, bị cắt) bị bỏ
    assert out.endswith("blue umbrellas.")


def test_clean_drops_truncated_tail_and_fixes_shorthand():
    out = clean_description(RAW_Q002)
    assert out.startswith("A video clip") and "scenic coast" not in out
    assert "w/" not in out


def test_clean_removes_chatty_sentences_and_emoji():
    out = clean_description(RAW_Q003B)
    for bad in ("hope", "Let me know", "😊", "assistance", "Have fun"):
        assert bad not in out
    assert out.startswith("The video clip shows a person driving")


def test_clean_single_unfinished_sentence_gets_period():
    assert clean_description("a man cooking noodles in a small kitchen") == "A man cooking noodles in a small kitchen."


def piece(start, end, text="x"):
    return {"start": start, "end": end, "text": text, "no_speech_prob": 0.0, "words": []}


def test_split_long_speech_at_sentence_breaks():
    seg = Segment(0, 0.0, 28.9, "speech")
    pieces = [piece(0.0, 4.5), piece(4.6, 9.0), piece(9.1, 13.8), piece(14.0, 19.5), piece(19.6, 24.0), piece(24.2, 28.9)]
    parts = split_speech_by_pieces(seg, pieces, 10.0)
    assert len(parts) >= 3
    assert parts[0][0].start == 0.0 and parts[-1][0].end == 28.9
    for (a, _), (b, _) in zip(parts, parts[1:]):
        assert a.end == b.start  # liền nhau, không hở
    # xấp xỉ: được vượt đúng bằng khoảng ngừng trước câu kế tiếp (ở đây tối đa 0.2s)
    assert all(s.duration <= 10.0 + 0.2 + 1e-6 for s, _ in parts)
    assert sum(len(ps) for _, ps in parts) == len(pieces)  # không mất câu nào
    assert parts[1][0].start in {p["start"] for p in pieces}  # cắt đúng đầu câu


def test_short_speech_not_split():
    seg = Segment(0, 0.0, 8.0, "speech")
    assert len(split_speech_by_pieces(seg, [piece(0, 4), piece(4, 8)], 10.0)) == 1


def test_single_long_sentence_kept():
    seg = Segment(0, 0.0, 15.0, "speech")
    assert len(split_speech_by_pieces(seg, [piece(0, 15)], 10.0)) == 1


def test_whisper_hallucination_filter():
    from src.asr.whisper_asr import is_hallucination, result_from_pieces

    # Câu ảo giác gặp thật trong lần chạy thử
    assert is_hallucination("Hãy subscribe cho kênh La School Để không bỏ lỡ những video hấp dẫn")
    assert is_hallucination("Cảm ơn các bạn đã theo dõi")
    assert is_hallucination("Nhớ đăng ký kênh nhé")
    # Lời thoại thật không bị đụng tới
    for real in ("Chỉ có 8k một tô thôi", "Mình quẹo qua Ngô Đức Kế mua ly chè",
                 "Top 10 địa điểm check-in du lịch Phan Thiết"):
        assert not is_hallucination(real)
    pieces = [piece(0, 3, "Chỉ có 8k một tô thôi"),
              {**piece(3, 6, "Hãy subscribe cho kênh nhé"), "hallucination": True}]
    r = result_from_pieces(0, pieces)
    assert r.raw_text == "Chỉ có 8k một tô thôi"
    assert r.dropped_hallucinations == ["Hãy subscribe cho kênh nhé"]
