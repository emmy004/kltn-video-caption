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


def test_clean_keeps_first_complete_sentence():
    out = clean_description(RAW_Q001)
    assert out == "Food is being prepared and served in a street setting."  # viết hoa chữ đầu, 1 câu
    assert "Thai" not in out


def test_clean_drops_truncated_tail_and_fixes_shorthand():
    out = clean_description(RAW_Q002)
    assert out.startswith("A video clip") and "scenic coast" not in out
    assert "w/" not in clean_description("Beach filled w/people playing volleyball.")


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


# Lần chạy thứ hai trên Kaggle (prompt "một câu, tối đa 25 từ"): mô hình tự đếm từ rồi viết phiên bản thứ hai
RAW2_WORDCOUNT = ("A person is cooking and serving a dish with fried chicken, noodles in broth soup garnished by green "
                  "herbs on top of the plate. 25 words: A chef prepares an appetizing meal featuring crispy fritters "
                  "served over rice noodle strips.")
RAW2_LESS = ("Food preparation and serving in a street food market with various dishes. 25 words or less: A short clip "
             "of people preparing different types foods.")
RAW2_MARKUP = ("Aerial footage of a mountainous landscape with trees, houses and roads at sunset. /vidvideo titleDalat - "
               "Vietnam (2021)/ title descriptionThe video clip shows the beautiful scenery in Dalate city.")
RAW2_TRAILING = ("The video clip shows a sunset over the sea with boats and trees, transitioning to an evening view of "
                 "lights on land. 25 words.")


def test_clean_cuts_word_count_meta_and_markup():
    assert clean_description(RAW2_WORDCOUNT).endswith("on top of the plate.")
    assert "25 words" not in clean_description(RAW2_LESS)
    assert clean_description(RAW2_MARKUP) == ("Aerial footage of a mountainous landscape with trees, houses and roads "
                                              "at sunset.")
    assert clean_description(RAW2_TRAILING).endswith("lights on land.")


def test_clean_short_first_sentence_takes_next():
    out = clean_description("Food is visible. A cook stirs noodles in a large pot at a street stall.")
    assert out.count(".") == 2


def test_short_speech_tail_merged():
    seg = Segment(0, 0.0, 28.9, "speech")
    pieces = [piece(0.0, 9.0), piece(9.5, 18.0), piece(18.4, 27.9), piece(28.1, 28.9, "Hết")]
    parts = split_speech_by_pieces(seg, pieces, 10.0)
    assert len(parts) == 3 and parts[-1][0].end == 28.9
    assert parts[-1][1][-1]["text"] == "Hết"
