"""Test hậu xử lý đầu ra mô hình ngôn ngữ, dùng câu thật từ lần chạy thử (Qwen2.5-7B-Instruct, 19/10/2026)."""

from src.common.schema import Segment
from src.fusion.configs import VARIANTS
from src.fusion.run import repost
from src.postprocess.text import clean_caption, clean_hashtags, guard_subtitle, word_diff

# q001, đoạn 0: mô hình bỏ mất câu đầu và cụm "cành đào nha"
T0 = ("Mấy thành phố khác thì mình không biết Chứ ở thành phố Nha Trang thì trong túi có 10 ngàn, 20 ngàn "
      "Thì cũng có một bữa trưa ngon lành cành đào nha Đường Nguyễn Hữu Hưng thì có mấy tiệm bánh canh lặn")
S0 = ("Chứ ở thành phố Nha Trang thì trong túi có 10 ngàn, 20 ngàn. Thì cũng có một bữa trưa ngon lành. "
      "Đường Nguyễn Hữu Hưng thì có mấy tiệm bán bánh canh.")
# q001, đoạn 1: giữ đủ lời, chỉ thêm dấu câu và đổi "vô" -> "vào"
T1 = ("Chỗ này thì bán bánh canh bột lọc và bánh canh bún Chỉ có 8k một tô thôi Thêm tô chả 10k nữa là tổng "
      "cộng 18k Trộn chung vô như thế này ăn nó bao phê bao rỉ luôn nè")
S1 = ("Chỗ này thì bán bánh canh bột lọc và bánh canh bún. Chỉ có 8k một tô thôi. Thêm tô chả 10k nữa là tổng "
      "cộng 18k. Trộn chung vào như thế này, ăn nó bao phê bao rỉ luôn nè.")


def test_guard_rejects_dropped_content():
    text, diff, fell_back = guard_subtitle(T0, S0)
    assert fell_back and text == T0
    assert word_diff(T0, S0).deletion_ratio > 0.15


def test_guard_keeps_faithful_edit_and_finds_real_corrections():
    text, diff, fell_back = guard_subtitle(T1, S1)
    assert not fell_back and text == S1
    assert diff.corrections == [("vô", "vào")]  # code tự tìm, không tin danh sách mô hình tự khai
    assert diff.deleted == 0


def test_word_diff_on_real_fix():
    d = word_diff("mình mua ly chì trắng miệng chỉ có 8k", "Mình mua ly chè trắng miệng, chỉ có 8k.")
    assert d.corrections == [("chì", "chè")] and d.deleted == 0


def test_guard_empty_output_falls_back():
    assert guard_subtitle(T1, "")[2] is True


def test_clean_caption_removes_hashtags_emoji_and_second_caption():
    raw = ("Hòa mình vào khung cảnh hoàng hôn lung linh trên biển và ven sông, cảm giác thật thư giãn! 🌅✨\n"
           "Đón hoàng hôn trên biển và tận hưởng ánh sáng cuối ngày.")
    assert clean_caption(raw) == "Hòa mình vào khung cảnh hoàng hôn lung linh trên biển và ven sông, cảm giác thật thư giãn!"
    raw2 = "Thưởng thức món gà rán thơm phức! 🍳🔥 #GàRán #MìXào #ChợĐêm"
    assert clean_caption(raw2) == "Thưởng thức món gà rán thơm phức!"


def test_clean_caption_limits_sentences():
    assert clean_caption("Một. Hai. Ba. Bốn. Năm.").count(".") == 3


def test_clean_hashtags_unifies_style():
    tags = ["#NhaTrang", "#BánhCanh", "#nhatrang", "#ẨmThựcViệtNam", "#ChèTrắng", "#Đà_Nẵng", "#"]
    assert clean_hashtags(tags) == ["#nhatrang", "#banhcanh", "#amthucvietnam", "#chetrang", "#danang"]


def test_repost_on_stored_result():
    segs = [Segment(0, 0.0, 9.5, "speech"), Segment(1, 9.5, 18.4, "speech")]
    stored = {"variant": "ablation_tv", "llm_retries": 0, "gate": [],
              "segments": [{"segment_idx": 0, "subtitle_segment": S0, "corrections": [{"original": "Thì", "corrected": "Thì"}]},
                           {"segment_idx": 1, "subtitle_segment": S1, "corrections": []}],
              "video": {"caption": "Ăn trưa ở Nha Trang! 🍜 #NhaTrang", "hashtags": ["#NhaTrang", "#BánhCanh"]}}
    out = repost(stored, segs, {0: T0, 1: T1}, {}, VARIANTS["ablation_tv"])
    s0, s1 = out["segments"]
    assert s0["fallback"] and s0["subtitle_segment"] == T0 and s0["subtitle_raw"] == S0
    assert s0["llm_corrections"] == [{"original": "Thì", "corrected": "Thì"}]
    assert not s1["fallback"] and s1["corrections"] == [{"original": "vô", "corrected": "vào"}]
    assert out["video"]["caption"] == "Ăn trưa ở Nha Trang!"
    assert out["video"]["hashtags"] == ["#nhatrang", "#banhcanh"]


def test_repost_skips_caption_without_input():
    segs = [Segment(0, 0.0, 6.8, "non_speech")]
    stored = {"variant": "ablation_t", "llm_retries": 0, "gate": [], "segments": [],
              "video": {"caption": "Cách làm bánh mì nướng thơm lừng!", "hashtags": ["#banhmi"]}}
    out = repost(stored, segs, {}, {0: "Aerial footage of mountains."}, VARIANTS["ablation_t"])
    assert out["video"]["skipped"] and out["video"]["caption"] == ""


def test_guard_rejects_short_proper_name_deletion():
    # q002 đoạn 1: mô hình bỏ mất "Bầu trắng" (địa điểm số 1), chỉ ~5% số từ
    t = ("Bởi không biết ở thành phố xinh đẹp này có các địa điểm vui chơi nào Hãy cùng mình lưu lại ngay 10 "
         "địa điểm du lịch Phan Thiết dưới đây Để có một chuyến đi với những trải nghiệm tuyệt vời nhất nhé Bầu trắng")
    s = ("Bởi không biết ở thành phố xinh đẹp này có các địa điểm vui chơi nào, hãy cùng mình lưu lại ngay 10 "
         "địa điểm du lịch Phan Thiết dưới đây để có một chuyến đi với những trải nghiệm tuyệt vời nhất nhé.")
    d = word_diff(t, s)
    assert d.deletion_ratio < 0.15 and d.max_deleted_span == 2
    assert guard_subtitle(t, s)[2] is True


def test_guard_allows_single_filler_drops():
    # bỏ lẻ một từ đệm trong câu dài: chấp nhận
    t = "thì hai con đường này bán nhiều đồ ăn ngon và rẻ lắm luôn"
    s = "Hai con đường này bán nhiều đồ ăn ngon và rẻ lắm luôn."
    assert guard_subtitle(t, s)[2] is False
    # bỏ nhiều từ đệm (3/11 từ) thì vượt ngưỡng tỉ lệ: dùng lại transcript
    assert guard_subtitle("thì hai cái con đường này nó bán nhiều đồ ăn ngon",
                          "Hai con đường này bán nhiều đồ ăn ngon.")[2] is True


def test_guard_rejects_invented_sentence():
    # q001 đoạn 0, Vistral-7B-Chat (20/10/2026): giữ đủ lời nhưng bịa thêm 24 từ ở cuối
    s = (T0 + " Quán bà Tám, quán bà Tư, quán bà Năm. Mấy cái đó là rẻ nhất rồi. "
         "20 ngàn là có thể ăn được rồi.")
    text, diff, fell_back = guard_subtitle(T0, s)
    assert fell_back and text == T0
    assert diff.deleted == 0 and diff.max_inserted_span > 3
    # đổi một từ thành hai từ ("chì" -> "chè đậu") vẫn chấp nhận
    t = "mình mua ly chì trắng miệng chỉ có 8k"
    assert guard_subtitle(t, "Mình mua ly chè đậu trắng miệng, chỉ có 8k.")[2] is False


def test_ground_hashtags_drops_unsupported_tags():
    from src.postprocess.text import ground_hashtags

    evidence = ("chỗ này bán bánh canh bột lọc ở thành phố nha trang đường nguyễn hữu hưng\n"
                "[00:00-00:05] A street food stall selling fried chicken and noodles.")
    tags = ["#nhatrang", "#banhcanh", "#banhcanhbotloc", "#hanoistreetfood", "#hanoi", "#amthuc",
            "#dulichnhatrang", "#streetfood", "#michien", "#lan"]
    kept, dropped = ground_hashtags(tags, evidence)
    assert kept == ["#nhatrang", "#banhcanh", "#banhcanhbotloc", "#amthuc", "#dulichnhatrang", "#streetfood"]
    assert dropped == ["#hanoistreetfood", "#hanoi", "#michien", "#lan"]


def test_summarize_calls():
    from src.fusion.vistral import summarize_calls

    st = summarize_calls([{"prompt_tokens": 500, "new_tokens": 256, "sec": 20.0, "hit_max": True},
                          {"prompt_tokens": 400, "new_tokens": 64, "sec": 12.0, "hit_max": False}])
    assert st["calls"] == 2 and st["new_tokens"] == 320 and st["tokens_per_sec"] == 10.0
    assert st["hit_max_new_tokens"] == 1
    assert summarize_calls([]) == {"calls": 0}


def test_single_device_dispatch_patch_forces_hooks(monkeypatch):
    # Kaggle (20/10/2026): transformers 4.39 + accelerate mới, Vistral 4-bit trên 1 GPU → model.to() lỗi
    import types

    import transformers

    from src.fusion import vistral

    seen = {}

    def fake_dispatch(model, device_map=None, force_hooks=False, **kw):
        seen.update(device_map=device_map, force_hooks=force_hooks)

    fake = types.SimpleNamespace(dispatch_model=fake_dispatch)
    monkeypatch.setattr(transformers, "modeling_utils", fake, raising=False)
    vistral._patch_single_device_dispatch()
    fake.dispatch_model("m", device_map={"": 0})
    assert seen == {"device_map": {"": 0}, "force_hooks": True}
    patched = fake.dispatch_model
    vistral._patch_single_device_dispatch()  # gọi lại không bọc thêm lớp nữa
    assert fake.dispatch_model is patched
