"""Sinh slide báo cáo khoá luận (15 slide) bằng python-pptx.

python docs/slides/make_slides.py  ->  docs/slides/SlideBaoCao_KhoaLuan.pptx
Số trích dẫn [n] khớp danh mục tài liệu tham khảo trong báo cáo.
"""

from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = Path(__file__).with_name("SlideBaoCao_KhoaLuan.pptx")

NAVY = RGBColor(0x1F, 0x2A, 0x44)
NAVY2 = RGBColor(0x2C, 0x3A, 0x5C)
AMBER = RGBColor(0xF2, 0xA5, 0x41)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
CORAL = RGBColor(0xE7, 0x6F, 0x51)
TINT = RGBColor(0xEE, 0xF2, 0xF7)
TINT2 = RGBColor(0xFD, 0xF1, 0xE0)
GRAY = RGBColor(0x5B, 0x64, 0x75)
LGRAY = RGBColor(0xB8, 0xC0, 0xCC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x22, 0x26, 0x30)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
TOTAL = 15


# ---------------------------------------------------------------- helpers
def text(slide, x, y, w, h, content, size=16, bold=False, color=INK, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, space_after=0, name=None):
    """content: str, hoặc list đoạn; mỗi đoạn là str hoặc list run (text, {bold,color,size,italic})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [(para, {})]
        for r_text, opt in runs:
            r = p.add_run()
            r.text = r_text
            f = r.font
            f.name = opt.get("font", font)
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", italic)
            f.color.rgb = opt.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, radius=0.08, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    s.text_frame.text = ""
    return s


def badge(slide, x, y, d, label, fill=AMBER, color=NAVY, size=16):
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = BODY, Pt(size), True, color
    return c


def arrow(slide, x1, y1, x2, y2, color=GRAY, width=2.0):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def content_slide(title, n, sources=None):
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    text(s, 0.6, 0.38, 12.1, 0.8, title, size=32, bold=True, color=NAVY, font=HEAD, name="Title")
    if sources:
        text(s, 0.6, 6.92, 10.9, 0.4, "Nguồn: " + sources, size=11, color=GRAY, name="Sources")
    text(s, 11.9, 6.92, 0.85, 0.4, f"{n}/{TOTAL}", size=11, color=GRAY, align=PP_ALIGN.RIGHT, name="PageNo")
    return s


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ---------------------------------------------------------------- 1. Tiêu đề
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.7, 0.55, 11.9, 0.45, "TRƯỜNG ĐẠI HỌC CÔNG NGHIỆP THÀNH PHỐ HỒ CHÍ MINH", size=20, bold=True,
     color=WHITE, align=PP_ALIGN.CENTER)
text(s, 0.7, 1.02, 11.9, 0.4, "KHOA CÔNG NGHỆ THÔNG TIN", size=18, bold=True, color=LGRAY, align=PP_ALIGN.CENTER)
text(s, 0.7, 1.75, 11.9, 0.4, "KHOÁ LUẬN TỐT NGHIỆP", size=18, bold=True, color=AMBER, align=PP_ALIGN.CENTER)
text(s, 1.0, 2.25, 11.3, 1.7,
     "Hệ thống tự động tạo phụ đề và chú thích mô tả cho video ngắn sử dụng mô hình ngôn ngữ thị giác đa phương thức",
     size=34, bold=True, color=WHITE, font=HEAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
card = box(s, 2.4, 4.35, 8.5, 1.75, fill=NAVY2, radius=0.06)
text(s, 2.8, 4.55, 3.6, 1.7, [
    [("Giảng viên hướng dẫn", {"bold": True, "color": AMBER, "size": 16})],
    [("TS. Lê Thị Vĩnh Thanh", {"bold": True, "color": WHITE, "size": 20})],
], space_after=6)
text(s, 6.7, 4.55, 4.0, 1.7, [
    [("Sinh viên thực hiện", {"bold": True, "color": AMBER, "size": 16})],
    [("Cao Hưng Long", {"bold": True, "color": WHITE, "size": 18}), ("  –  22678621", {"color": LGRAY, "size": 18})],
    [("Trần Huỳnh Sỹ Đạt", {"bold": True, "color": WHITE, "size": 18}), ("  –  22693681", {"color": LGRAY, "size": 18})],
], space_after=6)
text(s, 0.7, 6.75, 11.9, 0.4, "Thành phố Hồ Chí Minh, năm 2026", size=14, color=LGRAY, align=PP_ALIGN.CENTER)
notes(s, "Kính chào quý thầy cô. Nhóm em gồm Cao Hưng Long và Trần Huỳnh Sỹ Đạt, dưới sự hướng dẫn của "
         "TS. Lê Thị Vĩnh Thanh, xin trình bày khoá luận: Hệ thống tự động tạo phụ đề và chú thích mô tả cho "
         "video ngắn sử dụng mô hình ngôn ngữ thị giác đa phương thức.")

# ---------------------------------------------------------------- 2. Nội dung trình bày
s = content_slide("Nội dung trình bày", 2)
items = [
    ("Bối cảnh, công trình liên quan", "Nguồn ý tưởng và khoảng trống nghiên cứu"),
    ("Mục tiêu và phạm vi", "Bài toán, đầu vào, đầu ra, quy mô dữ liệu"),
    ("Kiến trúc hệ thống", "Phân đoạn, hai luồng xử lý, Prompt Fusion"),
    ("Hai cơ chế đề xuất", "Mô tả khoảng lặng, hiệu chỉnh transcript"),
    ("Dữ liệu và thực nghiệm", "Bộ 200 video, cấu hình so sánh, chỉ số"),
    ("Kết quả bước đầu, kế hoạch", "Chạy thử, kiểm soát lỗi, tiến độ còn lại"),
]
for i, (h, sub) in enumerate(items):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 6.15, 1.55 + row * 1.7
    box(s, x, y, 5.9, 1.45, fill=TINT)
    badge(s, x + 0.3, y + 0.38, 0.7, f"{i + 1:02d}", size=18)
    text(s, x + 1.25, y + 0.3, 4.5, 0.45, h, size=20, bold=True, color=NAVY)
    text(s, x + 1.25, y + 0.8, 4.5, 0.45, sub, size=15, color=GRAY)
notes(s, "Bài trình bày gồm sáu phần, đi từ bối cảnh và các công trình liên quan đến kết quả bước đầu và kế hoạch.")

# ---------------------------------------------------------------- 3. Bối cảnh
s = content_slide("Bối cảnh và lý do chọn đề tài", 3, "[1] Shen et al., 2023; [2] InternVideo2, 2024; [7] Brimont et al., 2026")
rows = [
    ("Nhu cầu", "Video ngắn trên TikTok, Facebook Reels, YouTube Shorts cần phụ đề, caption và hashtag nhanh; "
                "làm tay tốn thời gian, công cụ tự động chủ yếu tối ưu cho tiếng Anh."),
    ("Học thuật", "Video captioning thiên về hình ảnh; lời nói chứa thông tin không suy ra được từ hình ảnh "
                  "nhưng còn ít được khai thác [1]."),
    ("Công nghệ", "Mô hình ngôn ngữ thị giác cho video (Video-LLM) phát triển nhanh từ 2023 [2], [7], "
                  "nhưng đánh giá chủ yếu trên dữ liệu tiếng Anh."),
]
for i, (h, b) in enumerate(rows):
    y = 1.5 + i * 1.65
    badge(s, 0.6, y + 0.1, 0.75, str(i + 1), fill=TEAL, color=WHITE, size=20)
    text(s, 1.6, y, 5.6, 0.4, h, size=20, bold=True, color=NAVY)
    text(s, 1.6, y + 0.45, 5.6, 1.1, b, size=15, color=INK)
box(s, 7.75, 1.5, 4.95, 4.85, fill=NAVY, radius=0.05)
text(s, 8.15, 1.8, 4.2, 0.5, "Bài toán của đề tài", size=22, bold=True, color=AMBER, font=HEAD)
text(s, 8.15, 2.45, 4.2, 3.7, [
    [("Đầu vào  ", {"bold": True, "color": AMBER}), ("video ngắn tiếng Việt ≤ 60 giây, có hoặc không có lời thoại", {"color": WHITE})],
    [("Đầu ra  ", {"bold": True, "color": AMBER}), ("phụ đề SRT gồm lời thoại đã hiệu chỉnh và mô tả cảnh, một caption, 5–8 hashtag", {"color": WHITE})],
    [("Cách làm  ", {"bold": True, "color": AMBER}), ("dùng mô hình nền tảng có sẵn, kết hợp lời nói và hình ảnh qua prompt, không huấn luyện lại", {"color": WHITE})],
], size=17, space_after=14)
notes(s, "Lý do chọn đề tài đến từ ba phía: nhu cầu thực tế, khoảng trống học thuật về vai trò của âm thanh "
         "trong mô tả video, và sự phát triển của các Video-LLM vốn chủ yếu được đánh giá trên tiếng Anh.")

# ---------------------------------------------------------------- 4. Nguồn ý tưởng: kết hợp đa phương thức
s = content_slide("Nguồn ý tưởng: kết hợp lời nói và hình ảnh", 4,
                  "[1] Shen et al., arXiv 2023; [5] Yang et al., CVPR 2023; [6] Zhang et al., arXiv 2023; [25] Zeng et al., arXiv 2022")
hdr = ["Công trình", "Ý tưởng chính", "Đề tài kế thừa"]
data = [
    ("[1] Exploring the role of audio in video captioning (Shen et al., 2023)",
     "Lời nói mang thông tin mà hình ảnh không có; captioning bỏ phí âm thanh",
     "Kết hợp transcript với mô tả hình ảnh trong mọi bước sinh văn bản"),
    ("[5] Vid2Seq (Yang et al., CVPR 2023)",
     "Dùng transcript lời nói làm tín hiệu bổ sung cho mô tả video",
     "Đưa transcript toàn video vào lượt sinh caption và hashtag"),
    ("[25] Socratic Models (Zeng et al., 2022)",
     "Ghép các mô hình nền tảng qua ngôn ngữ tự nhiên, mô hình ngôn ngữ tổng hợp",
     "Prompt Fusion: chuyển âm thanh, hình ảnh thành văn bản rồi đưa vào Vistral-7B-Chat"),
    ("[6] Video-LLaMA (Zhang et al., 2023)",
     "Học chung token âm thanh và hình ảnh, huấn luyện đầu-cuối",
     "Hướng đối chứng: đề tài kết hợp ở mức prompt, không huấn luyện lại"),
]
tbl = s.shapes.add_table(len(data) + 1, 3, Inches(0.6), Inches(1.45), Inches(12.1), Inches(5.2)).table
for j, w in enumerate([4.1, 4.0, 4.0]):
    tbl.columns[j].width = Inches(w)
for i in range(len(data) + 1):
    for j in range(3):
        cell = tbl.cell(i, j)
        cell.margin_left = cell.margin_right = Inches(0.12)
        cell.margin_top = cell.margin_bottom = Inches(0.08)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else WHITE)
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = hdr[j] if i == 0 else data[i - 1][j]
        r.font.name = BODY
        r.font.size = Pt(16 if i == 0 else 14)
        r.font.bold = i == 0 or j == 0
        r.font.color.rgb = WHITE if i == 0 else (NAVY if j == 0 else INK)
notes(s, "Ý tưởng kết hợp lời nói với hình ảnh dựa trên Shen và cộng sự cùng Vid2Seq. Cách kết hợp bằng prompt "
         "dựa trên Socratic Models: các mô hình nền tảng trao đổi qua văn bản. Video-LLaMA là hướng huấn luyện "
         "đầu-cuối mà đề tài không chọn vì chi phí và vì chưa hỗ trợ tốt tiếng Việt.")

# ---------------------------------------------------------------- 5. Nguồn ý tưởng: hai cơ chế
s = content_slide("Nguồn ý tưởng: hai cơ chế đề xuất", 5,
                  "[19] Reimers & Gurevych, 2019; [20] Chen et al., 2024; [21] Chen et al., NeurIPS 2023; [22] W3C WCAG 2.1; [23] Sanabria et al., 2018")
for k, (title, refs, ours, color) in enumerate([
    ("Hiệu chỉnh transcript bằng ngữ cảnh hình ảnh",
     [("[21] HyPoradise", "mô hình ngôn ngữ lớn sửa lỗi đầu ra nhận dạng giọng nói"),
      ("[23] How2", "ngữ cảnh hình ảnh hỗ trợ hiểu lời nói trong video")],
     "Đưa mô tả hình ảnh vào prompt sửa lỗi ASR tiếng Việt; so sánh với sửa chỉ bằng văn bản", TEAL),
    ("Mô tả bổ sung cho khoảng lặng",
     [("[22] WCAG Audio Description", "mô tả hình ảnh đặt vào quãng lặng, chỉ nêu điều chưa nói"),
      ("[19] Sentence-BERT, [20] BGE-M3", "đo độ tương đồng ngữ nghĩa đa ngôn ngữ")],
     "Chỉ chèn mô tả cảnh khi khoảng lặng đủ dài và mô tả mang thông tin mới so với lời thoại", CORAL),
]):
    x = 0.6 + k * 6.2
    box(s, x, 1.5, 5.9, 5.1, fill=TINT)
    badge(s, x + 0.35, 1.8, 0.7, "AB"[k], fill=color, color=WHITE, size=20)
    text(s, x + 1.25, 1.75, 4.4, 0.85, title, size=20, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    for i, (r, d) in enumerate(refs):
        text(s, x + 0.4, 2.85 + i * 0.95, 5.1, 0.9, [[(r, {"bold": True, "color": color}), (": " + d, {})]], size=15)
    box(s, x + 0.35, 4.85, 5.2, 1.5, fill=WHITE, radius=0.08)
    text(s, x + 0.6, 5.0, 4.75, 1.25, [[("Đề tài: ", {"bold": True, "color": NAVY}), (ours, {})]], size=15,
         anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Hai cơ chế đề xuất đều có gốc từ tài liệu: hiệu chỉnh lỗi ASR bằng LLM của HyPoradise, mở rộng thêm "
         "ngữ cảnh hình ảnh theo hướng How2; và nguyên tắc mô tả âm thanh của WCAG, hiện thực bằng độ tương đồng "
         "BGE-M3 hoặc để mô hình ngôn ngữ tự quyết định.")

# ---------------------------------------------------------------- 6. Khoảng trống
s = content_slide("Khoảng trống nghiên cứu", 6, "[8] Do, 2022; [9] Lam et al., 2020; [10] Cao et al., VLSP 2025")
gaps = [
    ("Tiếng Việt", "Nghiên cứu trong nước mới ở từng bài toán riêng: nhận dạng giọng nói (VLSP [8], [10]) và chú thích "
                   "ảnh tĩnh (UIT-ViIC [9]); chưa có hệ thống phụ đề, caption, hashtag cho video ngắn tiếng Việt."),
    ("Video không lời", "Nhiều hệ thống ngầm định video luôn có lời thoại, trong khi video chỉ có nhạc nền vẫn cần được "
                        "mô tả."),
    ("Video có lời", "Chưa khảo sát cho tiếng Việt khi nào mô tả hình ảnh thật sự bổ sung cho lời nói, và việc dùng hình "
                     "ảnh để sửa lỗi nhận dạng giọng nói."),
]
for i, (h, b) in enumerate(gaps):
    x = 0.6 + i * 4.1
    box(s, x, 1.55, 3.85, 4.05, fill=TINT if i != 2 else TINT2)
    badge(s, x + 0.35, 1.85, 0.8, str(i + 1), fill=NAVY, color=AMBER, size=22)
    text(s, x + 0.35, 2.9, 3.2, 0.5, h, size=21, bold=True, color=NAVY)
    text(s, x + 0.35, 3.5, 3.2, 2.9, b, size=15)
box(s, 0.6, 5.85, 12.1, 0.85, fill=NAVY, radius=0.12)
text(s, 0.9, 5.85, 11.5, 0.85, [[("Đề tài: ", {"bold": True, "color": AMBER}), ("một pipeline thống nhất cho video ngắn tiếng Việt, chạy được với cả video có lời và không lời, và đánh giá riêng hai cơ chế cho video có lời", {"color": WHITE})]], size=16, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Từ tổng quan, nhóm xác định ba khoảng trống; khoảng trống thứ ba là nơi hai cơ chế đề xuất của đề tài hướng tới.")

# ---------------------------------------------------------------- 7. Mục tiêu và phạm vi
s = content_slide("Mục tiêu và phạm vi", 7)
goals = [
    "Xây dựng pipeline hoàn chỉnh từ video đến phụ đề SRT, caption và hashtag",
    "Kết hợp transcript và mô tả hình ảnh bằng Prompt Fusion theo từng đoạn thời gian",
    "Đề xuất bộ quyết định mô tả bổ sung cho khoảng lặng",
    "Hiệu chỉnh transcript tiếng Việt bằng ngữ cảnh hình ảnh",
    "Đánh giá bằng WER, BLEU, CIDEr, BERTScore và khảo sát người dùng",
]
text(s, 0.6, 1.45, 6.3, 0.5, "Mục tiêu", size=22, bold=True, color=TEAL)
for i, g in enumerate(goals):
    y = 2.05 + i * 0.9
    badge(s, 0.6, y, 0.55, str(i + 1), fill=TEAL, color=WHITE, size=16)
    text(s, 1.4, y - 0.15, 5.6, 0.85, g, size=16, anchor=MSO_ANCHOR.MIDDLE)
stats = [("200", "video ngắn tiếng Việt"), ("≤ 60 s", "mỗi video, định dạng MP4"),
         ("4", "chủ đề: ẩm thực, du lịch, vlog, giáo dục"), ("140 / 60", "video có lời / không lời")]
for i, (big, small) in enumerate(stats):
    col, row = i % 2, i // 2
    x, y = 7.55 + col * 2.65, 1.55 + row * 2.45
    box(s, x, y, 2.45, 2.2, fill=NAVY, radius=0.08)
    text(s, x + 0.2, y + 0.3, 2.05, 0.9, big, size=34, bold=True, color=AMBER, font=HEAD, align=PP_ALIGN.CENTER)
    text(s, x + 0.2, y + 1.25, 2.05, 0.8, small, size=14, color=WHITE, align=PP_ALIGN.CENTER)
notes(s, "Phạm vi: video không quá 60 giây thuộc bốn chủ đề, gồm cả video có lời và không lời theo tỉ lệ 70/30.")

# ---------------------------------------------------------------- 8. Kiến trúc
s = content_slide("Kiến trúc tổng thể của hệ thống", 8,
                  "[2] InternVideo2, 2024; [4] Vistral-7B-Chat, 2023; [11] Whisper, ICML 2023; [16] VAD, 2018; [17] Shot detection, 2002")
def node(x, y, w, h, title, sub, fill, tcolor=WHITE, scolor=None):
    box(s, x, y, w, h, fill=fill, radius=0.1)
    text(s, x + 0.15, y + 0.12, w - 0.3, 0.42, title, size=16, bold=True, color=tcolor, align=PP_ALIGN.CENTER)
    text(s, x + 0.15, y + 0.55, w - 0.3, h - 0.65, sub, size=13, color=scolor or tcolor, align=PP_ALIGN.CENTER)
node(0.5, 2.9, 1.9, 1.5, "Video", "≤ 60 giây, có hoặc không có lời", NAVY)
node(2.85, 2.9, 2.1, 1.5, "Tiền xử lý", "làm mờ khuôn mặt, tách âm thanh 16 kHz", NAVY2)
node(5.4, 2.9, 2.1, 1.5, "Phân đoạn", "VAD [16] + chuyển cảnh [17] → đoạn S1…Sn", NAVY2)
node(7.95, 1.45, 2.25, 1.45, "Luồng âm thanh", "Whisper-large-v3 [11] → transcript Ti", TEAL)
node(7.95, 4.4, 2.25, 1.45, "Luồng hình ảnh", "InternVideo2-Chat [2] → mô tả Vi", CORAL)
node(10.65, 2.85, 2.2, 1.6, "Prompt Fusion", "Vistral-7B-Chat [4] + cổng khoảng lặng + hiệu chỉnh", AMBER, NAVY)
for (x1, y1, x2, y2) in [(2.4, 3.65, 2.85, 3.65), (4.95, 3.65, 5.4, 3.65), (7.5, 3.4, 7.95, 2.3),
                         (7.5, 3.9, 7.95, 5.0), (10.2, 2.2, 10.65, 3.1), (10.2, 5.1, 10.65, 4.2)]:
    arrow(s, x1, y1, x2, y2)
box(s, 0.5, 5.55, 7.0, 1.05, fill=TINT, radius=0.1)
text(s, 0.75, 5.62, 6.6, 0.9, [[("Đầu ra: ", {"bold": True, "color": NAVY}),
                                ("phụ đề SRT (lời thoại đã hiệu chỉnh + [mô tả cảnh]), caption, hashtag", {})]],
     size=16, anchor=MSO_ANCHOR.MIDDLE)
text(s, 8.0, 6.05, 4.85, 0.6, "Mô hình nạp tuần tự, lượng tử hóa 4-bit để vừa GPU T4 16GB", size=13, color=GRAY,
     italic=True, align=PP_ALIGN.RIGHT)
notes(s, "Video được làm mờ khuôn mặt, tách âm thanh, rồi chia thành các đoạn thời gian. Đoạn có lời qua Whisper, "
         "mọi đoạn đều qua InternVideo2-Chat. Prompt Fusion với Vistral-7B-Chat sinh phụ đề từng đoạn, rồi caption "
         "và hashtag cho toàn video.")

# ---------------------------------------------------------------- 9. Phân đoạn
s = content_slide("Phân đoạn video theo thời gian", 9, "[11] Whisper, 2023; [16] Gelly & Gauvain, 2018; [17] Hanjalic, 2002")
text(s, 0.6, 1.45, 5.9, 1.2, "Hợp nhất ranh giới giọng nói (Silero VAD + xác suất không có giọng nói của Whisper) và "
                              "ranh giới chuyển cảnh (PySceneDetect). Cắt tại mọi ranh giới cho đoạn quá vụn: một "
                              "video 13,5 giây bị chia 13 đoạn, nên thêm quy tắc gộp:", size=15)
rules = [("0,4 s", "gộp hai điểm cắt gần nhau"), ("0,8 s", "đoạn ngắn hơn gộp vào đoạn kề"),
         ("2,5 – 8 s", "độ dài đoạn không lời: đủ để đọc, không quá thưa"),
         ("10 s", "đoạn lời dài hơn được chia tại ranh giới câu Whisper"),
         ("Lời nói", "không bị cắt ngang bởi chuyển cảnh")]
for i, (k, v) in enumerate(rules):
    y = 2.85 + i * 0.72
    box(s, 0.6, y, 1.55, 0.58, fill=NAVY, radius=0.2)
    text(s, 0.6, y, 1.55, 0.58, k, size=15, bold=True, color=AMBER, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.35, y, 4.3, 0.58, v, size=15, anchor=MSO_ANCHOR.MIDDLE)
text(s, 7.1, 1.45, 5.6, 0.45, "Minh họa: một video 30 giây sau phân đoạn", size=17, bold=True, color=NAVY)
segs = [(0, 9.5, "speech"), (9.5, 18.4, "speech"), (18.4, 21.6, "gap"), (21.6, 27.0, "speech"), (27.0, 30.0, "nonspeech")]
X0, W = 7.1, 5.6
colors = {"speech": TEAL, "gap": AMBER, "nonspeech": LGRAY}
for a, b, t in segs:
    box(s, X0 + W * a / 30 + 0.02, 2.2, W * (b - a) / 30 - 0.04, 0.9, fill=colors[t], shape=MSO_SHAPE.RECTANGLE)
for sec in (0, 10, 20, 30):
    text(s, X0 + W * sec / 30 - 0.3, 3.18, 0.6, 0.3, f"{sec}s", size=11, color=GRAY, align=PP_ALIGN.CENTER)
for i, (t, lab, d) in enumerate([("speech", "Có lời", "→ Whisper + mô tả hình ảnh → phụ đề lời thoại đã hiệu chỉnh"),
                                 ("gap", "Khoảng lặng", "→ bộ quyết định: có chèn [mô tả cảnh] hay không"),
                                 ("nonspeech", "Không lời", "→ mô tả cảnh dựa trên hình ảnh")]):
    y = 3.85 + i * 0.85
    box(s, 7.1, y + 0.08, 0.45, 0.45, fill=colors[t], shape=MSO_SHAPE.RECTANGLE)
    text(s, 7.75, y, 4.95, 0.8, [[(lab + " ", {"bold": True, "color": NAVY}), (d, {})]], size=15)
notes(s, "Phân đoạn là đơn vị xử lý xuyên suốt. Các ngưỡng là tham số cấu hình, được rút ra từ chạy thử trên video thật.")

# ---------------------------------------------------------------- 10. Prompt Fusion
s = content_slide("Prompt Fusion theo từng đoạn", 10, "[15] Brown et al., NeurIPS 2020; [25] Zeng et al., 2022")
cards = [
    ("Đoạn có lời", TEAL, "[TRANSCRIPT] Ti + [VISUAL] Vi",
     "Phụ đề giữ đủ lời người nói, thêm dấu câu, sửa từ nhận dạng sai; Vi là bằng chứng bổ sung"),
    ("Đoạn không lời", CORAL, "[VISUAL] Vi",
     "Một câu mô tả cảnh khách quan, đặt trong ngoặc vuông; không thêm chi tiết ngoài Vi"),
    ("Toàn video", AMBER, "Transcript tổng hợp + mô tả hình ảnh tổng hợp",
     "Caption 1–3 câu và 5–8 hashtag chỉ dùng nội dung có trong đầu vào"),
]
for i, (h, c, inp, out) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 1.5, 3.85, 4.05, fill=TINT)
    box(s, x, 1.5, 3.85, 0.75, fill=c, radius=0.15)
    text(s, x + 0.25, 1.5, 3.4, 0.75, h, size=20, bold=True, color=WHITE if c != AMBER else NAVY,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, 2.5, 3.3, 0.35, "Đầu vào", size=13, bold=True, color=GRAY)
    text(s, x + 0.3, 2.85, 3.3, 0.85, inp, size=15, bold=True, color=NAVY)
    text(s, x + 0.3, 3.75, 3.3, 0.35, "Đầu ra (JSON)", size=13, bold=True, color=GRAY)
    text(s, x + 0.3, 4.1, 3.3, 1.35, out, size=15)
box(s, 0.6, 5.8, 12.1, 0.9, fill=NAVY, radius=0.12)
text(s, 0.9, 5.8, 11.5, 0.9, [[("Cấu trúc mỗi prompt: ", {"bold": True, "color": AMBER}),
                               ("vai trò · chỉ thị · ngữ cảnh · định dạng JSON, kèm 1–3 ví dụ few-shot [15]; "
                                "các mô hình trao đổi qua văn bản theo hướng Socratic Models [25]", {"color": WHITE})]],
     size=15, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Hai mẫu prompt mức đoạn và một mẫu mức toàn video. Đầu ra dạng JSON để phân tích tự động; sai định dạng "
         "thì gửi lại prompt kèm nhắc nhở.")

# ---------------------------------------------------------------- 11. Hai cơ chế
s = content_slide("Hai cơ chế đề xuất", 11, "[20] BGE-M3, 2024; [21] HyPoradise, 2023; [22] W3C WCAG 2.1")
box(s, 0.6, 1.5, 5.95, 5.15, fill=TINT)
text(s, 0.9, 1.7, 5.4, 0.5, "A. Bộ quyết định khoảng lặng", size=21, bold=True, color=CORAL)
text(s, 0.9, 2.3, 5.4, 0.9, "Khoảng lặng Si bị bỏ qua nếu ngắn hơn dmin, hoặc mô tả Vi không mang thông tin mới so "
                             "với lời thoại liền trước và liền sau Tctx.", size=15)
for i, (k, v) in enumerate([("Cổng độ tương đồng", "cos(BGE-M3(Vi), BGE-M3(Tctx)) ≥ θ → bỏ qua [20]"),
                            ("Cổng mô hình ngôn ngữ", "Vistral trả về needed = true / false"),
                            ("Đối chứng", "luôn mô tả mọi khoảng lặng")]):
    y = 3.45 + i * 0.95
    box(s, 0.9, y, 5.35, 0.8, fill=WHITE, radius=0.12)
    text(s, 1.1, y, 5.0, 0.8, [[(k + ": ", {"bold": True, "color": NAVY}), (v, {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
box(s, 6.75, 1.5, 5.95, 5.15, fill=TINT)
text(s, 7.05, 1.7, 5.4, 0.5, "B. Hiệu chỉnh transcript", size=21, bold=True, color=TEAL)
text(s, 7.05, 2.3, 5.4, 0.9, "Mô hình ngôn ngữ sửa từ không hợp ngữ cảnh câu, dùng mô tả hình ảnh làm bằng chứng "
                              "bổ sung [21]; không đổi tên riêng khi không có căn cứ.", size=15)
for i, (k, v) in enumerate([("Thô", "transcript của Whisper-large-v3"),
                            ("Chỉ văn bản", "Vistral chỉ nhận Ti"),
                            ("Có hình ảnh", "Vistral nhận Ti và Vi")]):
    y = 3.45 + i * 0.95
    box(s, 7.05, y, 5.35, 0.8, fill=WHITE, radius=0.12)
    text(s, 7.25, y, 5.0, 0.8, [[(k + ": ", {"bold": True, "color": NAVY}), (v, {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Cơ chế A đo bằng precision, recall, F1 so với nhãn của hai người gán nhãn. Cơ chế B đo bằng WER của ba "
         "cấu hình; từ đã sửa được xác định bằng so khớp từng từ chứ không dựa vào danh sách mô hình tự khai.")

# ---------------------------------------------------------------- 12. Kiểm soát lỗi
s = content_slide("Kiểm soát lỗi của mô hình ngôn ngữ", 12)
hdr = ["Lỗi quan sát khi chạy thử", "Quy tắc hậu xử lý"]
data = [
    ("Cắt bớt lời, bỏ tên địa điểm “Bầu Trắng”, “Kê Gà”", "Mất > 15% số từ hoặc xóa liền ≥ 2 từ → dùng lại transcript"),
    ("Vistral viết thêm câu “Quán bà Tám, quán bà Tư…” (21–24 từ)", "Thêm > 15% số từ hoặc thêm liền > 3 từ → dùng lại transcript"),
    ("Caption có emoji, chèn hashtag, viết hai caption", "Bỏ emoji, hashtag; giữ đoạn đầu, tối đa 3 câu"),
    ("Hashtag bịa: #hanoi cho video quay ở Nha Trang", "Chỉ giữ hashtag có trong lời thoại, mô tả hình ảnh hoặc phụ đề"),
    ("Danh sách từ đã sửa do mô hình tự khai không khớp câu", "Tự tính từ đã sửa bằng so khớp từng từ"),
]
tbl = s.shapes.add_table(len(data) + 1, 2, Inches(0.6), Inches(1.45), Inches(12.1), Inches(4.5)).table
tbl.columns[0].width, tbl.columns[1].width = Inches(6.05), Inches(6.05)
for i in range(len(data) + 1):
    for j in range(2):
        cell = tbl.cell(i, j)
        cell.margin_left = cell.margin_right = Inches(0.15)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else WHITE)
        p = cell.text_frame.paragraphs[0]
        cell.text_frame.word_wrap = True
        r = p.add_run()
        r.text = hdr[j] if i == 0 else data[i - 1][j]
        r.font.name, r.font.size = BODY, Pt(16 if i == 0 else 15)
        r.font.bold = i == 0
        r.font.color.rgb = WHITE if i == 0 else (INK if j == 0 else NAVY)
text(s, 0.6, 6.35, 12.1, 0.4, "Nguyên văn đầu ra của mô hình được lưu lại để áp dụng lại quy tắc mà không phải chạy lại mô hình.",
     size=13, color=GRAY, italic=True)
notes(s, "Các quy tắc này rút ra trực tiếp từ lỗi quan sát được khi chạy thử, không phụ thuộc mô hình cụ thể.")

# ---------------------------------------------------------------- 13. Dữ liệu và thực nghiệm
s = content_slide("Dữ liệu và thiết kế thực nghiệm", 13, "[24] Cohen, 1960")
for i, (big, small, c) in enumerate([("200", "video YouTube Shorts", NAVY), ("140 / 60", "có lời / không lời", NAVY),
                                     ("40", "tập dev: chọn tham số", TEAL), ("160", "tập test: chạy một lần", CORAL)]):
    x = 0.6 + i * 3.08
    box(s, x, 1.45, 2.85, 1.5, fill=c, radius=0.1)
    text(s, x, 1.55, 2.85, 0.8, big, size=32, bold=True, color=AMBER if c == NAVY else WHITE, font=HEAD,
         align=PP_ALIGN.CENTER)
    text(s, x, 2.35, 2.85, 0.5, small, size=14, color=WHITE, align=PP_ALIGN.CENTER)
cols = [
    ("Cấu hình so sánh", ["Ablation: chỉ T, chỉ V, T + V", "Khoảng lặng: luôn mô tả, độ tương đồng, mô hình ngôn ngữ",
                          "Hiệu chỉnh: thô, chỉ văn bản, có hình ảnh"]),
    ("Chỉ số", ["WER theo âm tiết cho nhận dạng giọng nói", "BLEU, CIDEr, BERTScore cho caption, mô tả cảnh",
                "Precision, recall, F1 và Cohen's κ [24]", "Khảo sát người dùng thang Likert 5 mức"]),
    ("Dữ liệu tham chiếu", ["Transcript: phụ đề có sẵn, bản nháp", "Caption: tiêu đề của tác giả",
                            "Hashtag: hashtag của tác giả", "Nhãn khoảng lặng: 2 người gán độc lập"]),
]
for k, (h, lines) in enumerate(cols):
    x = 0.6 + k * 4.1
    box(s, x, 3.2, 3.85, 3.0, fill=TINT)
    text(s, x + 0.3, 3.38, 3.3, 0.45, h, size=19, bold=True, color=NAVY)
    text(s, x + 0.3, 3.95, 3.3, 2.65, [[("•  " + l, {})] for l in lines], size=14, space_after=8)
notes(s, "Mọi tham số chọn trên tập dev 40 video, tập test 160 video chỉ chạy một lần. Hạn chế: transcript và caption "
         "tham chiếu lấy từ phụ đề và tiêu đề có sẵn, chưa được rà soát thủ công toàn bộ.")

# ---------------------------------------------------------------- 14. Kết quả chạy thử
s = content_slide("Kết quả chạy thử trên 3 video", 14)
cd = CategoryChartData()
cd.categories = ["Transcript + hình ảnh", "Chỉ transcript"]
cd.add_series("Qwen2.5-7B (chạy thử)", (89, 87))
cd.add_series("Vistral-7B-Chat", (1120, 946))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.5), Inches(6.3), Inches(4.6), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Thời gian Prompt Fusion cho 3 video (giây)"
tp = ch.chart_title.text_frame.paragraphs[0]
tp.runs[0].font.size, tp.runs[0].font.bold, tp.runs[0].font.name = Pt(15), True, BODY
tp.runs[0].font.color.rgb = NAVY
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size, ch.legend.font.name = Pt(13), BODY
for ser, c in zip(ch.series, (LGRAY, AMBER)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = c
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
plot.data_labels.font.size, plot.data_labels.font.name = Pt(13), BODY
plot.data_labels.font.color.rgb = INK
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
ch.category_axis.tick_labels.font.size = Pt(13)
ch.category_axis.tick_labels.font.name = BODY
ch.value_axis.visible = False
ch.value_axis.has_major_gridlines = False
findings = [
    ("Sửa đúng", "rỉ → rẻ, chì → chè, Trài → chài, vãi → bãi", TEAL),
    ("Sửa sai", "Bầu Trắng → Bãi Trắng (tên riêng)", CORAL),
    ("Caption", "nêu đúng địa danh Ngô Đức Kế, Suối Tiên, Hòn Rơm", NAVY),
    ("Tốc độ", "Vistral chậm ~12 lần khi chia 2 GPU; đã ép chạy 1 GPU và ghi log để khắc phục", AMBER),
]
for i, (k, v, c) in enumerate(findings):
    y = 1.55 + i * 1.12
    box(s, 7.2, y, 5.5, 0.95, fill=TINT, radius=0.12)
    badge(s, 7.35, y + 0.17, 0.6, "✓" if i < 3 and i != 1 else ("!" if i == 3 else "×"), fill=c,
          color=WHITE if c != AMBER else NAVY, size=18)
    text(s, 8.15, y + 0.05, 4.4, 0.85, [[(k + ": ", {"bold": True, "color": NAVY}), (v, {})]], size=14,
         anchor=MSO_ANCHOR.MIDDLE)
text(s, 7.2, 6.1, 5.5, 0.6, "Kết quả sơ bộ để kiểm tra pipeline, chưa phải kết quả trên tập test.", size=13, color=GRAY,
     italic=True)
notes(s, "Trên ba video thử, Vistral sửa lỗi nhận dạng tốt hơn và nêu đúng địa danh trong caption, nhưng có lúc viết "
         "thêm câu (đã bị chặn) và chạy chậm. Nhóm giữ Vistral-7B-Chat theo kế hoạch và xử lý tốc độ bằng cách chạy "
         "trên một GPU.")

# ---------------------------------------------------------------- 15. Kế hoạch còn lại
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.6, 0.38, 12.1, 0.8, "Kế hoạch hoàn thành", size=32, bold=True, color=WHITE, font=HEAD)
steps = [("22–24/10", "Chạy tập dev 40 video, tính cổng độ tương đồng"),
         ("24–28/10", "Chọn ngưỡng, gán nhãn khoảng lặng trên tập dev"),
         ("28/10–2/11", "Chạy tập test 160 video một lần"),
         ("2–6/11", "Chấm điểm, bảng và biểu đồ, khảo sát người dùng"),
         ("6–15/11", "Hoàn thiện báo cáo, demo, nộp khoá luận")]
for i, (d, t) in enumerate(steps):
    x = 0.6 + i * 2.5
    badge(s, x + 0.85, 1.7, 0.6, str(i + 1), fill=AMBER, color=NAVY, size=18)
    if i < len(steps) - 1:
        arrow(s, x + 1.55, 2.0, x + 3.25, 2.0, color=LGRAY, width=1.5)
    text(s, x, 2.55, 2.3, 0.45, d, size=17, bold=True, color=AMBER, align=PP_ALIGN.CENTER)
    text(s, x, 3.05, 2.3, 1.4, t, size=15, color=WHITE, align=PP_ALIGN.CENTER)
box(s, 0.6, 4.45, 12.1, 1.05, fill=NAVY2, radius=0.1)
text(s, 0.9, 4.45, 11.5, 1.05, [[("Hướng phát triển: ", {"bold": True, "color": AMBER}),
                                 ("đọc chữ trên màn hình (OCR), video dài hơn 60 giây, tăng tốc mô hình ngôn ngữ, demo Web/REST API", {"color": WHITE})]], size=16, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 5.95, 12.1, 0.6, "Cảm ơn quý thầy cô đã lắng nghe", size=26, bold=True, color=WHITE, font=HEAD,
     align=PP_ALIGN.CENTER)
text(s, 11.9, 6.92, 0.85, 0.4, f"15/{TOTAL}", size=11, color=LGRAY, align=PP_ALIGN.RIGHT)
notes(s, "Phần việc còn lại tập trung vào chạy tập dev, chốt tham số, chạy tập test một lần và hoàn thiện báo cáo trước 15/11.")

prs.core_properties.title = "Báo cáo khoá luận tốt nghiệp"
prs.core_properties.author = "Cao Hưng Long, Trần Huỳnh Sỹ Đạt"
prs.save(OUT)
print("Đã lưu", OUT, len(prs.slides), "slide")
