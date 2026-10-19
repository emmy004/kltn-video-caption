"""Cấu trúc dữ liệu dùng chung giữa các bước của pipeline.

Mỗi bước đọc JSON của bước trước và ghi JSON mới vào results/cache/<video_id>/.
Giữ các trường ở đây ổn định để ablation chỉ cần chạy lại bước fusion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

SegmentType = Literal["speech", "non_speech"]


@dataclass
class Segment:
    """Một đoạn Si trên master timeline (Mục 3.2.1)."""

    idx: int
    start: float  # giây
    end: float  # giây
    type: SegmentType
    # True nếu là đoạn không giọng nói nằm giữa hai đoạn có lời thoại (Mục 3.3.4)
    is_gap: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class AsrWord:
    start: float
    end: float
    text: str


@dataclass
class AsrResult:
    """Transcript Ti của một đoạn có giọng nói (Mục 3.2.2)."""

    segment_idx: int
    raw_text: str
    norm_text: str
    no_speech_prob: float
    words: list[AsrWord] = field(default_factory=list)
    # Câu Whisper bị loại vì khớp mẫu ảo giác ("Hãy subscribe cho kênh...") — để thống kê Mục 4.7
    dropped_hallucinations: list[str] = field(default_factory=list)


@dataclass
class VisualResult:
    """Mô tả hình ảnh Vi của một đoạn (Mục 3.3.1)."""

    segment_idx: int
    lang: Literal["vi", "en"]
    text: str
    frame_times: list[float] = field(default_factory=list)
    # Đầu ra gốc của mô hình, để làm sạch lại (--stage reclean) mà không phải chạy lại GPU
    raw_text: str = ""


@dataclass
class Correction:
    original: str
    corrected: str


@dataclass
class FusionSegmentOutput:
    """Đầu ra Vistral ở mức đoạn (Mục 3.3.2)."""

    segment_idx: int
    subtitle_segment: str | None
    # Từ đã sửa, do code tự so khớp transcript với phụ đề (không dùng danh sách mô hình tự khai)
    corrections: list[Correction] = field(default_factory=list)
    needed: bool | None = None  # chỉ dùng với cổng LLM
    parse_ok: bool = True
    subtitle_raw: str | None = None  # đúng nguyên văn mô hình trả về, để hậu xử lý lại khi đổi quy tắc
    llm_corrections: list[Correction] = field(default_factory=list)  # danh sách mô hình tự khai (tham khảo)
    fallback: bool = False  # True: mô hình cắt bớt hoặc bịa thêm lời quá ngưỡng, dùng lại transcript
    deleted_words: int = 0
    inserted_words: int = 0


@dataclass
class FusionVideoOutput:
    """Đầu ra Vistral ở mức toàn video (Mục 3.4.2–3.4.3)."""

    caption: str
    hashtags: list[str]
    parse_ok: bool = True
    caption_raw: str | None = None
    hashtags_raw: list[str] = field(default_factory=list)
    skipped: bool = False  # không có thông tin đầu vào (vd cấu hình chỉ transcript với video không lời)
    hashtags_dropped: list[str] = field(default_factory=list)  # hashtag không có căn cứ trong đầu vào, đã bỏ


def to_dict(obj) -> dict:
    return asdict(obj)
