"""Hợp nhất ranh giới giọng nói và chuyển cảnh thành master timeline (Mục 3.2.1).

ĐÂY LÀ PHẦN ĐÓNG GÓP CỦA NHÓM — đọc kỹ, đưa pseudocode bên dưới vào báo cáo.

Input : speech_intervals (VAD, có thể đã tinh chỉnh bằng no_speech_prob của Whisper),
        shot_boundaries, duration
Output: list[Segment] liền kề, không chồng lấn, phủ kín [0, duration]

Thuật toán:
  1. Điểm cắt = {0, duration} ∪ mọi biên của speech_intervals ∪ shot_boundaries.
  2. Gộp điểm cắt gần nhau (< merge_tol): trong một cụm điểm gần nhau, giữ biên giọng nói
     (phụ đề lời thoại phải khớp lúc người nói bắt đầu/dừng); cụm chỉ gồm chuyển cảnh thì
     giữ điểm đầu. 0 và duration luôn được giữ.
  3. Cắt timeline tại các điểm còn lại; đoạn [a, b] gán "speech" nếu tỉ lệ thời gian có giọng nói
     trong đoạn ≥ speech_ratio, ngược lại "non_speech".
  4. Đoạn ngắn hơn min_segment được gộp vào đoạn kề: ưu tiên đoạn kề CÙNG loại, nếu không có
     thì gộp vào đoạn kề dài hơn; nếu một trong hai là speech thì đoạn kết quả là speech
     (không để mất lời thoại ngắn khỏi phụ đề).
     Sau đó gộp các đoạn kề nhau cùng loại mà không cách nhau bởi ranh giới chuyển cảnh.
     Cuối cùng chia đều đoạn non_speech dài hơn max_nonspeech (cảnh quay liền dài).
  5. Đoạn non_speech nằm giữa hai đoạn speech → is_gap = True (dùng cho bộ quyết định 3.3.4).

Độ phức tạp: O((m + k) log(m + k)) với m = số khoảng giọng nói, k = số chuyển cảnh
(chủ yếu do sắp xếp điểm cắt); các bước còn lại tuyến tính theo số đoạn.
"""

from __future__ import annotations

from src.common.schema import Segment

EPS = 1e-6


# ------------------------------------------------------------------ bước 1–2
def collect_cut_points(speech: list[tuple[float, float]], shots: list[float], duration: float,
                       merge_tol: float) -> list[float]:
    """Trả về danh sách điểm cắt tăng dần, bắt đầu bằng 0 và kết thúc bằng duration."""
    # (thời điểm, độ ưu tiên): 2 = biên video, 1 = biên giọng nói, 0 = chuyển cảnh
    points: list[tuple[float, int]] = [(0.0, 2), (duration, 2)]
    for start, end in speech:
        points += [(_clip(start, duration), 1), (_clip(end, duration), 1)]
    points += [(_clip(t, duration), 0) for t in shots]
    points.sort()

    # Gom các điểm liên tiếp cách nhau < merge_tol thành cụm, mỗi cụm giữ một điểm
    clusters: list[list[tuple[float, int]]] = [[points[0]]]
    for p in points[1:]:
        if p[0] - clusters[-1][-1][0] < merge_tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    cuts = []
    for cluster in clusters:
        best = max(c[1] for c in cluster)
        # điểm đầu tiên có ưu tiên cao nhất trong cụm
        cuts.append(next(t for t, pr in cluster if pr == best))

    # Ép hai đầu đúng 0 và duration (cụm đầu/cuối có thể bị biên giọng nói lấn)
    cuts[0], cuts[-1] = 0.0, duration
    return _dedupe(cuts)


# ------------------------------------------------------------------ bước 3
def label_segments(cuts: list[float], speech: list[tuple[float, float]],
                   speech_ratio: float) -> list[Segment]:
    segments = []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        covered = sum(max(0.0, min(b, e) - max(a, s)) for s, e in speech)
        kind = "speech" if (b - a) > EPS and covered / (b - a) >= speech_ratio else "non_speech"
        segments.append(Segment(idx=i, start=a, end=b, type=kind))
    return segments


# ------------------------------------------------------------------ bước 4
def merge_short(segments: list[Segment], min_segment: float,
                shots: list[float] | None = None, merge_tol: float = 0.4) -> list[Segment]:
    segs = [Segment(s.idx, s.start, s.end, s.type) for s in segments]

    # 4a. gộp đoạn quá ngắn, lặp đến khi không còn đoạn ngắn (hoặc chỉ còn một đoạn)
    while len(segs) > 1:
        short = [i for i, s in enumerate(segs) if s.duration < min_segment]
        if not short:
            break
        i = min(short, key=lambda j: segs[j].duration)  # xử lý đoạn ngắn nhất trước
        target = _pick_neighbor(segs, i)
        lo, hi = sorted((i, target))
        # Có lời thoại thì giữ "speech" để không mất lời khỏi phụ đề; Whisper tự bỏ qua phần im lặng
        keep_type = "speech" if "speech" in (segs[i].type, segs[target].type) else "non_speech"
        segs[lo:hi + 1] = [Segment(0, segs[lo].start, segs[hi].end, keep_type)]

    # 4b. gộp các đoạn kề cùng loại nếu ranh giới giữa chúng không phải chuyển cảnh
    shots = shots or []
    merged = [segs[0]]
    for s in segs[1:]:
        prev = merged[-1]
        is_shot_cut = any(abs(prev.end - t) < merge_tol for t in shots)
        if s.type == prev.type and not is_shot_cut:
            merged[-1] = Segment(0, prev.start, s.end, prev.type)
        else:
            merged.append(s)
    return merged


def _pick_neighbor(segs: list[Segment], i: int) -> int:
    """Chọn đoạn kề để gộp: ưu tiên cùng loại, sau đó ưu tiên đoạn dài hơn."""
    candidates = [j for j in (i - 1, i + 1) if 0 <= j < len(segs)]
    same = [j for j in candidates if segs[j].type == segs[i].type]
    pool = same or candidates
    return max(pool, key=lambda j: segs[j].duration)


# ------------------------------------------------------------------ bước 5
def mark_gaps(segments: list[Segment]) -> list[Segment]:
    """Đánh dấu is_gap. Video không có đoạn speech nào → không có gap (mọi đoạn đều được mô tả)."""
    for i, seg in enumerate(segments):
        seg.is_gap = (
            seg.type == "non_speech"
            and any(s.type == "speech" for s in segments[:i])
            and any(s.type == "speech" for s in segments[i + 1:])
        )
    return segments


def split_long_nonspeech(segments: list[Segment], max_len: float | None) -> list[Segment]:
    """Bước 4c: đoạn không lời dài hơn max_len (cảnh quay liền, không chuyển cảnh) được chia đều,
    để phụ đề mô tả cảnh không phủ cả chục giây bằng một câu. Đoạn có lời giữ nguyên
    (câu dài đã được ngắt khi xuất SRT)."""
    if not max_len:
        return segments
    out = []
    for s in segments:
        n = int(s.duration // max_len) + (s.duration % max_len > EPS)
        if s.type != "non_speech" or n <= 1:
            out.append(s)
            continue
        step = s.duration / n
        out += [Segment(0, s.start + k * step, s.end if k == n - 1 else s.start + (k + 1) * step, s.type)
                for k in range(n)]
    return out


def build_timeline(speech: list[tuple[float, float]], shots: list[float], duration: float,
                   merge_tol: float, min_segment: float, speech_ratio: float,
                   max_nonspeech: float | None = None) -> list[Segment]:
    cuts = collect_cut_points(speech, shots, duration, merge_tol)
    segments = label_segments(cuts, speech, speech_ratio)
    segments = merge_short(segments, min_segment, shots, merge_tol)
    segments = split_long_nonspeech(segments, max_nonspeech)
    for i, seg in enumerate(segments):
        seg.idx = i
    return mark_gaps(segments)


# ------------------------------------------------------------------ tiện ích
def _clip(t: float, duration: float) -> float:
    return min(max(t, 0.0), duration)


def _dedupe(cuts: list[float]) -> list[float]:
    out = [cuts[0]]
    for t in cuts[1:]:
        if t - out[-1] > EPS:
            out.append(t)
    return out
