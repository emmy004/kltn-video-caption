"""Sinh hình minh họa cho báo cáo. Chạy: python docs/figures/make_figures.py

Hình 3.2: phân đoạn trước và sau khi áp dụng các quy tắc gộp (Mục 3.2.1), tính bằng chính
src/segmentation/merge.py trên một ví dụ mô phỏng video 13,5 giây chuyển cảnh nhanh.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.segmentation.merge import build_timeline, collect_cut_points, label_segments, mark_gaps  # noqa: E402

# Màu từ bảng màu tham chiếu (xanh = có giọng nói, cam = khoảng lặng, xám = không giọng nói khác)
SPEECH, GAP, NONSPEECH = "#2a78d6", "#eb6834", "#9a9893"
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#ffffff"

# Ví dụ: video 13,5 s, người nói 2 câu, chuyển cảnh khoảng 1 s một lần
DURATION = 13.5
SPEECH_IV = [(0.4, 4.3), (8.2, 12.0)]
SHOTS = [1.1, 2.2, 3.1, 4.4, 5.3, 6.1, 7.0, 7.9, 8.8, 9.9, 10.9, 12.4]
PARAMS = dict(merge_tol=0.4, min_segment=0.8, speech_ratio=0.5, max_nonspeech=8.0, min_nonspeech=2.5)


def before():
    cuts = collect_cut_points(SPEECH_IV, SHOTS, DURATION, 0.0)
    return mark_gaps(label_segments(cuts, SPEECH_IV, 0.5))


def after():
    return build_timeline(SPEECH_IV, SHOTS, DURATION, **PARAMS)


def color(s):
    return SPEECH if s.type == "speech" else (GAP if s.is_gap else NONSPEECH)


def draw_row(ax, y, segs, title):
    for s in segs:
        ax.barh(y, s.duration, left=s.start, height=0.5, color=color(s), edgecolor=SURFACE, linewidth=2,
                hatch="//" if s.is_gap else None)
    ax.text(-0.25, y, title, ha="right", va="center", fontsize=10, color=INK)
    ax.text(DURATION + 0.2, y, f"{len(segs)} đoạn", ha="left", va="center", fontsize=10, color=MUTED)


def main():
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["hatch.color"] = SURFACE
    fig, ax = plt.subplots(figsize=(8.0, 2.9), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Dòng tham chiếu: lời nói (VAD) và chuyển cảnh
    for a, b in SPEECH_IV:
        ax.plot([a, b], [2.0, 2.0], color=SPEECH, linewidth=2, solid_capstyle="round")
    for t in SHOTS:
        ax.plot([t, t], [1.82, 2.18], color=MUTED, linewidth=1)
    ax.text(-0.25, 2.0, "VAD và chuyển cảnh", ha="right", va="center", fontsize=10, color=INK)

    draw_row(ax, 1.2, before(), "Cắt tại mọi ranh giới")
    draw_row(ax, 0.4, after(), "Sau khi áp dụng quy tắc")

    ax.set_xlim(0, DURATION)
    ax.set_ylim(-0.05, 2.35)
    ax.set_yticks([])
    ax.set_xticks(range(0, 14, 2))
    ax.set_xlabel("Thời gian (giây)", fontsize=10, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d9d8d4")

    ax.legend(handles=[Patch(color=SPEECH, label="Có giọng nói"),
                       Patch(facecolor=GAP, hatch="//", edgecolor=SURFACE, label="Khoảng lặng (giữa hai đoạn lời)"),
                       Patch(color=NONSPEECH, label="Không giọng nói")],
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    out = Path(__file__).with_name("hinh_3_2_phan_doan.png")
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    print("Đã ghi", out, "| trước:", len(before()), "đoạn, sau:", len(after()), "đoạn")


if __name__ == "__main__":
    main()
