"""Cổng độ tương đồng BGE-M3 cho khoảng lặng (Mục 3.3.4). CHẠY TRÊN MÁY CÁ NHÂN.

ĐÂY LÀ PHẦN ĐÓNG GÓP CỦA NHÓM.

Bỏ qua khoảng lặng Si nếu:
  (1) duration(Si) < d_min, hoặc
  (2) cos(emb(Vi), emb(Tctx)) >= theta   (Vi lặp lại lời thoại lân cận)
Tctx = transcript đoạn speech liền trước + liền sau. d_min, theta chọn trên tập DEV.

Tách làm hai bước để dò ngưỡng nhanh:
  - bước `gate` (pipeline): chỉ tính và lưu điểm cos cho mọi khoảng lặng → gate.json
  - bước `fusion`: đọc điểm và áp dụng d_min, theta từ config (decide)
Lý do chạy trên máy cá nhân: sentence-transformers cần transformers mới hơn bản 4.39.1
mà InternVideo2 bắt buộc trên Kaggle/Colab.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.common.schema import Segment


@dataclass
class GateDecision:
    segment_idx: int
    keep: bool
    reason: str  # "too_short" | "redundant" | "new_info" | "not_gap" | "always"
    score: float | None = None


def speech_context(segments: list[Segment], transcripts: dict[int, str], idx: int) -> str:
    """Ghép transcript của đoạn speech gần nhất phía trước và phía sau đoạn idx."""
    before = next((transcripts.get(s.idx, "") for s in reversed(segments[:idx]) if s.type == "speech"), "")
    after = next((transcripts.get(s.idx, "") for s in segments[idx + 1:] if s.type == "speech"), "")
    return " ".join(t for t in (before, after) if t)


def decide(seg: Segment, score: float | None, d_min: float, theta: float) -> GateDecision:
    if not seg.is_gap:
        return GateDecision(seg.idx, keep=True, reason="not_gap")
    if seg.duration < d_min:
        return GateDecision(seg.idx, keep=False, reason="too_short", score=score)
    if score is None:  # không có ngữ cảnh lời thoại để so sánh
        return GateDecision(seg.idx, keep=True, reason="new_info")
    keep = score < theta
    return GateDecision(seg.idx, keep=keep, reason="new_info" if keep else "redundant", score=score)


class SimilarityScorer:
    """Điểm cos giữa embedding BGE-M3 (dense) của hai câu."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cuda"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        if device == "cuda":
            self.model.half()  # ~1.2GB VRAM, vừa GTX 1660 Ti

    def score(self, a: str, b: str) -> float:
        emb = self.model.encode([a, b], normalize_embeddings=True, convert_to_tensor=True)
        return float((emb[0] * emb[1]).sum())

    def unload(self) -> None:
        import gc

        import torch

        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class MockScorer:
    """Thay BGE-M3 khi thử luồng: độ trùng từ (Jaccard) giữa hai câu."""

    def score(self, a: str, b: str) -> float:
        wa, wb = set(a.lower().split()), set(b.lower().split())
        return len(wa & wb) / len(wa | wb) if wa | wb else 0.0

    def unload(self) -> None:
        pass
