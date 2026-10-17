"""Các chỉ số đánh giá (Mục 2.9, 3.6.3, 3.6.5). Chạy trên máy cá nhân.

- WER: jiwer, trên văn bản đã qua normalize_for_wer (đơn vị âm tiết)
- BLEU, CIDEr: pycocoevalcap (tokenize bằng khoảng trắng, KHÔNG dùng PTBTokenizer tiếng Anh)
- BERTScore: bert-score với mô hình đa ngữ, ghi rõ tên mô hình ở Mục 4.2
- Cổng khoảng lặng: precision / recall / F1 so với nhãn người
- Đồng thuận người gán nhãn: Cohen's kappa
"""

from __future__ import annotations

from src.asr.normalize import normalize_for_wer


def wer(references: list[str], hypotheses: list[str]) -> float:
    import jiwer

    refs = [normalize_for_wer(r) for r in references]
    hyps = [normalize_for_wer(h) for h in hypotheses]
    return jiwer.wer(refs, hyps)


EMPTY = "<rỗng>"  # thay câu sinh rỗng để BLEU/CIDEr không lỗi chia 0 (vẫn chấm điểm ~0)


def bleu_cider(references: dict[str, list[str]], hypotheses: dict[str, str]) -> dict[str, float]:
    """references: {id: [câu tham chiếu,...]}, hypotheses: {id: câu sinh}. Chỉ chấm id có tham chiếu."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider

    gts = {k: [normalize_for_wer(r) for r in v if r.strip()] for k, v in references.items()}
    gts = {k: v for k, v in gts.items() if v}
    if not gts:
        return {}
    res = {k: [normalize_for_wer(hypotheses.get(k, "")) or EMPTY] for k in gts}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)
    return {"BLEU-1": bleu[0], "BLEU-4": bleu[3], "CIDEr": cider}


def bertscore(references: list[list[str]], hypotheses: list[str], model_type: str,
              num_layers: int | None = None) -> dict[str, float]:
    """Mỗi câu sinh so với nhiều tham chiếu (bert-score lấy điểm cao nhất)."""
    from bert_score import score

    hyps = [h or EMPTY for h in hypotheses]
    p, r, f = score(hyps, references, model_type=model_type, num_layers=num_layers, lang="vi")
    return {"P": p.mean().item(), "R": r.mean().item(), "F1": f.mean().item()}


def prf(gold: list[bool], pred: list[bool]) -> dict[str, float]:
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum((not g) and p for g, p in zip(gold, pred))
    fn = sum(g and (not p) for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """None khi không xác định (cả hai người chỉ dùng đúng một nhãn giống nhau)."""
    if len(set(a) | set(b)) < 2:
        return None
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(a, b))
