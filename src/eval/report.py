"""Tổng hợp bảng kết quả cho Chương 4 (Mục 3.6.3–3.6.6).

Đọc cache pipeline + file tham chiếu (docs/ANNOTATION.md), ghi ra:
  results/<split>/tables/<bảng>.csv   từng bảng (dán vào Word/Excel)
  results/<split>/per_video.csv        chi tiết từng video (phân tích lỗi, Mục 4.7)
  results/<split>/report.md            tất cả bảng dạng Markdown kèm ghi chú

Bảng nào thiếu dữ liệu (chưa gán nhãn, chưa chạy variant) thì bỏ qua và ghi chú lý do.
Quy ước: WER, BLEU, CIDEr, BERTScore, P/R/F1 nhân 100.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from src.eval import metrics
from src.eval.loaders import VideoData, read_csv

CAPTION_VARIANTS = ("ablation_t", "ablation_v", "ablation_tv", "full")
SCENE_VARIANTS = ("full", "ablation_tv", "ablation_v")
GATE_VARIANTS = ("gate_always", "gate_similarity", "gate_llm", "full")
CORR_VARIANTS = ("corr_raw", "corr_text", "corr_visual")
VARIANT_LABELS = {
    "ablation_t": "Cấu hình 1 – chỉ transcript",
    "ablation_v": "Cấu hình 2 – chỉ mô tả hình ảnh",
    "ablation_tv": "Cấu hình 3 – Prompt Fusion (T + V)",
    "full": "Hệ thống đầy đủ (có cổng)",
    "gate_always": "(a) Luôn mô tả",
    "gate_similarity": "(b) Cổng độ tương đồng",
    "gate_llm": "(c) Cổng mô hình ngôn ngữ",
    "corr_raw": "(a) Transcript thô Whisper",
    "corr_text": "(b) Hiệu chỉnh chỉ bằng văn bản",
    "corr_visual": "(c) Hiệu chỉnh có ngữ cảnh hình ảnh",
}

BertScoreFn = Callable[[list[list[str]], list[str]], float]


@dataclass
class Table:
    key: str
    title: str
    df: pd.DataFrame
    notes: list[str] = field(default_factory=list)


@dataclass
class Report:
    tables: list[Table] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    per_video: pd.DataFrame | None = None


class Evaluator:
    def __init__(self, videos: dict[str, VideoData], meta: pd.DataFrame, ann_dir: str,
                 bertscore_fn: BertScoreFn | None = None, sweep_grid: dict | None = None):
        self.videos = videos
        self.meta = meta.set_index("video_id").loc[[v for v in meta["video_id"] if v in videos]]
        self.ann = Path(ann_dir)
        self.bertscore_fn = bertscore_fn
        self.sweep_grid = sweep_grid or {"d_min": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                                         "theta": [round(0.30 + 0.05 * i, 2) for i in range(13)]}
        self.report = Report()

    # ------------------------------------------------------------------ chạy tất cả
    def run(self) -> Report:
        for fn in (self.dataset, self.asr, self.correction, self.caption, self.scene,
                   self.gate, self.sweep, self.runtime):
            fn()
        self.report.per_video = self.per_video()
        return self.report

    def _add(self, key, title, df, notes=None):
        self.report.tables.append(Table(key, title, df, notes or []))

    def _skip(self, reason: str):
        self.report.skipped.append(reason)

    @property
    def speech_ids(self) -> list[str]:
        return [v for v in self.meta.index if int(self.meta.loc[v, "has_speech"]) == 1]

    @property
    def nonspeech_ids(self) -> list[str]:
        return [v for v in self.meta.index if int(self.meta.loc[v, "has_speech"]) == 0]

    # ------------------------------------------------------------------ 4.2 bộ dữ liệu
    def dataset(self):
        rows = []
        for topic, group in self.meta.groupby("topic"):
            ids = list(group.index)
            segs = [s for v in ids for s in self.videos[v].segments]
            rows.append({
                "Chủ đề": topic, "Số video": len(ids),
                "Có giọng nói": int((group["has_speech"].astype(int) == 1).sum()),
                "Không giọng nói": int((group["has_speech"].astype(int) == 0).sum()),
                "Thời lượng TB (s)": round(statistics.mean(self.videos[v].duration for v in ids), 1),
                "Số đoạn": len(segs),
                "Đoạn speech": sum(s.type == "speech" for s in segs),
                "Khoảng lặng": sum(s.is_gap for s in segs),
                "Độ dài đoạn TB (s)": round(statistics.mean(s.duration for s in segs), 2) if segs else 0,
            })
        df = pd.DataFrame(rows)
        total = df.drop(columns=["Chủ đề"]).sum(numeric_only=True)
        total["Thời lượng TB (s)"] = round(statistics.mean(v.duration for v in self.videos.values()), 1)
        all_segs = [s for v in self.videos.values() for s in v.segments]
        total["Độ dài đoạn TB (s)"] = round(statistics.mean(s.duration for s in all_segs), 2)
        df = pd.concat([df, pd.DataFrame([{"Chủ đề": "Tổng", **total.to_dict()}])], ignore_index=True)
        counts = ["Số video", "Có giọng nói", "Không giọng nói", "Số đoạn", "Đoạn speech", "Khoảng lặng"]
        df[counts] = df[counts].astype(int)
        self._add("4_2_dataset", "Bảng 4.x. Thống kê tập dữ liệu và kết quả phân đoạn", df)

    # ------------------------------------------------------------------ 4.3 ASR
    def _ref_transcripts(self) -> dict[str, str] | None:
        df = read_csv(self.ann / "ref_transcripts.csv")
        if df is None:
            return None
        return {r.video_id: r.transcript for r in df.itertuples() if str(r.transcript).strip()
                and r.video_id in self.videos}

    def asr(self):
        refs = self._ref_transcripts()
        if not refs:
            return self._skip("4.3 WER: chưa có annotations/ref_transcripts.csv")
        rows = []
        for topic in sorted(set(self.meta.loc[list(refs), "topic"])) + ["Tổng"]:
            ids = [v for v in refs if topic == "Tổng" or self.meta.loc[v, "topic"] == topic]
            wer = metrics.wer([refs[v] for v in ids], [self.videos[v].raw_transcript() for v in ids])
            rows.append({"Chủ đề": topic, "Số video": len(ids), "WER (%)": round(100 * wer, 2)})
        self._add("4_3_wer", "Bảng 4.x. WER của Whisper-large-v3 trên tập video có giọng nói",
                  pd.DataFrame(rows), ["WER tính theo âm tiết sau chuẩn hóa (chữ thường, bỏ dấu câu, bỏ từ đệm)."])

    # ------------------------------------------------------------------ 4.5 hiệu chỉnh transcript
    def correction(self):
        refs = self._ref_transcripts()
        if not refs:
            return self._skip("4.5 Hiệu chỉnh transcript: chưa có ref_transcripts.csv")
        rows = []
        raw = metrics.wer(list(refs.values()), [self.videos[v].raw_transcript() for v in refs])
        for variant in CORR_VARIANTS:
            hyps = {v: self.videos[v].speech_subtitles(variant) for v in refs}
            if any(h is None for h in hyps.values()):
                self._skip(f"4.5 Hiệu chỉnh transcript: thiếu fusion.{variant} cho một số video")
                continue
            wer = metrics.wer([refs[v] for v in refs], [hyps[v] for v in refs])
            outs = [o for v in refs for o in self.videos[v].fusion(variant)["segments"]]
            n_corr = sum(1 for o in outs for c in o.get("corrections") or [] if c["original"] != c["corrected"])
            rows.append({"Cấu hình": VARIANT_LABELS[variant], "WER (%)": round(100 * wer, 2),
                         "Δ so với thô (điểm %)": round(100 * (wer - raw), 2), "Số cụm từ đã sửa": n_corr,
                         # đoạn mô hình cắt bớt lời quá ngưỡng nên dùng lại transcript Whisper
                         "Đoạn dùng lại transcript": sum(1 for o in outs if o.get("fallback"))})
        if not rows:
            return
        notes = []
        review = read_csv(self.ann / "corrections_review.csv")
        if review is not None and len(review):
            counts = review["verdict"].str.strip().str.lower().value_counts()
            notes.append(f"Kiểm tra thủ công {len(review)} từ đã sửa (corr_visual): "
                         f"đúng {counts.get('correct', 0)}, sai {counts.get('wrong', 0)}, "
                         f"chưa chắc {counts.get('unsure', 0)}, chưa đánh giá {counts.get('', 0)}.")
        self._add("4_5_correction", "Bảng 4.x. WER trước và sau hiệu chỉnh transcript", pd.DataFrame(rows), notes)

    # ------------------------------------------------------------------ 4.4–4.5 caption
    def _ref_captions(self) -> dict[str, list[str]] | None:
        df = read_csv(self.ann / "ref_captions.csv")
        if df is None:
            return None
        cols = [c for c in df.columns if c.startswith("caption")]
        refs = {r["video_id"]: [str(r[c]) for c in cols if str(r[c]).strip()] for _, r in df.iterrows()}
        return {v: c for v, c in refs.items() if c and v in self.videos}

    def _score(self, refs: dict[str, list[str]], hyps: dict[str, str]) -> dict[str, float]:
        out = {k: round(100 * x, 2) for k, x in metrics.bleu_cider(refs, hyps).items()}
        if self.bertscore_fn and refs:
            ids = list(refs)
            out["BERTScore-F1"] = round(100 * self.bertscore_fn([refs[v] for v in ids], [hyps.get(v, "") for v in ids]), 2)
        return out

    def caption(self):
        refs = self._ref_captions()
        if not refs:
            return self._skip("4.4 Caption: chưa có annotations/ref_captions.csv (hoặc chưa điền)")
        rows = []
        for variant in CAPTION_VARIANTS:
            caps = {v: (d.fusion(variant) or {}).get("video", {}).get("caption") for v, d in self.videos.items()}
            if all(c is None for c in caps.values()):
                continue
            subsets = [("Có giọng nói", self.speech_ids)]
            if variant != "ablation_t":  # cấu hình 1 chỉ áp dụng cho video có giọng nói (Mục 3.6.2)
                subsets += [("Không giọng nói", self.nonspeech_ids), ("Toàn bộ", list(self.meta.index))]
            for name, ids in subsets:
                r = {v: refs[v] for v in ids if v in refs and caps.get(v) is not None}
                if not r:
                    continue
                rows.append({"Cấu hình": VARIANT_LABELS[variant], "Tập con": name, "Số video": len(r),
                             **self._score(r, {v: caps[v] or "" for v in r})})
        if not rows:
            return self._skip("4.4 Caption: chưa có fusion.<ablation_*|full> nào")
        notes = ["Với video không giọng nói, cấu hình 2 và 3 có cùng đầu vào; so sánh 2–3 xem ở tập con có giọng nói."]
        if not self.bertscore_fn:
            notes.append("Chưa tính BERTScore (chạy lại với --bertscore).")
        self._add("4_4_caption", "Bảng 4.x. Ablation: chất lượng caption theo cấu hình", pd.DataFrame(rows), notes)

    # ------------------------------------------------------------------ 4.4 phụ đề mô tả cảnh
    def scene(self):
        df = read_csv(self.ann / "ref_scenes.csv")
        if df is None or not (df["description"].str.strip() != "").any():
            return self._skip("4.4 Mô tả cảnh: chưa có annotations/ref_scenes.csv (hoặc chưa điền)")
        df = df[(df["description"].str.strip() != "") & df["video_id"].isin(list(self.videos))]
        rows = []
        for variant in SCENE_VARIANTS:
            refs, hyps, matched = {}, {}, 0
            available = False
            for i, r in enumerate(df.itertuples()):
                cues = self.videos[r.video_id].scene_subtitles(variant)
                available |= self.videos[r.video_id].fusion(variant) is not None
                best = match_by_overlap(float(r.start), float(r.end), cues)
                key = f"{r.video_id}#{i}"
                refs[key], hyps[key] = [r.description], best or ""
                matched += best is not None
            if not available:
                continue
            rows.append({"Cấu hình": VARIANT_LABELS[variant], "Số cảnh tham chiếu": len(refs),
                         "Có phụ đề tương ứng (%)": round(100 * matched / len(refs), 1),
                         **self._score(refs, hyps)})
        if rows:
            self._add("4_4_scene", "Bảng 4.x. Chất lượng phụ đề mô tả cảnh (đoạn không giọng nói)",
                      pd.DataFrame(rows), ["Ghép cảnh tham chiếu với phụ đề hệ thống chồng lấn ≥ 50% thời lượng."])

    # ------------------------------------------------------------------ 4.5 bộ quyết định
    def _gap_labels(self):
        df = read_csv(self.ann / "gap_labels.csv")
        if df is None:
            return None, None, 0
        gold, pairs, unresolved = {}, [], 0
        for r in df.itertuples():
            a, b, g = _bit(r.label_a), _bit(r.label_b), _bit(r.gold)
            if a is not None and b is not None:
                pairs.append((a, b))
            if g is None and a is not None and (b is None or a == b):
                g = a
            if g is None:
                unresolved += a is not None
                continue
            gold[(r.video_id, int(r.segment_idx))] = g
        return gold, pairs, unresolved

    def gate(self):
        gold, pairs, unresolved = self._gap_labels()
        if not gold:
            return self._skip("4.5 Bộ quyết định: chưa có annotations/gap_labels.csv (hoặc chưa gán nhãn)")
        keys = [k for k in gold if k[0] in self.videos]
        rows = []
        for variant in GATE_VARIANTS:
            pred, ok = [], False
            for vid, idx in keys:
                f = self.videos[vid].fusion(variant)
                if f is None:
                    break
                ok = True
                decision = {d["segment_idx"]: d for d in f["gate"]}.get(idx)
                pred.append(bool(decision and decision["keep"]))
            else:
                if not ok:
                    continue
                truth = [bool(gold[k]) for k in keys]
                prf = metrics.prf(truth, pred)
                rows.append({"Cấu hình": VARIANT_LABELS[variant], "Số khoảng lặng": len(keys),
                             "Được mô tả": sum(pred),
                             **{k.capitalize(): round(100 * v, 1) for k, v in prf.items()}})
        notes = [f"Nhãn vàng: {sum(gold[k] for k in keys)}/{len(keys)} khoảng lặng cần mô tả."]
        if pairs:
            a, b = zip(*pairs)
            kappa = metrics.cohen_kappa(list(a), list(b))
            agree = sum(x == y for x, y in pairs) / len(pairs)
            kappa_txt = f"{kappa:.3f}" if kappa is not None else "không xác định (chỉ có một loại nhãn)"
            notes.append(f"Đồng thuận giữa hai người gán nhãn trên {len(pairs)} khoảng lặng: "
                         f"Cohen's kappa = {kappa_txt}, tỉ lệ trùng {100 * agree:.1f}%.")
        if unresolved:
            notes.append(f"{unresolved} khoảng lặng A/B bất đồng chưa có cột gold — bị loại khỏi đánh giá.")
        if rows:
            self._add("4_5_gate", "Bảng 4.x. So sánh các cách quyết định mô tả khoảng lặng", pd.DataFrame(rows), notes)
        else:
            self._skip("4.5 Bộ quyết định: chưa có fusion.gate_* nào")

    def sweep(self, top: int = 10):
        """Dò d_min, theta trên tập đang đánh giá (chỉ dùng với tập DEV)."""
        gold, _, _ = self._gap_labels()
        if not gold:
            return
        items = []
        for (vid, idx), g in gold.items():
            if vid not in self.videos:
                continue
            seg = next(s for s in self.videos[vid].segments if s.idx == idx)
            score = self.videos[vid].gate["scores"].get(str(idx))
            items.append((seg.duration, score, bool(g)))
        if not any(s is not None for _, s, _ in items):
            return self._skip("Dò ngưỡng: chưa chạy bước gate (gate.json)")
        rows = []
        for d_min in self.sweep_grid["d_min"]:
            for theta in self.sweep_grid["theta"]:
                pred = [dur >= d_min and (s is None or s < theta) for dur, s, _ in items]
                prf = metrics.prf([g for *_, g in items], pred)
                rows.append({"d_min": d_min, "theta": theta, **{k: round(100 * v, 1) for k, v in prf.items()}})
        # Hòa F1 thì ưu tiên precision, rồi d_min nhỏ (mô tả được nhiều khoảng lặng ngắn), rồi theta lớn
        df = pd.DataFrame(rows).sort_values(["f1", "precision", "d_min", "theta"],
                                            ascending=[False, False, True, False]).head(top)
        n_best = int((pd.DataFrame(rows)["f1"] == df["f1"].iloc[0]).sum())
        notes = ["Chọn cặp (d_min, θ) ở dòng đầu rồi ghi vào configs/default.yaml."]
        if n_best > 1:
            notes.append(f"{n_best} cặp cùng đạt F1 cao nhất — tập dev nhỏ; nêu khoảng ngưỡng ổn định trong báo cáo.")
        self._add("sweep_gate", "Dò ngưỡng d_min, θ cho cổng độ tương đồng (CHỈ dùng trên tập dev)",
                  df.reset_index(drop=True), notes)

    # ------------------------------------------------------------------ 4.1 / 5.3 thời gian xử lý
    def runtime(self):
        rows = []
        stages = [("ASR (Whisper)", lambda d: d.asr.get("elapsed_sec")),
                  ("Mô tả hình ảnh (InternVideo2)", lambda d: d.visual.get("elapsed_sec"))]
        variants = sorted({p.stem.split(".", 1)[1] for d in self.videos.values()
                           for p in Path(d.cache_dir, d.video_id).glob("fusion.*.json")})
        stages += [(f"Prompt Fusion [{v}]", lambda d, v=v: (d.fusion(v) or {}).get("elapsed_sec")) for v in variants]
        for name, get in stages:
            vals = [x for x in (get(d) for d in self.videos.values()) if x is not None]
            if not vals:
                continue
            dur = sum(d.duration for d in self.videos.values() if get(d) is not None)
            rows.append({"Bước": name, "Số video": len(vals), "TB / video (s)": round(statistics.mean(vals), 2),
                         "Trung vị (s)": round(statistics.median(vals), 2), "Max (s)": round(max(vals), 2),
                         "Hệ số thời gian thực": round(sum(vals) / dur, 3) if dur else None})
        fails = []
        for v in variants:
            seg_fail = sum(1 for d in self.videos.values() for o in (d.fusion(v) or {}).get("segments", [])
                           if not o.get("parse_ok", True))
            vid_fail = sum(1 for d in self.videos.values() if not (d.fusion(v) or {}).get("video", {}).get("parse_ok", True))
            retries = sum((d.fusion(v) or {}).get("llm_retries", 0) for d in self.videos.values())
            if seg_fail or vid_fail or retries:
                fails.append(f"[{v}] thử lại JSON {retries} lần; lỗi định dạng còn lại: {seg_fail} đoạn, {vid_fail} video.")
        if rows:
            self._add("runtime", "Bảng 4.x. Thời gian xử lý theo bước",
                      pd.DataFrame(rows), ["Hệ số thời gian thực = tổng thời gian xử lý / tổng thời lượng video."] + fails)

    # ------------------------------------------------------------------ chi tiết từng video
    def per_video(self) -> pd.DataFrame:
        refs_t = self._ref_transcripts() or {}
        refs_c = self._ref_captions() or {}
        rows = []
        for vid, d in self.videos.items():
            row = {"video_id": vid, "topic": self.meta.loc[vid, "topic"],
                   "has_speech": int(self.meta.loc[vid, "has_speech"]), "duration": round(d.duration, 2),
                   "segments": len(d.segments), "gaps": sum(s.is_gap for s in d.segments)}
            if vid in refs_t:
                row["wer_raw"] = round(100 * metrics.wer([refs_t[vid]], [d.raw_transcript()]), 2)
                for v in ("corr_text", "corr_visual"):
                    hyp = d.speech_subtitles(v)
                    if hyp is not None:
                        row[f"wer_{v}"] = round(100 * metrics.wer([refs_t[vid]], [hyp]), 2)
            full = d.fusion("full")
            if full:
                row["caption_full"] = full["video"]["caption"]
                row["hashtags_full"] = " ".join(full["video"]["hashtags"])
            if vid in refs_c:
                row["caption_ref"] = refs_c[vid][0]
            rows.append(row)
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------- tiện ích
def match_by_overlap(start: float, end: float, cues: list[tuple[float, float, str]],
                     min_ratio: float = 0.5) -> str | None:
    """Phụ đề hệ thống chồng lấn nhiều nhất với [start, end], nếu ≥ min_ratio thời lượng tham chiếu."""
    best, best_ov = None, 0.0
    for s, e, text in cues:
        ov = max(0.0, min(end, e) - max(start, s))
        if ov > best_ov:
            best, best_ov = text, ov
    return best if end > start and best_ov / (end - start) >= min_ratio else None


def _bit(x) -> int | None:
    s = str(x).strip()
    return int(float(s)) if s in {"0", "1", "0.0", "1.0"} else None


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def write_report(report: Report, out_dir: str, split: str) -> Path:
    out = Path(out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    parts = [f"# Kết quả đánh giá — tập {split}\n",
             "Các chỉ số nhân 100. Bảng đánh số `4.x` — đổi số theo thứ tự trong báo cáo.\n"]
    for t in report.tables:
        t.df.to_csv(out / "tables" / f"{t.key}.csv", index=False, encoding="utf-8-sig")
        parts += [f"## {t.title}\n", to_markdown(t.df), ""]
        parts += [f"- {n}" for n in t.notes] + [""]
    if report.skipped:
        parts += ["## Chưa tính được\n"] + [f"- {s}" for s in report.skipped] + [""]
    if report.per_video is not None:
        report.per_video.to_csv(out / "per_video.csv", index=False, encoding="utf-8-sig")
    path = out / "report.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
