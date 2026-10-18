"""Nhận dạng giọng nói bằng Whisper-large-v3 qua faster-whisper (Mục 2.3.3, 3.2.2).

Chạy được trên máy cá nhân (GTX 1660 Ti 6GB, compute_type int8_float16 ≈ 2–3GB VRAM)
và trên Kaggle/Colab (float16).

Input : audio/<video_id>.wav + segments.json
Output: asr.json = list[AsrResult] cho các đoạn type == "speech"
"""

from __future__ import annotations

import gc

from src.asr.normalize import normalize_display
from src.common.schema import AsrResult, AsrWord, Segment

SAMPLE_RATE = 16000


def load_audio(wav_path: str):
    """Mảng float32 mono 16 kHz, đọc một lần cho cả video.

    Đọc bằng soundfile (WAV đã chuẩn hóa ở bước prep) thay vì faster_whisper.decode_audio:
    bản decode_audio của faster-whisper 1.1.0 gọi av.open(metadata_errors=...), tham số đã bị
    bỏ trong PyAV mới (lỗi trên Kaggle)."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{wav_path}: cần {SAMPLE_RATE} Hz, nhận {sr} Hz (chạy lại bước prep)")
    return np.ascontiguousarray(data)


class WhisperASR:
    def __init__(self, model_name: str, device: str, compute_type: str, language: str = "vi",
                 beam_size: int = 5):
        import torch  # noqa: F401 — nạp trước để Windows tìm thấy DLL cuBLAS/cuDNN đi kèm torch
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)
        self.language = language
        self.beam_size = beam_size

    def transcribe_segment(self, audio, seg: Segment) -> AsrResult:
        """Nhận dạng phần [seg.start, seg.end] của audio; mốc thời gian quy về timeline video."""
        clip = audio[int(seg.start * SAMPLE_RATE):int(seg.end * SAMPLE_RATE)]
        pieces, _ = self.model.transcribe(
            clip,
            language=self.language,
            beam_size=self.beam_size,
            word_timestamps=True,
            vad_filter=False,                 # đã phân đoạn bằng Silero VAD ở bước trước
            condition_on_previous_text=False,  # giảm lặp/ảo giác trên đoạn ngắn
        )
        texts, words, no_speech = [], [], []
        for p in pieces:  # generator: chỉ chạy thật khi duyệt
            texts.append(p.text.strip())
            no_speech.append(p.no_speech_prob)
            for w in p.words or []:
                words.append(AsrWord(start=seg.start + w.start, end=seg.start + w.end, text=w.word.strip()))
        raw = " ".join(t for t in texts if t)
        return AsrResult(
            segment_idx=seg.idx,
            raw_text=raw,
            norm_text=normalize_display(raw),
            # Lấy giá trị nhỏ nhất: chỉ cần một phần của đoạn chắc chắn có lời là đoạn có lời
            no_speech_prob=min(no_speech) if no_speech else 1.0,
            words=words,
        )

    def unload(self) -> None:
        """Giải phóng VRAM trước khi nạp mô hình tiếp theo (Mục 3.5.3)."""
        del self.model
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass
