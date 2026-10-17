"""Phát hiện hoạt động giọng nói bằng Silero VAD (Mục 2.3.4, 3.2.1). Chạy trên máy cá nhân (CPU).

Input : audio/<video_id>.wav (mono 16 kHz)
Output: danh sách khoảng (start, end) có giọng nói, đơn vị giây
"""

from __future__ import annotations

from functools import lru_cache

SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def _model():
    from silero_vad import load_silero_vad

    return load_silero_vad()


def read_wav(wav_path: str):
    """Đọc WAV mono 16 kHz bằng soundfile (read_audio của silero cần backend torchaudio,
    trên Windows thường không có sẵn)."""
    import soundfile as sf
    import torch

    data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{wav_path}: cần {SAMPLE_RATE} Hz, nhận {sr} Hz (chạy lại bước prep)")
    return torch.from_numpy(data)


def speech_intervals(wav_path: str, threshold: float = 0.5, min_speech_ms: int = 250,
                     min_silence_ms: int = 300) -> list[tuple[float, float]]:
    from silero_vad import get_speech_timestamps

    wav = read_wav(wav_path)
    stamps = get_speech_timestamps(
        wav, _model(),
        sampling_rate=SAMPLE_RATE,
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        return_seconds=True,
    )
    return [(float(s["start"]), float(s["end"])) for s in stamps]


def refine_with_whisper(speech: list[tuple[float, float]], whisper_segments: list[dict],
                        no_speech_prob_max: float) -> list[tuple[float, float]]:
    """Bỏ các khoảng VAD mà Whisper cho là không có lời (no_speech_prob cao trên toàn khoảng),
    ví dụ nhạc nền có giọng hát bị VAD nhận nhầm.

    whisper_segments: [{"start", "end", "no_speech_prob"}] từ một lượt Whisper trên cả file.
    Một khoảng VAD được giữ nếu có ít nhất một segment Whisper giao với nó có
    no_speech_prob <= no_speech_prob_max.
    """
    kept = []
    for start, end in speech:
        overlapping = [w for w in whisper_segments if w["start"] < end and w["end"] > start]
        if not overlapping or any(w["no_speech_prob"] <= no_speech_prob_max for w in overlapping):
            kept.append((start, end))
    return kept
