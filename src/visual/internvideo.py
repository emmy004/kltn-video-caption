"""Sinh mô tả hình ảnh Vi bằng InternVideo2-Chat-8B-InternLM2.5 (Mục 3.3.1).

CHẠY TRÊN KAGGLE/COLAB (T4 16GB, NF4 4-bit ≈ 5–6GB VRAM). Trên máy cá nhân dùng MockVisual.

Dựa trên notebook test-internvideo2-chat-4-bit đã chạy được của nhóm, với các bài học:
  - BẮT BUỘC transformers==4.39.1, peft==0.5.0 (bản khác làm hỏng LoRA / lỗi cache_position).
  - Nạp class thật qua get_class_from_dynamic_module (AutoModel lỗi config_class).
  - device_map="auto" để nạp thẳng lên GPU, tránh tràn RAM.
  - num_beams=1 (beam search lỗi cache_position ở bản transformers này).
  - Giữ nguyên `instruction` tiếng Anh mà LoRA đã được fine-tune; yêu cầu trả lời tiếng Việt
    làm mô hình thoái hóa → mô tả bằng tiếng Anh, Vistral chuyển sang tiếng Việt (Mục 3.3.1).
  - Đầu ra dài dễ lan man, dính chữ → yêu cầu 1–2 câu, max_new_tokens nhỏ.
  - Chạy thật trên Kaggle (3 video tiếng Việt): mô hình vẫn viết dài, bịa chi tiết văn hóa
    (bánh canh Nha Trang thành "Thai cuisine... green curry") và thêm câu chat ("I hope you find
    these details helpful! 😊") → câu hỏi cấm đoán tên món/địa danh/quốc gia, và clean_description()
    chỉ giữ tối đa 2 câu hoàn chỉnh, bỏ câu chat (Mục 3.3.1, phân tích lỗi Mục 4.7).

Input : video đã làm mờ + segments.json
Output: visual.json = list[VisualResult] cho MỌI đoạn
"""

from __future__ import annotations

import gc
import re

from src.common.schema import Segment, VisualResult

QUESTION = {
    "en": ("Describe this video clip in one short sentence of at most 25 words: the main action, "
           "the objects and the setting. Only describe what is clearly visible. Do not guess the names "
           "of dishes, places, countries or people unless they are written on screen."),
}
# Câu instruction gốc mà LoRA của mô hình được fine-tune — KHÔNG sửa
INSTRUCTION = (
    "Carefully watch the video and pay attention to the cause and sequence of events, "
    "the detail and movement of objects, and the action and pose of persons. "
    "Based on your observations, select the best option that accurately addresses the question.\n"
)
RESOLUTION = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class InternVideoDescriber:
    def __init__(self, model_name: str = "OpenGVLab/InternVideo2_Chat_8B_InternLM2_5",
                 load_in_4bit: bool = True, lang: str = "en", max_new_tokens: int = 96,
                 repetition_penalty: float = 1.3):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, BitsAndBytesConfig, modeling_utils
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        if lang != "en":
            raise ValueError("Chỉ hỗ trợ lang='en' (xem docstring); Vistral chuyển sang tiếng Việt.")
        self.lang = lang
        self.generation_config = {"do_sample": False, "num_beams": 1,
                                  "max_new_tokens": max_new_tokens,
                                  "repetition_penalty": repetition_penalty}

        local_dir = snapshot_download(model_name, allow_patterns=["*.json", "*.py", "*.model", "*.safetensors"])
        self.tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True, use_fast=False)
        config_cls = get_class_from_dynamic_module("model_config.VideoChat2Config", local_dir)
        model_cls = get_class_from_dynamic_module("modeling_videochat2.InternVideo2_VideoChat2", local_dir)
        model_cls._no_split_modules = ["InternLM2DecoderLayer", "Block", "BertLayer"]
        _patch_no_split_modules(modeling_utils)

        n_gpu = torch.cuda.device_count()
        if n_gpu == 0:
            raise RuntimeError("InternVideo2 cần GPU (Kaggle/Colab T4 trở lên).")
        vram = [torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(n_gpu)]
        max_memory = {i: f"{max(int(v) - 2, 1)}GiB" for i, v in enumerate(vram)}
        max_memory["cpu"] = "4GiB"

        quant = None
        if load_in_4bit:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16,
                                       bnb_4bit_use_double_quant=True)
        # config phải tạo mới mỗi lần nạp (__init__ của model ghi đè config.model_config)
        self.model = model_cls.from_pretrained(
            local_dir, config=config_cls.from_pretrained(local_dir), torch_dtype=torch.float16,
            low_cpu_mem_usage=True, device_map="auto", max_memory=max_memory,
            quantization_config=quant,
        ).eval()
        if n_gpu > 1:
            _patch_multi_gpu_lm_head(self.model)
        self.device = next(self.model.vision_encoder.parameters()).device
        self.dtype = next(self.model.vision_encoder.parameters()).dtype

    def describe(self, video_path: str, seg: Segment, times: list[float]) -> VisualResult:
        import torch

        tensor = load_clip(video_path, times).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            text = self._chat(tensor)
        return VisualResult(segment_idx=seg.idx, lang=self.lang, text=_clean(text), frame_times=times,
                            raw_text=text)

    def _chat(self, tensor) -> str:
        import torch

        try:
            # Gọi đúng như notebook đã chạy được: return_history=True trả về (câu trả lời, lịch sử)
            out = self.model.chat(self.tokenizer, "", QUESTION[self.lang], instruction=INSTRUCTION,
                                  media_type="video", media_tensor=tensor, chat_history=[],
                                  return_history=True, generation_config=dict(self.generation_config))
            return out[0] if isinstance(out, tuple) else out
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            raise

    def unload(self) -> None:
        import torch

        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def load_clip(video_path: str, times: list[float]):
    """Đọc các khung tại `times` (giây) và áp dụng HD-transform đúng như notebook đã test:
    resize về 2x1 ô 224 (fix_ratio=(2, 1)), tách ô con + 1 ảnh tổng quan, chuẩn hóa ImageNet.
    Trả về tensor (1, n_tiles + 1, T, 3, 224, 224)."""
    import decord
    import torch
    import torch.nn.functional as F
    from decord import VideoReader, cpu

    decord.bridge.set_bridge("torch")
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    fps = vr.get_avg_fps()
    idx = [min(len(vr) - 1, max(0, round(t * fps))) for t in times]

    frames = vr.get_batch(idx).permute(0, 3, 1, 2).float()          # (T, C, H, W)
    frames = F.interpolate(frames, size=(RESOLUTION * 1, RESOLUTION * 2), mode="bicubic",
                           align_corners=False)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    frames = (frames / 255.0 - mean) / std

    t, _, h, w = frames.shape
    r = RESOLUTION
    sub = frames.reshape(1, t, 3, h // r, r, w // r, r).permute(0, 3, 5, 1, 2, 4, 6) \
        .reshape(-1, t, 3, r, r).contiguous()
    glb = F.interpolate(frames, size=(r, r), mode="bicubic", align_corners=False).unsqueeze(0)
    return torch.cat([sub, glb]).unsqueeze(0)


_CHATTY = re.compile(
    r"\b(i hope|hope (this|these|you)|let me know|feel free|have fun|happy to help|"
    r"this description|my observation|your (provided )?(footage|video)|any (other )?questions|"
    r"for assistance|as an ai)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NON_TEXT = re.compile(r"[^\w\s.,;:!?'\"()&/-]", re.UNICODE)  # emoji, ký hiệu lạ
# Mô hình đếm từ rồi viết phiên bản thứ hai: "... 25 words: A chef prepares ..." / "25 words or less:"
_WORD_COUNT_META = re.compile(r"\b\d+\s+words?\b", re.IGNORECASE)
# Ký hiệu rác kiểu "/vidvideo titleDalat - Vietnam (2021)/ title description..."
_MARKUP = re.compile(r"\s/\S|\s\S+/\s")
MIN_WORDS = 6  # câu đầu quá ngắn ("Food, people and scenery are visible.") thì lấy thêm câu sau


def clean_description(text: str, max_sentences: int = 1) -> str:
    """Làm sạch mô tả InternVideo2 (quan sát từ đầu ra thật trên Kaggle):
    - cắt bỏ từ chỗ mô hình tự đếm từ ("25 words:") hoặc chèn ký hiệu rác ("/vid...") trở đi,
      vì phần sau thường là phiên bản thứ hai dài dòng và bịa thêm chi tiết;
    - bỏ emoji và câu chat với người dùng;
    - giữ câu HOÀN CHỈNH đầu tiên (câu hỏi yêu cầu đúng một câu); nếu câu đó dưới MIN_WORDS từ
      thì lấy thêm một câu; viết hoa chữ đầu."""
    text = _NON_TEXT.sub("", " ".join(text.replace("\n", " ").split()))
    text = re.sub(r"\bw/\s*", "with ", text)
    for pattern in (_WORD_COUNT_META, _MARKUP):
        m = pattern.search(text)
        if m and m.start() > 0:
            text = text[:m.start()].strip()
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    kept = [s for s in sentences if not _CHATTY.search(s)]
    complete = [s for s in kept if s[-1] in ".!?"]
    pool = complete or kept
    chosen = pool[:max_sentences]
    if chosen and len(chosen[0].split()) < MIN_WORDS and len(pool) > len(chosen):
        chosen = pool[:max_sentences + 1]
    out = " ".join(chosen).strip()
    if out and out[-1] not in ".!?":
        out = out.rstrip(",;: ") + "."
    return out[:1].upper() + out[1:]


def _clean(text: str) -> str:
    return clean_description(text)


def _patch_no_split_modules(modeling_utils) -> None:
    if getattr(modeling_utils.PreTrainedModel, "_is_patched_no_split", False):
        return
    orig = modeling_utils.PreTrainedModel._get_no_split_modules

    def patched(self, device_map):
        try:
            return orig(self, device_map)
        except (ValueError, AttributeError):
            return getattr(type(self), "_no_split_modules", None) or []

    modeling_utils.PreTrainedModel._get_no_split_modules = patched
    modeling_utils.PreTrainedModel._is_patched_no_split = True


def _patch_multi_gpu_lm_head(model) -> None:
    """Khi chia 2 GPU, lm_head có thể nằm khác GPU với embedding → ép logits về GPU chính."""
    main = next(model.lm.get_input_embeddings().parameters()).device
    try:
        head = model.lm.get_output_embeddings()
    except AttributeError:
        head = None
    if head is None:
        head = model.lm.base_model.model.output

    def hook(_module, _args, output):
        return output.to(main) if hasattr(output, "device") and output.device != main else output

    head.register_forward_hook(hook)


class MockVisual:
    """Thay thế InternVideo2 khi chạy trên máy cá nhân."""

    def __init__(self, lang: str = "en", **_):
        self.lang = lang

    def describe(self, video_path: str, seg: Segment, times: list[float]) -> VisualResult:
        return VisualResult(segment_idx=seg.idx, lang=self.lang,
                            text=f"[MOCK] Clip {seg.idx} ({seg.start:.1f}s-{seg.end:.1f}s)",
                            frame_times=times)

    def unload(self) -> None:
        pass
