"""Prompt Fusion với Vistral-7B-Chat (Mục 3.3.2–3.3.5, 3.4).

CHẠY TRÊN COLAB. Trên máy cá nhân dùng MockLLM (trả JSON hợp lệ) để thử parse/SRT.

Input : segments.json, asr.json, visual.json, FusionVariant
Output: fusion.<variant>.json = {"segments": [FusionSegmentOutput], "video": FusionVideoOutput}
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

PROMPT_DIR = Path(__file__).parent / "prompts"


def load_template(name: str) -> dict:
    """name ∈ {speech, non_speech, video}. Mỗi file có: system, instruction, output_format, few_shot."""
    return yaml.safe_load((PROMPT_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def build_messages(template: dict, context: dict, topic: str | None = None) -> list[dict]:
    """Ghép 4 khối (vai trò, chỉ thị, ngữ cảnh, định dạng) + few-shot cùng chủ đề thành chat messages."""
    shots = template.get("few_shot", {})
    examples = shots.get(topic) or shots.get("default", [])
    messages = [{"role": "system", "content": template["system"].strip()}]
    for ex in examples:
        messages.append({"role": "user", "content": _render_user(template, ex["input"])})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"], ensure_ascii=False)})
    messages.append({"role": "user", "content": _render_user(template, context)})
    return messages


def _render_user(template: dict, context: dict) -> str:
    blocks = [template["instruction"].strip()]
    for key, value in context.items():
        if value:
            blocks.append(f"[{key.upper()}]\n{value}")
    blocks.append(template["output_format"].strip())
    return "\n\n".join(blocks)


def _patch_single_device_dispatch() -> None:
    """transformers 4.39 + accelerate mới: khi cả mô hình 4-bit nằm trên MỘT GPU, accelerate gọi model.to(),
    transformers báo "`.to` is not supported for 4-bit". Ép accelerate gắn hook thay vì gọi .to()
    (trọng số 4-bit đã nằm sẵn trên GPU khi nạp). Chia 2 GPU thì không gặp lỗi này nhưng sinh token chậm."""
    import inspect

    from transformers import modeling_utils

    orig = modeling_utils.dispatch_model
    if getattr(orig, "_kltn_patched", False) or "force_hooks" not in inspect.signature(orig).parameters:
        return

    def dispatch(model, **kwargs):
        kwargs.setdefault("force_hooks", True)
        return orig(model, **kwargs)

    dispatch._kltn_patched = True
    modeling_utils.dispatch_model = dispatch


def summarize_calls(calls: list[dict]) -> dict:
    if not calls:
        return {"calls": 0}
    sec = sum(c["sec"] for c in calls)
    new = sum(c["new_tokens"] for c in calls)
    return {"calls": len(calls), "prompt_tokens": sum(c["prompt_tokens"] for c in calls), "new_tokens": new,
            "gen_sec": round(sec, 1), "tokens_per_sec": round(new / sec, 2) if sec else 0.0,
            "hit_max_new_tokens": sum(c["hit_max"] for c in calls)}


class VistralFusion:
    """Vistral-7B-Chat NF4 4-bit (~4.5GB VRAM), chạy trên Kaggle/Colab T4."""

    def __init__(self, model_name: str = "Viet-Mistral/Vistral-7B-Chat", load_in_4bit: bool = True,
                 max_new_tokens: int = 256, temperature: float = 0.2, repetition_penalty: float = 1.05):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quant = None
        if load_in_4bit:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16,
                                       bnb_4bit_use_double_quant=True)
            _patch_single_device_dispatch()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto", quantization_config=quant,
        ).eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.calls: list[dict] = []
        # Chạy thử 20/10/2026: Vistral chậm hơn Qwen2.5-7B khoảng 12 lần trên cùng T4 → ghi lại để tìm nguyên nhân
        devices = sorted({str(d) for d in getattr(self.model, "hf_device_map", {}).values()})
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        # Kaggle 21/10/2026: Vistral chỉ ~0,6 token/s trên một T4 dù nằm trọn trên GPU. Nghi config của mô hình
        # tắt KV cache (use_cache=False) → mỗi token tính lại cả prompt. Luôn bật lại và in giá trị gốc để kiểm chứng.
        orig_cache = getattr(self.model.config, "use_cache", None)
        self.model.config.use_cache = True
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.use_cache = True
        print(f"[fusion] {model_name}: GPU {gpu}, mô hình đặt trên {devices or [str(self.model.device)]}, "
              f"use_cache gốc = {orig_cache}")

    def generate(self, messages: list[dict]) -> str:
        import time

        import torch

        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                 return_tensors="pt").to(self.model.device)
        sample = self.temperature > 0
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=sample,
                temperature=self.temperature if sample else None,
                top_p=0.95 if sample else None,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )
        new = out[0, ids.shape[1]:]
        self.calls.append({"prompt_tokens": int(ids.shape[1]), "new_tokens": int(new.shape[0]),
                           "sec": round(time.time() - t0, 2),
                           "hit_max": int(new.shape[0]) >= self.max_new_tokens})  # không dừng ở EOS
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()

    def pop_stats(self) -> dict:
        """Tổng hợp các lần gọi từ lần pop trước (một video): số lượt, token, thời gian, tốc độ."""
        calls, self.calls = self.calls, []
        return summarize_calls(calls)

    def unload(self) -> None:
        import gc

        import torch

        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class MockLLM:
    """Thay thế Vistral khi chạy trên máy cá nhân; trả JSON đúng định dạng."""

    def generate(self, messages: list[dict]) -> str:
        last = messages[-1]["content"]
        if "caption" in last and "hashtags" in last:
            return json.dumps({"caption": "[MOCK] caption", "hashtags": ["#mock", "#test"]},
                              ensure_ascii=False)
        # Lặp lại khối ngữ cảnh đầu tiên để kiểm tra đúng nội dung đã vào prompt
        first_block = next((b for b in last.split("\n\n") if b.startswith("[")), "")
        text = first_block.split("\n", 1)[-1][:80] if first_block else "phụ đề"
        return json.dumps({"subtitle_segment": f"[MOCK] {text}", "corrections": [], "needed": True},
                          ensure_ascii=False)

    def pop_stats(self) -> dict:
        return {}

    def unload(self) -> None:
        pass
