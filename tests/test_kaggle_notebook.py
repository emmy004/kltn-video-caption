"""Kiểm tra điều phối mà không tải model hoặc dùng GPU."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import time
import unittest
import hashlib
import os
import math

import cv2
import numpy as np
import soundfile as sf


NOTEBOOK = Path(__file__).resolve().parents[1] / "colab/Xu_ly_video_tren_Kaggle.ipynb"


def find_class(name):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.ClassDef) and node.name == name:
                    return node
    raise AssertionError(name)


class KaggleNotebookTest(unittest.TestCase):
    def test_two_videos_reuse_models(self):
        """Hai video dùng lại cùng các model đã nạp."""
        calls = {"vision_load": 0, "asr_load": 0, "llm_load": 0, "vision_run": 0}

        class Vision:
            def __init__(self, *args):
                calls["vision_load"] += 1
                self.kiem_dinh_lora = {"so_tensor_khop": 450}

            def mo_ta_doan(self, *args, **kwargs):
                calls["vision_run"] += 1
                return "Hands prepare food."

        class Speech:
            def __init__(self, *args):
                calls["asr_load"] += 1
                self.model = SimpleNamespace(model=SimpleNamespace(unload_model=lambda: None))

            def nhan_dang(self, *args, **kwargs):
                return []

        class Language:
            def __init__(self, *args):
                calls["llm_load"] += 1
                self.proc = True

            def hoi(self, system, user, **kwargs):
                if system == "translate":
                    return '{"items":[{"id":0,"vi":"Đang nấu ăn."}]}'
                return '{"mo_ta":"Nấu ăn tại nhà.","hashtag":["#amthuc"]}'

            def dong(self):
                pass

        class Monitor:
            def __init__(self, *args):
                pass

            def bat_dau(self):
                return self

            def dat_buoc(self, *args):
                pass

            def dung(self):
                return {"gpu_quan_sat": [], "ram_quan_sat": {}}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            namespace = {
                "Path": Path, "time": time, "json": json, "cv2": cv2, "np": np, "sf": sf, "os": os, "math": math,
                "DO_DAI_DOAN_HINH_TOI_DA": 8.0, "WHISPER_BEAM_SIZE": 5,
                "chon_vi_du_tieu_de": lambda *args: [{"video_id": "v016"}],
                "kiem_tra_tieu_de": lambda title: [],
                "MoHinhInternVideo2": Vision, "MoHinhWhisper": Speech, "MoHinhVistral": Language,
                "THU_MUC_INTERNVIDEO": root, "THU_MUC_WHISPER": root, "YUNET_PATH": root,
                "LLAMA_SERVER_BIN": root, "TEP_VISTRAL": root, "THU_MUC_NHAT_KY": root,
                "THU_MUC_LAM_VIEC": root, "GPU_THI_GIAC": 0, "GPU_NGON_NGU": 1,
                "GPU_WHISPER": 1, "CHU_KY_DO_GIAY": 0.25, "TheoDoiTaiNguyen": Monitor,
                "thong_ke_vistral": lambda calls: {"cac_luot": calls},
                "VISTRAL_GPU_LAYERS": 99, "VISTRAL_CONTEXT": 4096, "MUC_TIEU_GIAY": 100,
                "INTERNVIDEO_MODEL_ID": "InternVideo", "VISTRAL_GGUF_FILE": "vistral.gguf",
                "phat_hien_canh_va_vad": lambda *args: {"thoi_luong": 4, "co_loi": False, "cac_canh": [(0, 4)]},
                "doc_json_mo_hinh": json.loads, "lam_sach_mo_ta_canh_vi": lambda text: text,
                "la_mo_ta_tieng_anh_hoac_loi": lambda text: not text,
                "phan_loai_chu_de": lambda *args: {"chu_de": "am_thuc"},
                "FEW_SHOT_SPEECH": {"chung": "sample", "am_thuc": "sample"},
                "FEW_SHOT_SILENT": {"chung": "sample", "am_thuc": "sample"},
                "SYS_VIS_VI": "translate", "SYS_FUSION": "caption", "SYS_EDIT": "edit",
                "HUONG_DAN_CHU_DE": {"am_thuc": "food"},
                "lam_sach_caption": lambda text, **kwargs: text,
                "lam_sach_va_neo_hashtag": lambda tags, *args: tags,
                "tao_srt": lambda subtitles: "test subtitles",
            }
            node = find_class("DieuPhoiVideoCaption")
            exec(compile(ast.Module(body=[node], type_ignores=[]), "notebook_pipeline", "exec"), namespace)
            pipeline = namespace["DieuPhoiVideoCaption"](root, root)
            warmup_runs = calls["vision_run"]
            for index in range(2):
                result = pipeline.xu_ly(root / "input.mp4", root / f"out{index}")
                self.assertIn("xu_ly", result["thoi_gian"])
                self.assertEqual(result["thong_tin_mo_hinh"]["video_thu"], index + 1)
                self.assertTrue((root / f"out{index}" / "ket_qua.json").is_file())
                self.assertTrue((root / f"out{index}" / "do_hieu_nang.json").is_file())
                self.assertEqual(result["hieu_nang"]["cau_hinh_gpu"]["whisper"], 1)
            self.assertEqual(calls["vision_load"], 1)
            self.assertEqual(calls["asr_load"], 1)
            self.assertEqual(calls["llm_load"], 1)
            self.assertEqual(calls["vision_run"], warmup_runs + 2)

            def failing_video(*args):
                raise RuntimeError("CUDA out of memory")

            pipeline._xu_ly = failing_video
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                pipeline.xu_ly(root / "input.mp4", root / "failed")
            report = json.loads((root / "failed/do_hieu_nang.json").read_text(encoding="utf-8"))
            self.assertIn("out of memory", report["loi_xu_ly"])
            self.assertFalse((root / "failed/ket_qua.json").exists())

    def test_gpu_placement_and_no_colab_dependency(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        ast.parse(source)
        self.assertNotIn("google.colab", source)
        colab_paths = [
            node.value for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and (node.value == "/content" or node.value.startswith("/content/"))
        ]
        self.assertEqual(colab_paths, [])
        self.assertIn("device_index=GPU_WHISPER", source)
        self.assertIn('env["CUDA_VISIBLE_DEVICES"]', source)
        self.assertIn('device_map={"": GPU_THI_GIAC}', source)

    def test_saved_lora_restores_fp32_without_duplicate_wrappers(self):
        """Bản NF4 giữ LoRA FP32, tên có thể mang thêm tiền tố PEFT."""
        import torch
        from safetensors.torch import save_file

        saved = {}
        for index in range(225):
            for side in ["A", "B"]:
                name = f"lm.base_model.model.model.layers.{index}.q_proj.lora_{side}.default.weight"
                saved[name] = torch.full((2, 2), index / 1000 + 0.00012345, dtype=torch.float32)

        class Adapter:
            def __init__(self):
                self.parameters = [
                    (name[3:], torch.nn.Parameter(torch.zeros_like(value, dtype=torch.float16)))
                    for name, value in saved.items()
                ]

            def named_parameters(self):
                return iter(self.parameters)

        class Wrapper:
            peft_config = True

            def __init__(self, base):
                self.base = base

            def get_base_model(self):
                return self.base

        method = next(
            node for node in find_class("MoHinhInternVideo2").body
            if isinstance(node, ast.FunctionDef) and node.name == "_nap_va_kiem_dinh_lora"
        )
        from safetensors import safe_open
        namespace = {
            "Path": Path, "safe_open": safe_open, "json": json, "hashlib": hashlib,
            "torch": torch, "LoraConfig": lambda **kwargs: kwargs, "PeftModel": Wrapper,
            "get_peft_model": lambda *args: Adapter(),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "lora_loader", "exec"), namespace)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save_file(saved, root / "model.safetensors")
            fingerprint = {
                name[3:]: hashlib.sha256(value.float().numpy().tobytes()).hexdigest()
                for name, value in saved.items()
            }
            (root / "lora_fingerprint.json").write_text(json.dumps(fingerprint))
            # Transformers có thể giữ peft_config trên model nền dù không có get_base_model.
            bare_model = SimpleNamespace(peft_config={"default": {}})
            for language_model in [bare_model, Wrapper(bare_model), Wrapper(Wrapper(bare_model))]:
                with self.subTest(wrapper=type(language_model).__name__):
                    model = SimpleNamespace(model=SimpleNamespace(lm=language_model))
                    result = namespace["_nap_va_kiem_dinh_lora"](model, root)
                    self.assertEqual(result["so_tensor_khop"], 450)
                    for name, parameter in model.model.lm.named_parameters():
                        self.assertEqual(parameter.dtype, torch.float32)
                        self.assertTrue(torch.equal(parameter.detach(), saved["lm." + name]))

    def test_private_source_uses_header_and_one_commit(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        function = next(
            node
            for cell in notebook["cells"] if cell["cell_type"] == "code"
            for node in ast.parse("".join(cell["source"])).body
            if isinstance(node, ast.FunctionDef) and node.name == "tai_source_web"
        )
        calls = []

        class Connection:
            def __init__(self):
                self.headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def get(self, url, **kwargs):
                calls.append((url, kwargs, dict(self.headers)))
                return SimpleNamespace(status_code=200, content=b"source text", json=lambda: {"sha": "fixed-commit"})

        with tempfile.TemporaryDirectory() as temp:
            namespace = {
                "THU_MUC_LAM_VIEC": Path(temp),
                "requests": SimpleNamespace(Session=Connection),
                "UserSecretsClient": lambda: SimpleNamespace(get_secret=lambda name: "test-read-token"),
            }
            exec(compile(ast.Module(body=[function], type_ignores=[]), "source_loader", "exec"), namespace)
            namespace["tai_source_web"]()
            self.assertEqual(len(calls), 9)
            for url, options, headers in calls:
                self.assertNotIn("test-read-token", url)
                self.assertEqual(headers["Authorization"], "Bearer test-read-token")
                if "/contents/" in url:
                    self.assertEqual(options["params"]["ref"], "fixed-commit")
                    self.assertEqual(options["headers"]["Accept"], "application/vnd.github.raw+json")
            self.assertEqual((Path(temp) / "web_colab/backend/app.py").read_bytes(), b"source text")


if __name__ == "__main__":
    unittest.main()
