"""Kiểm tra bản notebook thứ hai (luồng đầy đủ cổng khoảng lặng >= 2.5s KLTN)."""
import ast
import json
import math
import os
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import soundfile as sf

NOTEBOOK = Path(__file__).resolve().parents[1] / "colab/Xu_ly_video_tren_Kaggle_KLTN_DayDu.ipynb"


def _load_defs():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        node
        for cell in nb["cells"]
        if cell["cell_type"] == "code"
        for node in ast.parse("".join(cell["source"])).body
    ]


class KaggleFullKLTNNotebookTest(unittest.TestCase):
    def test_ast_zero_syntax_warning_and_d_min_2_5(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
        c2 = "".join(nb["cells"][2]["source"])
        self.assertIn("2.5", c2)
        self.assertIn("INTERNVIDEO_BATCH_SIZE = 8", c2)
        self.assertIn("SO_CAU_SUA_ASR_MOI_LUOT = 14", c2)

    def test_mixed_video_filters_gaps_under_2_5s_and_gates_long_gaps(self):
        class Vision:
            def __init__(self, *args):
                self.kiem_dinh_lora = {"so_tensor_khop": 450}

            def doc_video(self, *args):
                return nullcontext(None)

            def mo_ta_nhom(self, path, segments, **kwargs):
                self.do_nhom_cuoi = {
                    "so_doan_yeu_cau": len(segments),
                    "cac_luot": [{"so_doan": len(segments), "trang_thai": "hoan_thanh"}],
                }
                return [f"Scene {i}." for i, _ in enumerate(segments)]

            def mo_ta_doan(self, *args, **kwargs):
                return "Warmup scene."

        class Speech:
            def __init__(self, *args):
                self.model = SimpleNamespace(model=SimpleNamespace(unload_model=lambda: None))

            def nhan_dang(self, *args, **kwargs):
                return [
                    {"bat_dau": 2.0, "ket_thuc": 4.0, "noi_dung": "Lời trước."},
                    {"bat_dau": 6.0, "ket_thuc": 8.0, "noi_dung": "Lời giữa."},
                    {"bat_dau": 12.0, "ket_thuc": 14.0, "noi_dung": "Lời tiếp."},
                    {"bat_dau": 18.0, "ket_thuc": 20.0, "noi_dung": "Lời sau."},
                ]

        requests_seen = []

        class Language:
            def __init__(self, *args):
                self.proc = True

            def hoi(self, system, user, **kwargs):
                payload = json.loads(user) if user.startswith("{") else user
                requests_seen.append((kwargs.get("tac_vu"), payload))
                tac_vu = kwargs.get("tac_vu")
                if tac_vu == "sua_asr":
                    return json.dumps(
                        {"items": [{"id": x["id"], "text": x["text"]} for x in payload["items"]]}
                    )
                if tac_vu == "loc_canh_lang":
                    # id 0 (intro not_gap): True; id 1 (gap 4s): True; id 2 (gap 4s): False; id 3 (outro not_gap): True
                    out = []
                    for x in payload["items"]:
                        giu = x["id"] != 2
                        out.append(
                            {
                                "id": x["id"],
                                "needed": giu,
                                "subtitle_segment": f"Cảnh {x['id']}." if giu else "",
                            }
                        )
                    return json.dumps({"items": out})
                if tac_vu == "kiem_dinh_tieu_de":
                    return '{"dat": true, "ly_do": "", "tieu_de_sua": ""}'
                return '{"tieu_de": "Món ăn ngon tại nhà.", "hashtag": ["#amthuc"]}'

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

        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            timeline = [
                {"bat_dau": 0.0, "ket_thuc": 2.0, "loai": "non_speech", "khoang_lang_giua_loi": False},
                {"bat_dau": 2.0, "ket_thuc": 4.0, "loai": "speech", "khoang_lang_giua_loi": False},
                # Khoảng lặng 2.0s (< 2.5s) -> phải bị bỏ trước khi hỏi Vistral!
                {"bat_dau": 4.0, "ket_thuc": 6.0, "loai": "non_speech", "khoang_lang_giua_loi": True},
                {"bat_dau": 6.0, "ket_thuc": 8.0, "loai": "speech", "khoang_lang_giua_loi": False},
                # Khoảng lặng 4.0s (>= 2.5s) -> vào batch (mock trả needed=True)
                {"bat_dau": 8.0, "ket_thuc": 12.0, "loai": "non_speech", "khoang_lang_giua_loi": True},
                {"bat_dau": 12.0, "ket_thuc": 14.0, "loai": "speech", "khoang_lang_giua_loi": False},
                # Khoảng lặng 4.0s (>= 2.5s) -> vào batch (mock trả needed=False -> redundant)
                {"bat_dau": 14.0, "ket_thuc": 18.0, "loai": "non_speech", "khoang_lang_giua_loi": True},
                {"bat_dau": 18.0, "ket_thuc": 20.0, "loai": "speech", "khoang_lang_giua_loi": False},
                {"bat_dau": 20.0, "ket_thuc": 22.0, "loai": "non_speech", "khoang_lang_giua_loi": False},
            ]
            namespace = {
                "Path": Path, "time": time, "json": json, "cv2": cv2, "np": np, "sf": sf, "os": os,
                "math": math, "threading": threading, "DO_DAI_DOAN_HINH_TOI_DA": 8.0, "WHISPER_BEAM_SIZE": 5,
                "INTERNVIDEO_BATCH_SIZE": 8, "SO_CAU_SUA_ASR_MOI_LUOT": 14,
                "DO_DAI_KHOANG_LANG_TOI_THIEU": 2.5,
                "chon_vi_du_tieu_de": lambda *args: [{"video_id": "v016"}],
                "kiem_tra_tieu_de": lambda title: [],
                "MoHinhInternVideo2": Vision, "MoHinhWhisper": Speech, "MoHinhVistral": Language,
                "THU_MUC_INTERNVIDEO": root, "THU_MUC_WHISPER": root, "YUNET_PATH": root,
                "LLAMA_SERVER_BIN": root, "TEP_VISTRAL": root, "THU_MUC_NHAT_KY": root,
                "THU_MUC_LAM_VIEC": root, "GPU_THI_GIAC": 0, "GPU_NGON_NGU": 1, "GPU_WHISPER": 1,
                "CHU_KY_DO_GIAY": 0.25, "TheoDoiTaiNguyen": Monitor,
                "thong_ke_vistral": lambda calls: {"cac_luot": calls},
                "VISTRAL_GPU_LAYERS": 99, "VISTRAL_CONTEXT": 8192, "MUC_TIEU_GIAY": 100,
                "INTERNVIDEO_MODEL_ID": "InternVideo", "VISTRAL_GGUF_FILE": "vistral.gguf",
                "phat_hien_canh_va_vad": lambda *args: {"thoi_luong": 22.0, "co_loi": True, "timeline": timeline},
                "doc_json_mo_hinh": json.loads, "phan_loai_chu_de": lambda *args: {"chu_de": "am_thuc"},
                "SYS_FUSION": "caption", "SYS_EDIT": "edit", "FEW_SHOT_EDIT": [],
                "SYS_CAN_MO_TA": "gate", "FEW_SHOT_CAN_MO_TA": [],
                "SYS_DICH_CANH_SRT": "dich", "FEW_SHOT_DICH_CANH_SRT": [],
                "SYS_CHECK_TIEU_DE": "check", "HUONG_DAN_CHU_DE": {"am_thuc": "food"},
                "lam_sach_caption": lambda text, **kwargs: text,
                "lam_sach_va_neo_hashtag": lambda tags, *args: tags,
                "tao_srt": lambda subtitles: "srt",
                "kiem_tra_hieu_chinh": lambda a, b: (b, [], True),
                "chuan_hoa": lambda x: " ".join(x.split()),
            }
            helper_names = {
                "hoi_json_kiem_tra", "kiem_dinh_danh_sach", "kiem_dinh_bai_dang",
                "kiem_dinh_bien_tap", "kiem_dinh_quyet_dinh", "kiem_dinh_quyet_dinh_nhom",
            }
            defs = _load_defs()
            helper_nodes = [n for n in defs if isinstance(n, ast.FunctionDef) and n.name in helper_names]
            exec(compile(ast.Module(body=helper_nodes, type_ignores=[]), "helpers", "exec"), namespace)
            cls_node = next(n for n in defs if isinstance(n, ast.ClassDef) and n.name == "DieuPhoiVideoCaption")
            exec(compile(ast.Module(body=[cls_node], type_ignores=[]), "pipeline", "exec"), namespace)

            pipeline = namespace["DieuPhoiVideoCaption"](root, root)
            result = pipeline.xu_ly(root / "mixed.mp4", root / "out")

            self.assertEqual(result["cau_hinh_fusion"]["gate"], "llm")
            self.assertEqual(result["cau_hinh_fusion"]["d_min"], 2.5)
            # Chỉ có 1 khoảng ngắn 2.0s bị too_short; 4 đoạn (intro, gap 8-12, gap 14-18, outro) vào 1 lượt loc_canh_lang!
            gate_calls = [p for t, p in requests_seen if t == "loc_canh_lang"]
            self.assertEqual(len(gate_calls), 1)
            self.assertEqual(len(gate_calls[0]["items"]), 4)
            self.assertFalse(gate_calls[0]["items"][0]["is_gap"])
            self.assertTrue(gate_calls[0]["items"][1]["is_gap"])
            self.assertIn("Lời giữa.", gate_calls[0]["items"][1]["speech_context"])
            self.assertIn("Lời tiếp.", gate_calls[0]["items"][1]["speech_context"])
            # 4 lời thoại + 3 cảnh giữ (intro, gap 8-12, outro) = 7 dòng phụ đề; gap 2s bị too_short và gap 14-18 bị redundant!
            self.assertEqual(len(result["phu_de"]), 7)
            reasons = {q["segment_idx"]: q["reason"] for q in result["quyet_dinh_canh"]}
            self.assertEqual(reasons, {0: "not_gap", 2: "too_short", 4: "new_info", 6: "redundant", 8: "not_gap"})


if __name__ == "__main__":
    unittest.main()
