"""Kiểm tra số đo bằng dữ liệu server/NVML giả, không gọi model thật."""

import ast
import json
import math
import os
import sys
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import psutil

NOTEBOOK = Path(__file__).resolve().parents[1] / "colab/Xu_ly_video_tren_Kaggle.ipynb"


def definitions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        node
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for node in ast.parse("".join(cell["source"])).body
    ]


def load_helpers():
    nodes = [
        node
        for node in definitions()
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in {"so_hop_le", "thong_ke_vistral", "TheoDoiTaiNguyen"}
    ]
    namespace = {
        "json": json,
        "math": math,
        "time": time,
        "os": os,
        "threading": threading,
        "psutil": psutil,
        "torch": SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 0)),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "metrics_helpers", "exec"), namespace)
    return namespace


def load_hoi(events, status_error=None):
    helpers = load_helpers()
    node = next(
        node
        for node in definitions()
        if isinstance(node, ast.ClassDef) and node.name == "MoHinhVistral"
    )
    method = next(
        node for node in node.body if isinstance(node, ast.FunctionDef) and node.name == "hoi"
    )
    clock = iter([0.0, 0.1, 2.0])
    helpers["time"] = SimpleNamespace(perf_counter=lambda: next(clock))
    exec(compile(ast.Module(body=[method], type_ignores=[]), "vistral_metrics", "exec"), helpers)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            if status_error:
                raise RuntimeError(status_error)

        def iter_lines(self, **kwargs):
            for event in events:
                yield "data: " + (event if isinstance(event, str) else json.dumps(event))

    model = SimpleNamespace(
        url="http://localhost",
        cac_luot_do=[],
        session=SimpleNamespace(post=lambda *args, **kwargs: Response()),
    )
    return model, helpers["hoi"]


class MeasurementTest(unittest.TestCase):
    def test_stream_records_tokens_prompt_decode_and_first_text(self):
        events = [
            {"choices": [{"delta": {"content": "Xin "}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "chào"}, "finish_reason": None}]},
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                "timings": {
                    "cache_n": 20,
                    "prompt_n": 80,
                    "prompt_ms": 500,
                    "predicted_n": 10,
                    "predicted_ms": 1500,
                },
            },
            "[DONE]",
        ]
        model, hoi = load_hoi(events)
        self.assertEqual(hoi(model, "system", "input", tac_vu="sua_asr"), "Xin chào")
        result = model.cac_luot_do[0]
        self.assertEqual(result["tac_vu"], "sua_asr")
        self.assertEqual(result["giay_den_chu_dau"], 0.1)
        self.assertEqual(result["giay_http"], 2)
        self.assertEqual(result["token_giay_doc_prompt"], 160)
        self.assertAlmostEqual(result["token_giay_sinh"], 10 / 1.5)
        self.assertEqual(result["token_giay_toan_yeu_cau"], 5)
        self.assertEqual(result["token_prompt_tu_cache"], 20)

    def test_missing_usage_stays_null(self):
        events = [{"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]}, "[DONE]"]
        model, hoi = load_hoi(events)
        hoi(model, "system", "input")
        self.assertIsNone(model.cac_luot_do[0]["so_token_sinh"])
        self.assertIsNone(model.cac_luot_do[0]["token_giay_sinh"])

    def test_truncated_request_is_recorded_then_rejected(self):
        events = [
            {"choices": [{"delta": {"content": "Thiếu"}, "finish_reason": "length"}]},
            "[DONE]",
        ]
        model, hoi = load_hoi(events)
        with self.assertRaises(ValueError):
            hoi(model, "system", "input")
        self.assertEqual(len(model.cac_luot_do), 1)
        self.assertEqual(model.cac_luot_do[0]["ly_do_ket_thuc"], "length")
        self.assertIsNotNone(model.cac_luot_do[0]["loi"])

    def test_unfinished_stream_is_not_a_success(self):
        model, hoi = load_hoi([{"choices": [{"delta": {"content": "Dở"}}]}])
        with self.assertRaises(RuntimeError):
            hoi(model, "system", "input")
        self.assertEqual(len(model.cac_luot_do), 1)

    def test_cancellation_in_stream_discards_partial_text_and_records_failure(self):
        events = [
            {"choices": [{"delta": {"content": "Đang sinh"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": " tiếp"}, "finish_reason": None}]},
        ]
        model, hoi = load_hoi(events)
        checks = []

        def check_cancel():
            checks.append(True)
            if len(checks) >= 3:
                raise RuntimeError("Đã hủy")

        model.kiem_tra_huy = check_cancel
        with self.assertRaisesRegex(RuntimeError, "Đã hủy"):
            hoi(model, "system", "input")
        self.assertIn("Đã hủy", model.cac_luot_do[0]["loi"])

    def test_http_error_is_recorded_before_reraising(self):
        model, hoi = load_hoi([], status_error="HTTP 500")
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            hoi(model, "system", "input")
        self.assertIn("HTTP 500", model.cac_luot_do[0]["loi"])
        self.assertIsNone(model.cac_luot_do[0]["so_token_sinh"])

    def test_no_nvml_preserves_ram_and_reports_missing_gpu(self):
        def fail_init():
            raise RuntimeError("No GPU")

        with patch.dict(sys.modules, {"pynvml": SimpleNamespace(nvmlInit=fail_init)}):
            monitor = load_helpers()["TheoDoiTaiNguyen"](lambda: None).bat_dau()
            monitor.dat_buoc("whisper")
            report = monitor.dung()
        self.assertFalse(monitor.luong.is_alive())
        self.assertEqual(report["gpu_quan_sat"], [])
        self.assertTrue(report["canh_bao"])
        self.assertGreater(report["ram_quan_sat"]["peak_rss_python_mib"], 0)

    def test_weighted_rate_uses_native_timing_subset(self):
        summary = load_helpers()["thong_ke_vistral"](
            [
                {"so_token_sinh_server": 10, "giay_sinh_server": 1},
                {"so_token_sinh_server": 10, "giay_sinh_server": 9},
                {"so_token_sinh_server": None, "giay_sinh_server": None},
            ]
        )
        self.assertEqual(summary["token_giay_sinh"], 2)
        self.assertEqual(summary["so_luot_co_timing_server"], 2)
        self.assertEqual(summary["so_luot"], 3)

    def test_nvml_sample_and_peak_include_separate_vistral_process(self):
        helpers = load_helpers()
        monitor = helpers["TheoDoiTaiNguyen"](lambda: 12345)
        monitor.moc_bat_dau = time.perf_counter()
        monitor.handles = ["GPU"]
        monitor.nvml = SimpleNamespace(
            nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(
                total=16000 * 2**20, used=9000 * 2**20, free=7000 * 2**20
            ),
            nvmlDeviceGetUUID=lambda h: b"GPU-test",
            nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=80),
            nvmlDeviceGetComputeRunningProcesses=lambda h: [
                SimpleNamespace(pid=12345, usedGpuMemory=5000 * 2**20),
                SimpleNamespace(pid=os.getpid(), usedGpuMemory=3000 * 2**20),
                SimpleNamespace(pid=999, usedGpuMemory=2**64 - 1),
            ],
        )
        monitor._lay_mau()
        gpu = monitor._tong_hop_gpu()[0]
        self.assertEqual(gpu["peak_vistral_mib"], 5000)
        self.assertEqual(gpu["peak_python_mib"], 3000)
        self.assertEqual(gpu["peak_da_dung_mib"], 9000)
        self.assertEqual(gpu["trong_it_nhat_mib"], 7000)
        self.assertIsNone(monitor.mau[0]["gpu"][0]["tien_trinh"][2]["vram_mib"])
        self.assertGreater(monitor._tong_hop_ram()["peak_rss_python_mib"], 0)


if __name__ == "__main__":
    unittest.main()
