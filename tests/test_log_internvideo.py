"""Ẩn danh sách trọng số khỏi màn hình, lưu file và không che lỗi khác."""
import ast
import json
import logging
from pathlib import Path
import tempfile
import unittest


def load_filter(path):
    notebook_path = Path(__file__).resolve().parents[1] / "colab/Xu_ly_video_tren_Kaggle.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    node = next(
        node
        for cell in notebook["cells"] if cell["cell_type"] == "code"
        for node in ast.parse("".join(cell["source"])).body
        if isinstance(node, ast.ClassDef) and node.name == "TomTatCanhBaoTrongSo"
    )
    namespace = {"logging": logging, "Path": Path}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "weight_log_filter", "exec"), namespace)
    return namespace["TomTatCanhBaoTrongSo"](path)


class WeightLogTest(unittest.TestCase):
    def test_weight_list_is_saved_and_not_printed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.log"
            message = "Some weights of the model checkpoint at /model were not used when initializing Model: %s"
            record = logging.LogRecord("transformers.modeling_utils", logging.WARNING, "", 0, message, (["lm.lora_A.weight"],), None)
            full_message = record.getMessage()
            self.assertFalse(load_filter(path).filter(record))
            self.assertEqual(path.read_text(encoding="utf-8"), full_message + "\n")
            self.assertEqual(record.levelno, logging.WARNING)

    def test_other_warnings_and_errors_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.log"
            for level in [logging.WARNING, logging.ERROR]:
                record = logging.LogRecord("transformers.modeling_utils", level, "", 0, "Missing base weight: %s", ("q_proj",), None)
                self.assertTrue(load_filter(path).filter(record))
                self.assertEqual(record.getMessage(), "Missing base weight: q_proj")
            self.assertFalse(path.exists())

    def test_log_write_failure_leaves_full_warning_visible(self):
        with tempfile.TemporaryDirectory() as temp:
            record = logging.LogRecord("transformers.modeling_utils", logging.WARNING, "", 0, "Some weights of the model checkpoint at /model were not used when initializing Model: ['lora_A']", (), None)
            original = record.getMessage()
            self.assertTrue(load_filter(Path(temp) / "missing/weights.log").filter(record))
            self.assertEqual(record.getMessage(), original)


if __name__ == "__main__":
    unittest.main()
