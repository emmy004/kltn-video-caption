"""Đọc adapter dạng thư mục hoặc ZIP mà không sửa dữ liệu Input."""
import ast
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile


def load_adapter_helper():
    path = Path(__file__).resolve().parents[1] / "colab/Xu_ly_video_tren_Kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    function = next(
        node
        for cell in notebook["cells"] if cell["cell_type"] == "code"
        for node in ast.parse("".join(cell["source"])).body
        if isinstance(node, ast.FunctionDef) and node.name == "chuan_bi_adapter_cv27"
    )
    namespace = {"Path": Path, "shutil": shutil, "zipfile": zipfile}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "adapter_source", "exec"), namespace)
    return namespace["chuan_bi_adapter_cv27"]


class AdapterSourceTest(unittest.TestCase):
    def test_extracted_dataset_is_copied_before_editing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            source.mkdir()
            (source / "adapter_config.json").write_text('{"r":16}')
            (source / "adapter_model.safetensors").write_bytes(b"weights")
            destination = load_adapter_helper()(source, root)
            self.assertFalse(destination.is_relative_to(source))
            self.assertEqual((destination / "adapter_model.safetensors").read_bytes(), b"weights")
            (destination / "adapter_config.json").write_text("{}")
            self.assertEqual((source / "adapter_config.json").read_text(), '{"r":16}')
            second = load_adapter_helper()(source, root)
            self.assertNotEqual(destination, second)

    def test_nested_zip_is_still_supported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "adapter.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("cv27/adapter_config.json", "{}")
                output.writestr("cv27/adapter_model.safetensors", b"weights")
            destination = load_adapter_helper()(archive, root)
            self.assertEqual(destination.name, "cv27")
            self.assertTrue((destination / "adapter_model.safetensors").is_file())

    def test_zip_cannot_write_outside_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("../outside.json", "{}")
            with self.assertRaises(ValueError):
                load_adapter_helper()(archive, root)
            self.assertFalse((root / "outside.json").exists())


if __name__ == "__main__":
    unittest.main()
