"""Per-store plate color file: applied when valid, ignored when absent or broken."""

import json
import tempfile
import unittest
from pathlib import Path

from plate_detector.store_colors import install_store_colors, load_store_colors, restore_store_colors


class StoreColorsTest(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plate_colors.json"
            if text is not None:
                path.write_text(text, encoding="utf-8")
            return load_store_colors(path)

    def test_valid_file(self):
        text = json.dumps({"colors": {"red": {"hue_ranges": [[0, 4], [170, 179]], "lab_center": [190, 160]}}})
        self.assertEqual(self.load(text), {"red": ([(0, 4), (170, 179)], (190.0, 160.0))})

    def test_missing_file_keeps_built_in_colors(self):
        self.assertEqual(self.load(None), {})

    def test_broken_files_keep_built_in_colors(self):
        bad = [{}, {"colors": {}}, {"colors": []}]
        for ranges, center, name in (([[5, 200]], [1, 2], "blue"), ([], [1, 2], "blue"), ([[1, 2]], [1], "blue"),
                                     ([[1, 2]], [1, 2], "black")):
            bad.append({"colors": {name: {"hue_ranges": ranges, "lab_center": center}}})
        for text in ["not json", *map(json.dumps, bad)]:
            with self.subTest(text), self.assertLogs("plate_detector.store_colors", "ERROR"):
                self.assertEqual(self.load(text), {})

    def test_import_and_restore_step_back_to_the_built_in_colors(self):
        def text(name):
            return json.dumps({"colors": {name: {"hue_ranges": [[100, 110]], "lab_center": [1, 2]}}})

        with tempfile.TemporaryDirectory() as folder:
            target, source = Path(folder) / "plate_colors.json", Path(folder) / "store.json"
            for name in ("blue", "purple"):
                source.write_text(text(name), encoding="utf-8")
                install_store_colors(source, target)
                self.assertEqual(list(load_store_colors(target)), [name])
            source.write_text("{}", encoding="utf-8")
            with self.assertRaises(KeyError):
                install_store_colors(source, target)
            self.assertEqual(list(load_store_colors(target)), ["purple"])
            self.assertTrue(restore_store_colors(target))
            self.assertEqual(list(load_store_colors(target)), ["blue"])
            self.assertTrue(restore_store_colors(target))
            self.assertFalse(target.exists())
            self.assertFalse(restore_store_colors(target))


if __name__ == "__main__":
    unittest.main()
