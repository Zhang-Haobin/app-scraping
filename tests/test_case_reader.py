import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from src.app_scraping.case_reader import CaseCapture, find_paper, footer_numbers


def reading(text, confidence=0.6):
    return {"text": text, "lines": [{"text": text, "confidence": confidence}]}


def draw_window(path, box, stamp):
    image = Image.new("RGB", (860, 840), (240, 240, 240))
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = box
    draw.rectangle((left, top, right - 1, bottom - 1), fill="white")
    draw.rectangle((left + 45, top + 60, left + 45 + stamp, top + 70), fill="black")
    image.save(path)
    return np.asarray(image.convert("L"))


class CaseReaderTests(unittest.TestCase):
    def test_landscape_portrait_and_clipping(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "window.png"
            for geometry in ((85, 210, 776, 699), (227, 198, 633, 771)):
                self.assertEqual(find_paper(draw_window(source, geometry, 25), 168, 1), [geometry])
            for geometry in ((85, 168, 776, 655), (225, 300, 635, 840), (0, 208, 685, 700)):
                self.assertEqual(find_paper(draw_window(source, geometry, 25), 168, 1), [])

    def test_both_languages_and_literal_numbers_required(self):
        self.assertEqual(footer_numbers(reading("第６頁，共６頁PAGE60F6", 0.3)), (6, 6))
        self.assertEqual(footer_numbers(reading("第 2 頁, 共 6 頁 PAGE 2 OF 6")), (2, 6))
        for text in ("第 2 頁，共 6 頁", "PAGE 2 OF 6", "第2頁，共6頁 PAGE 3 OF 6",
                     "第2頁，共6頁 PAGE 2 OF 8", "第7頁，共6頁 PAGE 7 OF 6",
                     "第0頁，共6頁 PAGE 0 OF 6", "第2頁，共6頁 PAGE Z OF 6"):
            self.assertIsNone(footer_numbers(reading(text)), text)

    def test_stability_duplicate_suppression_and_resume(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            source = output / "input.png"
            draw_window(source, (85, 210, 776, 699), 25)
            session = CaseCapture(output, "case", 2)
            with patch("src.app_scraping.case_reader.recognize_pixels", return_value=reading("第2頁，共2頁 PAGE 2 OF 2")) as ocr:
                session.observe(source, 168, 1, 0, None)
                session.observe(source, 168, 1, 0.2, None)
                ocr.assert_not_called()
                session.observe(source, 168, 1, 0.6, None)
                session.observe(source, 168, 1, 1.2, None)
                self.assertEqual(ocr.call_count, 1)
                self.assertEqual(session.missing, [1])

            # A stale manifest reflects a crash just after the page directory was committed.
            (output / "manifest.json").unlink()
            resumed = CaseCapture(output, "case", 2)
            self.assertEqual(resumed.missing, [1])
            with patch("src.app_scraping.case_reader.recognize_pixels", return_value=reading("第1頁，共2頁 PAGE 1 OF 2")) as ocr:
                resumed.observe(source, 168, 1, 0, None)
                resumed.observe(source, 168, 1, 0.6, None)
                ocr.assert_not_called()
                draw_window(source, (85, 210, 776, 699), 35)
                resumed.observe(source, 168, 1, 1.0, None)
                resumed.observe(source, 168, 1, 1.6, None)
                self.assertEqual(ocr.call_count, 1)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "captured")
            self.assertEqual(manifest["missing_pages"], [])
            self.assertEqual([page["page"] for page in manifest["pages"]], [1, 2])

    def test_conflicting_totals_never_write_page_or_retry_stationary_footer(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            source = output / "input.png"
            draw_window(source, (85, 210, 776, 699), 25)
            session = CaseCapture(output, "case", 2)
            with patch("src.app_scraping.case_reader.recognize_pixels", return_value=reading("第1頁，共3頁 PAGE 1 OF 3")) as ocr:
                session.observe(source, 168, 1, 0, None)
                with self.assertRaisesRegex(ValueError, "校验值"):
                    session.observe(source, 168, 1, 0.6, None)
                session.observe(source, 168, 1, 1.2, None)
                self.assertEqual(ocr.call_count, 1)
            self.assertEqual(session.missing, [1, 2])
            self.assertFalse(any(session.pages_root.glob("page-*")))

    def test_total_is_learned_and_retained_without_optional_check(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            source = output / "input.png"
            draw_window(source, (85, 210, 776, 699), 25)
            session = CaseCapture(output, "case", None)
            self.assertFalse(session.complete)
            self.assertIsNone(session.missing)
            with patch("src.app_scraping.case_reader.recognize_pixels", return_value=reading("第1頁，共3頁 PAGE 1 OF 3")):
                session.observe(source, 168, 1, 0, None)
                session.observe(source, 168, 1, 0.6, None)
            self.assertEqual(session.missing, [2, 3])
            self.assertEqual(CaseCapture(output, "case", None).expected_pages, 3)
            with self.assertRaisesRegex(ValueError, "总页数"):
                CaseCapture(output, "case", 2)


if __name__ == "__main__":
    unittest.main()
