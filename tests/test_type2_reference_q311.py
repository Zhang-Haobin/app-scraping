from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import yaml

from src.app_scraping.case_navigation import (
    detect_current, detect_reference, verify_reference_identity, verify_returned_question, viewer_close_button,
)
from src.app_scraping.case_reader import Paper, footer_numbers, paper_positions
from src.app_scraping.case_scroll import PortraitPaper, View, measure_shift
from src.app_scraping.estate_scraper import Window
from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_cases import CaseVersion, reference_review
from src.app_scraping.pipeline_state import read_json
from src.app_scraping.practice_trial import Frame
from src.app_scraping.type2_live import Type2Live
from src.app_scraping.type2_production import SCOPE
from src.app_scraping.type2_production_live import ProductionLive
from src.app_scraping.type2_question import build_reading
from src.app_scraping.unified_pipeline import Screen


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "archive/analysis/type2-q311"


@unittest.skipUnless((FIXTURE / "pdf-page-02-footer.json").is_file(), "saved q311 reference evidence is unavailable")
class Reference311Tests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        self.settings = self.config["collection"]["trial"]
        self.folded = FIXTURE / "folded.png"
        self.raw = read_json(FIXTURE / "folded-ocr.json")

    def test_actual_q311_has_distinct_fold_and_pdf_controls_and_five_choices(self):
        with Image.open(FIXTURE / "paused.png") as expanded, Image.open(self.folded) as folded:
            opened = detect_reference(expanded, read_json(FIXTURE / "paused-ocr.json"), 260, 2)
            closed = detect_reference(folded, self.raw, 260, 2)
        self.assertTrue(opened.reference["expanded"])
        self.assertFalse(closed.reference["expanded"])
        self.assertLess(closed.reference["pdf"][2], closed.reference["toggle"][0])
        self.assertEqual((opened.current, opened.total, opened.number), (311, 424, "21"))
        reading = build_reading([self.folded], [{**self.raw, "reference_layout": True}], 2,
                                self.settings, load_templates())
        self.assertEqual(reading.counter, (311, 424))
        self.assertFalse(reading.answered)
        self.assertTrue(reading.complete_options)
        self.assertEqual(reading.summary()["visible_options"], list("ABCDE"))

    def test_overlay_return_requires_same_question_and_state(self):
        reader = SimpleNamespace(source=self.folded, window=Window(1, 0, 0, 854, 839))
        with Image.open(self.folded) as image:
            view = View(np.asarray(image.convert("L")), 230, 2)
            breadcrumb = {"lines": [line for line in self.raw["lines"] if "21：" in line["text"]]}
            with (patch("src.app_scraping.case_navigation.recognize_image", return_value=self.raw),
                  patch("src.app_scraping.case_navigation.recognize_pixels", return_value=breadcrumb)):
                detected, before = detect_current(reader, view, None, 130, 49, reference_layout=True)
            self.assertEqual(detected.number, "21")
            _, check = verify_returned_question(image, self.raw, view, before, image, reader.window, 260, 1580)
            self.assertTrue(check["passed"], check)
            changed = {**before, "answered": True}
            _, check = verify_returned_question(image, self.raw, view, changed, image, reader.window, 260, 1580)
            self.assertIn("answer_or_option_state", check["failures"])

    def test_pdf_identity_requires_case_background_beyond_generic_viewer_title(self):
        opened = read_json(FIXTURE / "paused-ocr.json")
        pdf = read_json(FIXTURE / "pdf-viewer-ocr.json")
        with Image.open(FIXTURE / "paused.png") as image:
            question = detect_reference(image, opened, 260, 2)
        with Image.open(FIXTURE / "pdf-viewer.png") as image:
            view = View(np.asarray(image.convert("L")), 230, 2)
            self.assertEqual(viewer_close_button(image, pdf, view, question), (31, 120, 51, 152))
            paper, = paper_positions(view.gray, view.top, view.scale)
            self.assertTrue(paper.top_edge)
            self.assertFalse(paper.bottom_edge)
        result = verify_reference_identity(question, opened, pdf, pdf)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["reference_control"], "EAQE1540846237")
        unrelated = {**opened, "lines": [row for row in opened["lines"] if row["bbox_px"][1] < 600]}
        self.assertEqual(verify_reference_identity(question, unrelated, pdf, pdf)["status"], "rejected")

    def test_real_pdf_last_paper_reassembles_without_losing_table_width_or_footer(self):
        with Image.open(FIXTURE / "pdf-appendix.png") as first, Image.open(FIXTURE / "pdf-bottom.png") as last:
            # Align the lateral offsets of the user's two different screenshot crops.
            top = first.convert("RGB").crop((90, 5, 1473, 1405))
            bottom = last.convert("RGB").crop((164, 230, 1547, 1635))
        shift = measure_shift(np.asarray(top.convert("L")), np.asarray(bottom.convert("L"))[:top.height])
        self.assertEqual(shift, 549)
        pages = PortraitPaper()
        self.assertIsNone(pages.add(top, Paper((0, 0, *top.size), True, False), 0))
        page, paper = pages.add(bottom, Paper((0, 0, *bottom.size), False, True), shift)
        self.assertEqual(page.size, (1383, 1954))
        self.assertTrue(paper.top_edge and paper.bottom_edge)
        self.assertEqual(page.crop((0, page.height - 100, page.width, page.height)).tobytes(),
                         bottom.crop((0, bottom.height - 100, bottom.width, bottom.height)).tobytes())
        footer = read_json(FIXTURE / "pdf-page-02-footer.json")["reading"]
        self.assertEqual(footer_numbers(footer), (2, 2))

    def test_simulated_q312_reuses_only_the_reviewed_matching_case_version(self):
        with Image.open(self.folded) as image:
            detected = detect_reference(image, self.raw, 260, 2)
        next_question = Screen(SCOPE, "type2", 312, 424, "next stem", False, case_number="21")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            driver = ProductionLive(SCOPE, self.config, root / "scratch", 1, total=424)
            capture, ocr = root / "capture", root / "ocr"
            capture.mkdir()
            ocr.mkdir()
            version = CaseVersion(SCOPE.case_uid("21"), "21", "capture", "ocr", str(capture), str(ocr))
            driver.verified_version = version
            driver.verified_card = detected.card_proof
            driver.version_stamps = driver.case_stamps(version)
            driver.observe = Mock(return_value=next_question)
            driver.reading = SimpleNamespace(detection=detected)
            store = Mock()
            with patch.object(Type2Live, "case_for", return_value=version) as cold:
                self.assertEqual(driver.case_for(store, next_question), version)
                self.assertEqual(driver.case, asdict(version))
                cold.assert_not_called()
                store.resolve.assert_not_called()
                driver.reading.detection = replace(detected, card_proof={**detected.card_proof, "ink": "different"})
                driver.case_for(store, next_question)
                cold.assert_called_once()

    def test_production_switches_between_saved_three_and_four_tab_type2_frames(self):
        old = ROOT / "archive/analysis/type2-q249/paused.png"
        if not old.is_file():
            self.skipTest("saved four-tab q249 frame is unavailable")
        samples = ((old, "four_tabs", (249, 424), "16"),
                   (self.folded, "three_tabs", (311, 424), "21"),
                   (old, "four_tabs", (249, 424), "16"))
        with TemporaryDirectory() as directory:
            driver = ProductionLive(SCOPE, self.config, Path(directory) / "scratch", 1, total=424)
            driver.scale, driver.request = 2, None
            driver.trial = SimpleNamespace(settings=self.settings, templates=load_templates())
            for path, tabs, counter, case in samples:
                raw = read_json(path.with_name(f"{path.stem}-ocr.json"))
                size = raw["size_px"]
                frame = Frame(path, Window(1, 0, 0, size[0] // 2, size[1] // 2),
                              self.settings, driver.trial.templates)
                driver.trial.scratch = path
                with (patch.object(driver, "practice_layout", return_value=tabs),
                      patch.object(driver.counter, "recheck", return_value=(raw, {"counter": counter})),
                      patch("src.app_scraping.type2_production_live.recognize_image", return_value=raw),
                      patch("src.app_scraping.type2_production_live.secondary_identity", return_value={"matches": True})):
                    screen, reading, _ = driver.read_production_top(frame, {counter})
                self.assertEqual((screen.kind, screen.case_number), ("type2", case))
                self.assertEqual(bool(reading.detection.reference), tabs == "three_tabs")


class ReferenceCoverageTests(unittest.TestCase):
    def test_review_tracks_the_exact_pdf_pages_and_control_number(self):
        case = {"identity": {"number": "21", "reference_control": "EAQE1540846237"},
                "pages": [{"files_sha256": {"page.png": "first"}}, {"files_sha256": {"page.png": "last"}}]}
        before = reference_review(case)
        case["pages"][1]["files_sha256"]["page.png"] = "different"
        self.assertNotEqual(reference_review(case), before)
