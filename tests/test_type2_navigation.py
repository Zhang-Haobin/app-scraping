from dataclasses import asdict
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import yaml

from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_state import Pause, read_json
from src.app_scraping.practice_navigation import PracticeNavigation, navigation_strip, tab_layout
from src.app_scraping.practice_trial import Frame, TEMPLATE_DIR
from src.app_scraping.type2_counter import Type2Counter
from src.app_scraping.type2_live import Type2Live, same_scrolled_view
from src.app_scraping.type2_production_live import ProductionLive
from src.app_scraping.type2_question import SafetyPause
from src.app_scraping.unified_pipeline import Screen, Session, encode


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive" / "analysis" / "type2-navigation-replay"
LABELS = ("題目", "個案", "筆記", "統計")


def tabs(names, centers):
    return {"lines": [{"text": label, "confidence": .5, "bbox_px": [400 * x - 8, 8, 16, 12]}
                      for label, x in zip(names, centers)]}


class PracticeNavigationTests(unittest.TestCase):
    def test_exact_count_order_and_positions_are_required(self):
        four = (.125, .36, .60, .835)
        three = (.167, .481, .796)
        ordinary = ("題目", "筆記", "統計")
        self.assertEqual(tab_layout(tabs(LABELS, four), (400, 28)), "type2")
        self.assertEqual(tab_layout(tabs(ordinary, three), (400, 28)), "type1")
        for names, centers in ((ordinary, (four[0], four[2], four[3])),
                               (("題目", "筆記", "個案", "統計"), four),
                               (("題目", "個案", "筆記"), three),
                               (LABELS, (.12, .27, .60, .835)),
                               (("題目", "個案", "筆記", "統計", "其他"), (*four, .96))):
            with self.subTest(names=names, centers=centers):
                self.assertIsNone(tab_layout(tabs(names, centers), (400, 28)))


@unittest.skipUnless((ARCHIVE / "q113" / "paused.png").is_file(), "production Type 2 pause screenshots unavailable")
class Type2NavigationReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name)
        self.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        self.settings = self.config["collection"]["trial"]
        self.templates = load_templates()
        self.templates["next-question"] = cv2.imread(str(TEMPLATE_DIR / "next-question.png"), cv2.IMREAD_GRAYSCALE)
        self.window = SimpleNamespace(width=859, height=844)
        self.fixture = ARCHIVE / "q113"
        self.saved = read_json(self.fixture / "evidence.json")
        self.screen = Screen.decode(self.saved["answer"])
        self.case = self.saved["case_ref"]

    def frame(self, path):
        frame = Frame(path, self.window, self.settings, self.templates)
        frame.bottom = frame.footer_top
        return frame

    def tab_ocr(self, strip, *_args):
        # Use the recorded OCR on the fixed band of the Q113 screenshot.
        top = 190
        full = read_json(self.fixture / "after-ocr.json")
        return {"lines": [{**row, "bbox_px": [x, y - top, w, h]} for row in full["lines"]
                          for x, y, w, h in [row["bbox_px"]]
                          if top <= y < y + h <= top + strip.height]}

    def test_same_fixed_navigation_is_ocr_read_once_across_past_pause_frames(self):
        navigation = PracticeNavigation()
        paths = [self.fixture / "paused.png", ARCHIVE / "q108" / "supplement-01.png",
                 ARCHIVE / "q037" / "supplement-01.png", ARCHIVE / "q038" / "supplement-01.png",
                 ARCHIVE / "q019-identity-pause.png", ARCHIVE / "q017-overlap-pause.png"]
        self.assertTrue(all(path.is_file() for path in paths))
        with patch("src.app_scraping.practice_navigation.recognize_pixels", side_effect=self.tab_ocr) as ocr:
            for path in paths:
                with self.subTest(path=path):
                    self.assertEqual(navigation.read(self.frame(path), None), "type2")
        ocr.assert_called_once()
        changed = self.frame(self.fixture / "paused.png")
        changed.original.putpixel((80, 218), (0, 0, 0))
        with patch("src.app_scraping.practice_navigation.recognize_pixels", return_value={"lines": []}) as ocr:
            self.assertIsNone(navigation.read(changed, None))
        ocr.assert_called_once()

    def test_type2_uses_case_evidence_for_unknown_tabs_and_rejects_conflicting_tabs(self):
        driver = Type2Live(self.screen.scope, self.config, self.scratch, self.screen.number)
        driver.request = None
        source = self.fixture / "after.png"
        frame = self.frame(source)
        driver.scale = 2
        driver.trial = SimpleNamespace(scratch=source, settings=self.settings, templates=self.templates)
        raw = read_json(self.fixture / "after-ocr.json")
        with (patch.object(frame, "question_content", side_effect=AssertionError("Type 1 parser")),
              patch.object(frame, "counter", side_effect=AssertionError("Type 1 counter")),
              patch("src.app_scraping.unified_live.recognize_image", return_value=raw),
              patch("src.app_scraping.unified_live.secondary_identity", return_value={"matches": True}) as check):
            with patch.object(driver, "practice_layout", return_value=None):
                screen, _, _ = driver.capture_top(frame)
                self.assertEqual(screen, self.screen)
                check.assert_called_once()
            with patch.object(driver, "practice_layout", return_value="type1"):
                with self.assertRaisesRegex(Pause, "导航栏与题面案例证据冲突"):
                    driver.capture_top(frame)
        with (patch.object(driver, "practice_layout", return_value="type2"),
              patch("src.app_scraping.unified_live.recognize_image", return_value={"lines": []}),
              patch.object(frame, "question_content", side_effect=AssertionError("Type 1 parser"))):
            with self.assertRaisesRegex(SafetyPause, "type2_top_unconfirmed"):
                driver.capture_top(frame)

    def test_q113_same_scroll_reuses_confirmed_identity_despite_real_render_drift(self):
        original = self.frame(self.fixture / "supplement-01.png")
        paused = self.frame(self.fixture / "paused.png")
        self.assertFalse(Type2Live.same_view(original, paused))
        self.assertTrue(same_scrolled_view(original, paused))
        scratch = self.scratch / "probe.png"
        copy2(self.fixture / "paused.png", scratch)
        driver = Type2Live(self.screen.scope, self.config, self.scratch, self.screen.number)
        driver.trial = SimpleNamespace(scratch=scratch, frame=Mock(return_value=paused))
        driver.require_window = Mock()
        driver.initial = driver.must_read_top = False
        driver.current, driver.last_body = self.screen, original.body()
        driver.scrolled_anchor = (self.screen, original)
        driver.viewport = driver.frame_record(original, before=0)
        with patch.object(driver, "capture_top", side_effect=AssertionError("unnecessary question classification")):
            self.assertEqual(driver.observe(), self.screen)
            self.assertIs(driver.input_frame(self.screen, answered=True), paused)
        self.assertIsNotNone(paused.next_button())

    def test_nav_change_dark_ink_change_and_other_question_cannot_reuse_scrolled_identity(self):
        original = self.frame(self.fixture / "supplement-01.png")
        paused = self.frame(self.fixture / "paused.png")
        nav_changed = self.frame(self.fixture / "paused.png")
        nav_changed.original.putpixel((80, 218), (0, 0, 0))
        text_changed = self.frame(self.fixture / "paused.png")
        for y in range(300, 1590):
            pixel = text_changed.original.getpixel((750, y))
            if max(pixel) < 145:
                text_changed.original.putpixel((750, y), (pixel[0] + 1, pixel[1], pixel[2]))
                break
        else:
            self.fail("archived question ink unavailable")
        self.assertEqual(navigation_strip(original).tobytes(), navigation_strip(paused).tobytes())
        self.assertFalse(same_scrolled_view(original, nav_changed))
        self.assertFalse(same_scrolled_view(original, text_changed))
        self.assertFalse(same_scrolled_view(original, self.frame(ARCHIVE / "q108" / "supplement-01.png")))

    def test_saved_q113_resumes_from_its_committed_capture_with_the_same_case(self):
        root = ROOT / "data" / "production" / "eaqe" / "production" / "type2"
        question = root / "questions" / self.screen.uid
        if not (question / "capture" / "commit.json").is_file():
            self.skipTest("formal Q113 capture unavailable")
        row = {"state": "export_pending", "case_ref": encode(self.case),
               "capture": str(question / "capture"), "result": str(question / "result")}
        ledger = SimpleNamespace(root=root, scope=self.screen.scope, question=Mock(return_value=row),
                                 operation=lambda _uid, action: {"resolved": encode(asdict(self.screen))}
                                 if action == "answer" else None)
        scratch = self.scratch / "probe.png"
        copy2(self.fixture / "paused.png", scratch)
        driver = ProductionLive(self.screen.scope, self.config, self.scratch, 1,
                                {"screen": self.saved["screen"]}, total=424)
        driver.scale, driver.request = 2, None
        practice = SimpleNamespace(window=self.window, click=Mock(), scroll=Mock())
        driver.trial = SimpleNamespace(scratch=scratch, frame=lambda: self.frame(scratch),
                                       settings=self.settings, templates=self.templates, practice=practice)
        driver.require_window = Mock()
        with patch("src.app_scraping.practice_navigation.recognize_pixels", side_effect=self.tab_ocr) as ocr:
            driver.recover_capture(ledger, Screen.decode(self.saved["screen"]))
            self.assertEqual(driver.observe(), self.screen)
            self.assertIsNotNone(driver.input_frame(self.screen, answered=True).next_button())
            driver.prepare_next(self.screen)
        ocr.assert_called_once()
        Session.verify_result(ledger, self.screen)
        self.assertEqual(driver.reading.detection.case_key, "case-8")
        practice.click.assert_not_called()
        practice.scroll.assert_not_called()

    def test_type2_counter_rejects_disagreement_and_reuses_a_pixel_verified_denominator(self):
        counter = Type2Counter(self.screen.scope, self.scratch / "counter.json")
        frame = self.frame(self.fixture / "before.png")
        raw = read_json(self.fixture / "before.json")
        counter.remember(frame, 424)

        def lines(value):
            return {"lines": [{"text": value, "confidence": .8}]}

        with patch.object(counter, "read_twice", side_effect=[
                [lines("113 / 不明"), lines("113 / 不明")], [lines("113 /"), lines("113 /")]]):
            _, proof = counter.recheck(frame, raw, {(113, 424)})
        self.assertEqual(proof["counter"], [113, 424])
        self.assertTrue(proof["cached_total"])
        with patch.object(counter, "read_twice", return_value=[lines("113/424"), lines("114/424")]):
            with self.assertRaisesRegex(Pause, "读数不一致"):
                counter.recheck(frame, raw, {(113, 424)})
        scrolled = self.frame(self.fixture / "paused.png")
        with patch.object(counter, "read_twice", return_value=[lines(""), lines("")]):
            with self.assertRaisesRegex(Pause, "无法独立核验题号"):
                counter.recheck(scrolled, raw, {(113, 424)})


if __name__ == "__main__":
    unittest.main()
