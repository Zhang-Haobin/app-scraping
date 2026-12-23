import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image
import yaml

from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_state import Pause, Scope
from src.app_scraping.practice_trial import Explanation, Frame, MIN_SCROLL_OVERLAP, TEMPLATE_DIR, overlap_fraction, scroll_displacement
from src.app_scraping.unified_live import Live, Type1Live, live_driver
from src.app_scraping.unified_pipeline import Screen, Session


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "archive/analysis/type1-speed-pilot/run-20261222T125639.548071Z/eaqe/speed-pilot/type1"
D1 = ROOT / "archive/analysis/type1-stability-100/run-20261223T013541Z-SuC6oK/eaqe/stability-100/type1"
PRODUCTION = ROOT / "data/production/eaqe/production/type1"
QUESTION_960 = PRODUCTION / "questions/q-51c7f05113486a4abbacf7a43d3f8c18bffa1fc54f1a5b13a8a81521f50a6492"


def navigation(labels, anchors=(.167, .481, .795)):
    return {"lines": [{"text": label, "confidence": .5, "bbox_px": [anchor * 800 - 8, 1, 16, 12]}
                      for label, anchor in zip(labels, anchors)]}


class Type1FastLiveTests(unittest.TestCase):
    def setUp(self):
        self.scope = Scope("bank", "test", "standard")
        self.frame = Mock()
        self.frame.top = 130
        self.frame.sy = 1
        self.frame.original = Image.new("RGB", (800, 810))
        self.frame.gray = np.zeros((810, 800), dtype=np.uint8)
        self.frame.body.return_value = self.frame.gray[130:750, 200:600]
        self.frame.question_content.return_value = SimpleNamespace(stem=np.array([[1, 0, 1]], dtype=np.uint8))
        self.frame.counter.return_value = (2, 40)
        self.frame.answered.return_value = False
        self.frame.option_a.return_value = (220, 420)
        self.frame.footer_top = 750

    def test_verified_tab_layout_is_cached_but_each_question_counter_is_checked(self):
        live = Type1Live(self.scope, {}, Path("/unused"), 2)
        live.request = object()
        with (patch("src.app_scraping.unified_live.recognize_pixels", return_value=navigation(("題目", "筆記", "統計"))) as vision,
              patch.object(live.counter_identity, "verify", side_effect=(((2, 40), {}), ((3, 40), {}))) as counter,
              patch.object(Live, "capture_top") as fallback):
            first, _, reading = live.capture_top(self.frame)
            second, _, _ = live.capture_top(self.frame)
        self.assertEqual((first.kind, first.number, second.number), ("type1", 2, 3))
        self.assertEqual(reading["source_region"], "practice_tabs")
        self.assertEqual(reading["counter"], [2, 40])
        vision.assert_called_once()
        self.assertEqual(counter.call_count, 2)
        self.frame.counter.assert_not_called()
        fallback.assert_not_called()

    def test_case_tabs_unknown_layout_and_missing_stem_use_original_classifier(self):
        candidate = Screen(self.scope, "type2", 2, 40, "stem", False, case_number="1")
        for words, anchors, counter in (
                (("題目", "個案", "筆記", "統計"), (.13, .36, .60, .83), (2, 40)),
                (("題目", "筆記", "統計"), (.13, .60, .83), (2, 40)),
                (("題目", "筆記", "統計"), (.167, .481, .795), None)):
            with self.subTest(words=words, anchors=anchors, counter=counter):
                live = Type1Live(self.scope, {}, Path("/unused"), 2)
                live.request = object()
                self.frame.counter.return_value = counter
                self.frame.question_content.return_value = (None if counter is None else
                                                             SimpleNamespace(stem=np.array([[1, 0, 1]])))
                with (patch("src.app_scraping.unified_live.recognize_pixels", return_value=navigation(words, anchors)),
                      patch.object(Live, "capture_top", return_value=(candidate, None, {})) as fallback):
                    screen, _, _ = live.capture_top(self.frame)
                self.assertEqual(screen, candidate)
                fallback.assert_called_once_with(self.frame)

    def test_answer_and_transition_reuse_their_verified_frames(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.png"
            path.write_bytes(b"probe")
            live = Type1Live(self.scope, {}, Path(tmp), 2)
            live.trial = Mock(scratch=path)
            live.trial.practice.app_config = {}
            live.trial.practice.window = object()
            live.trial.wait_for_answer.return_value = self.frame
            pending_answer = Screen(self.scope, "type1", 2, 40, "stem", False)
            answered = Screen(self.scope, "type1", 2, 40, "stem", True)
            live.current = pending_answer
            live.frame_record = (self.frame, 10.)
            live.reading = self.frame.question_content()
            with (patch("src.app_scraping.unified_live.monotonic", return_value=10.),
                  patch("src.app_scraping.unified_live.find_window", return_value=live.trial.practice.window),
                  patch.object(live, "observe_frame", side_effect=(answered, pending_answer)) as observe_frame,
                  patch.object(live, "turn", return_value=self.frame),
                  patch.object(live, "save_type1_capture", return_value=(self.frame, [])) as save):
                live.answer(pending_answer)
                live.trial.practice.click.assert_called_once_with(220, 420)
                self.frame.answered.return_value = True
                self.assertEqual(live.observe(), answered)
                live.current = answered
                live.next(answered)
                self.assertEqual(live.observe(), pending_answer)
                live.current = answered
                live.capture(answered, Path(tmp))
                save.assert_called_once_with(answered, Path(tmp), self.frame)
            self.assertEqual(observe_frame.call_count, 2)
            live.trial.frame.assert_not_called()

    @unittest.skipUnless(PILOT.is_dir(), "local Type 1 speed pilot screenshots unavailable")
    def test_post_scroll_real_frame_reuses_verified_type1_identity(self):
        capture = next(path.parent for path in PILOT.glob("questions/*/capture/originals/metadata.json")
                       if json.loads(path.read_text(encoding="utf-8"))["original_question_number"] == 2)
        paused = next(PILOT.glob("diagnostics/*.png"))
        config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        settings = config["collection"]["trial"]
        templates = load_templates()
        templates["next-question"] = cv2.imread(str(TEMPLATE_DIR / "next-question.png"), cv2.IMREAD_GRAYSCALE)
        with Image.open(paused) as source:
            window = SimpleNamespace(width=source.width // 2, height=source.height // 2)
        top, final, observed = [Frame(path, window, settings, templates)
                                for path in (capture / "01.png", capture / "02.png", paused)]
        np.testing.assert_array_equal(final.body(), observed.body())
        np.testing.assert_array_equal(final.gray[:final.top], observed.gray[:observed.top])
        self.assertFalse(np.array_equal(top.gray[:top.top], observed.gray[:observed.top]))
        self.assertIsNotNone(top.question_content())
        self.assertIsNone(observed.question_content())
        self.assertIsNotNone(observed.next_button())

        def save_question(frame, _reading, number, folder):
            self.assertIs(frame, top)
            self.assertEqual(number, 2)
            folder.mkdir()
            return final, 2, [{"shift_points": 213}]

        with TemporaryDirectory() as tmp:
            live = Type1Live(self.scope, config, Path(tmp), 2)
            live.trial = Mock(scratch=paused, frame=Mock(return_value=observed))
            live.trial.save_question.side_effect = save_question
            live.scale = final.sy
            live.current = Screen(self.scope, "type1", 2, 1394, "verified stem", True)
            live.reading = top.question_content()
            live.frame_record = (top, 10.)
            live.last_header = top.gray[:top.top]
            with (patch("src.app_scraping.unified_live.monotonic", return_value=10.),
                  patch.object(live, "require_window"),
                  patch.object(live, "capture_top", side_effect=Pause("question top is offscreen")) as classify):
                live.capture(live.current, Path(tmp))
                self.assertEqual(live.observe(), live.current)
            classify.assert_not_called()
            live.trial.practice.click.assert_not_called()

    def test_changed_view_or_answer_state_still_requires_identity_recheck(self):
        for change in ("header", "body", "answer"):
            with self.subTest(change=change):
                live = Type1Live(self.scope, {}, Path("/unused"), 2)
                live.trial = Mock(frame=Mock(return_value=self.frame))
                live.current = Screen(self.scope, "type1", 2, 1394, "verified stem", True)
                live.last_header = np.zeros_like(self.frame.gray[:self.frame.top])
                live.last_body = np.zeros_like(self.frame.body())
                live.must_read_top = False
                self.frame.gray.fill(0)
                self.frame.answered.return_value = change != "answer"
                if change == "header":
                    self.frame.gray[0, 0] = 1
                if change == "body":
                    self.frame.body()[0, 0] = 1
                with patch.object(live, "capture_top", side_effect=Pause("identity unconfirmed")) as classify:
                    with self.assertRaisesRegex(Pause, "identity unconfirmed"):
                        live.observe()
                classify.assert_called_once_with(self.frame)
                live.trial.practice.click.assert_not_called()

    def test_expired_frame_is_refreshed_and_foreground_failure_prevents_click(self):
        live = Type1Live(self.scope, {}, Path("/unused"), 2)
        live.trial = Mock(scratch=Path("/unused"))
        screen = Screen(self.scope, "type1", 2, 40, "stem", False)
        live.current = screen
        live.frame_record = (self.frame, 5.)
        with (patch("src.app_scraping.unified_live.monotonic", return_value=10.),
              patch.object(live, "observe") as refresh,
              patch.object(live, "require_window", side_effect=Pause("foreground lost"))):
            with self.assertRaisesRegex(Pause, "foreground lost"):
                live.answer(screen)
        refresh.assert_called_once()
        live.trial.practice.click.assert_not_called()

    def test_only_explicit_type1_uses_fast_driver(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.yaml"
            cfg.write_text("{}", encoding="utf-8")
            for mode, conservative, expected in (("type1", False, Type1Live), ("type1", True, Live),
                                                  ("type2", False, Live), ("auto", False, Live)):
                args = SimpleNamespace(data_root=root, mode=mode, run_id="run", start_at=1, config=cfg,
                                       conservative_type1=conservative)
                self.assertIs(type(live_driver(args, self.scope)), expected)

    @unittest.skipUnless(QUESTION_960.is_dir(), "question 960 reference-table screenshot unavailable")
    def test_reference_table_can_leave_the_correct_answer_and_explanation_below_viewport(self):
        before = QUESTION_960 / "before/window.png"
        answered = QUESTION_960 / "capture/originals/01.png"
        if not answered.is_file():
            answered = ROOT / "archive/analysis/type1-production-970-final/question-960-answered-top.png"
        settings = yaml.safe_load((ROOT / "config.yaml").read_text())["collection"]["trial"]
        templates = load_templates()
        with Image.open(before) as image:
            window = SimpleNamespace(width=image.width // 2, height=image.height // 2)
        previous, after = (Frame(path, window, settings, templates) for path in (before, answered))
        stem = previous.question_content()
        self.assertIsNotNone(stem)
        self.assertTrue(after.next_enabled)
        self.assertTrue(after.answer_marker_visible())
        self.assertFalse(after.answer_marker_visible(correct_only=True))
        self.assertFalse(after.explanation_ready(after.question_content().options_bottom))
        self.assertTrue(after.answered_question_ready(stem))
        x, y = after.main_scroll_point(after.question_content())
        self.assertGreater(x, after.mid)
        self.assertLess(x, after.right)
        self.assertGreater(y, (after.top + after.footer_top) / 2)
        self.assertLess(y, after.question_content().option_a_y - 25)
        after.next_enabled = False
        self.assertFalse(after.answered_question_ready(stem))

    @unittest.skipUnless((QUESTION_960 / "capture/originals/02.png").is_file(), "question 960 supplement unavailable")
    def test_reference_supplement_preserves_overlap_and_verifies_the_explanation(self):
        folder = QUESTION_960 / "capture/originals"
        with Image.open(folder / "01.png") as image:
            window = SimpleNamespace(width=image.width // 2, height=image.height // 2)
        settings = yaml.safe_load((ROOT / "config.yaml").read_text())["collection"]["trial"]
        templates = load_templates()
        top, bottom = (Frame(folder / name, window, settings, templates) for name in ("01.png", "02.png"))
        shift = scroll_displacement(top, bottom)
        self.assertGreater(shift, 0)
        self.assertGreaterEqual(overlap_fraction(top, bottom, shift), MIN_SCROLL_OVERLAP)
        self.assertTrue(bottom.answer_marker_visible(correct_only=True))
        explanation = Explanation()
        self.assertFalse(explanation.complete(top, 0))
        self.assertTrue(explanation.complete(bottom, shift))

    def test_matching_turn_counter_does_not_do_extra_ocr(self):
        live = Type1Live(self.scope, {}, Path("/unused"), 1)
        live.current = Screen(self.scope, "type1", 1, 40, "previous", True)
        live.expected_next = (2, 40)
        live.initial = False
        with (patch.object(live, "read_ordinary_tabs", return_value={"source_region": "practice_tabs"}),
              patch.object(live.counter_identity, "verify", return_value=((2, 40), {})) as verify):
            screen, _, _ = live.capture_top(self.frame)
        live.current.verify_next(screen)
        verify.assert_called_once_with(self.frame, live.read_counter, expected={(2, 40)},
                                       previous=None, start=None, force_full=False)
        self.frame.counter.assert_not_called()

    def test_confirmed_ordinary_layout_does_not_bypass_failed_counter(self):
        live = Type1Live(self.scope, {}, Path("/unused"), 1)
        with (patch.object(live, "read_ordinary_tabs", return_value={"source_region": "practice_tabs"}),
              patch.object(live.counter_identity, "verify", side_effect=Pause("counter identity unconfirmed")),
              patch.object(Live, "capture_top") as fallback,
              self.assertRaisesRegex(Pause, "counter identity unconfirmed")):
            live.capture_top(self.frame)
        fallback.assert_not_called()

    @unittest.skipUnless(D1.is_dir(), "D1 pause screenshot unavailable")
    def test_d1_pause_real_frame_proves_next_and_recovers_same_unresolved_turn(self):
        paused = next((D1 / "diagnostics").glob("*.png"))
        config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        checkpoint = json.loads(paused.with_suffix(".json").read_text(encoding="utf-8"))["cursor"]
        previous = Screen.decode(checkpoint["screen"])
        before = D1 / "questions" / previous.uid / "before" / "window.png"
        settings = config["collection"]["trial"]
        templates = load_templates()
        templates["question-heading"] = cv2.imread(str(TEMPLATE_DIR / "question-heading.png"), cv2.IMREAD_GRAYSCALE)
        with Image.open(paused) as source:
            window = SimpleNamespace(width=source.width // 2, height=source.height // 2)
        old_frame, frame = (Frame(path, window, settings, templates) for path in (before, paused))
        self.assertFalse(frame.answered())
        self.assertFalse(np.array_equal(old_frame.question_content().stem, frame.question_content().stem))

        def read_roi(_image, field):
            value = {"full_counter": "30 / 139ąźł", "question_number": "30", "total_questions": "1394"}[field]
            return {"lines": [{"text": value, "confidence": 1.0}]}

        for resume in (False, True):
            with self.subTest(resume=resume):
                live = Type1Live(previous.scope, config, Path("/unused"), 1,
                                 checkpoint if resume else None)
                if not resume:
                    live.initial = False
                    live.current, live.expected_next = previous, (previous.number + 1, previous.total)
                live.counter_identity.legacy_before = before.parent
                with (patch.object(live, "read_ordinary_tabs", return_value={"source_region": "practice_tabs"}),
                      patch.object(live, "read_counter", side_effect=read_roi) as ocr):
                    current = live.observe_frame(frame)
                self.assertEqual(current.number, previous.number + 1)
                self.assertEqual(current.total, previous.total)
                previous.verify_next(current)
                method = "local_ocr_verified_total" if resume else "separate_counter_ocr"
                self.assertEqual(live.raw["counter_verification"]["method"], method)
                self.assertEqual(ocr.call_count, 2 if resume else 3)
                if resume:
                    ledger, driver = Mock(), Mock()
                    ledger.operation.return_value = {"resolved": None}
                    session = Session(Path("/unused"), previous.scope, "type1", "run", driver)
                    self.assertEqual(session.advance(ledger, previous, current), current)
                    ledger.resolve.assert_called_once()
                    driver.next.assert_not_called()
                    driver.answer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
