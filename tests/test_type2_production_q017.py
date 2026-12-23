from dataclasses import asdict, replace
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import yaml

from src.app_scraping.ocr_layout import LayoutError, load_screenshots, load_templates, stitch
from src.app_scraping.pipeline_state import file_hash, read_json
from src.app_scraping.practice_trial import Frame, TEMPLATE_DIR, overlap_fraction, scroll_displacement
from src.app_scraping.type2_production import ProductionSession
from src.app_scraping.type2_production_live import ProductionLive
from src.app_scraping.type2_question import build_reading, read_before, verify_answered_explanation
from src.app_scraping.unified_pipeline import Screen, encode, read_field


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "archive" / "analysis" / "type2-production-q017"


@unittest.skipUnless((FIXTURE / "evidence.json").is_file(), "Type 2 question 17 archived capture unavailable")
class Question17ReplayTests(unittest.TestCase):
    def setUp(self):
        saved = read_json(FIXTURE / "evidence.json")
        self.screen = Screen.decode(saved["screen"])
        self.answered = Screen.decode(saved["answer"])
        self.case = saved["case_ref"]
        self.scale = saved["scale"]
        self.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        self.settings = self.config["collection"]["trial"]
        self.templates = load_templates()
        self.templates["next-question"] = cv2.imread(str(TEMPLATE_DIR / "next-question.png"), cv2.IMREAD_GRAYSCALE)
        self.paths = [FIXTURE / "after.png", FIXTURE / "supplement-01.png"]
        self.ocr_paths = [path.with_name(f"{path.stem}-ocr.json") for path in self.paths]
        self.raw = [read_json(path) for path in self.ocr_paths]
        self.window = SimpleNamespace(width=859, height=844)
        self.shift = saved["shift_points"]

    def snapshot(self, path):
        frame = Frame(path, self.window, self.settings, self.templates)
        frame.bottom = frame.footer_top
        return frame

    def test_measured_drag_aligns_the_real_images_and_verifies_the_explanation_end(self):
        first, second = (self.snapshot(path) for path in self.paths)
        self.assertEqual(scroll_displacement(first, second), self.shift)
        self.assertIsNotNone(first.next_button())
        self.assertIsNone(second.next_button())
        overlap = overlap_fraction(first, second, self.shift)
        pairs = [{"shift_points": self.shift, "overlap": overlap}]
        cropped = load_screenshots(self.paths, self.scale, self.settings)
        with self.assertRaisesRegex(LayoutError, "位移及重叠"):
            stitch(cropped, self.scale, (round(overlap, 3),), recovery=True)
        reading = build_reading(self.paths, self.raw, self.scale, self.settings, self.templates, pairs)
        match, = reading.stack.matches
        self.assertEqual(match["method"], "corroborated_logical_ink")
        self.assertEqual(match["shift_px"], self.shift * self.scale)
        self.assertAlmostEqual(match["overlap"], overlap, places=4)
        self.assertGreaterEqual(match["ink_agreement"], .88)
        self.assertEqual(reading.detection.case_key, "case-2")
        self.assertEqual(reading.counter, (17, 424))
        self.assertEqual(reading.summary()["visible_options"], list("ABCDE"))
        self.assertEqual(reading.layout.answer, "B")
        before, _, _ = read_before(FIXTURE / "before", self.scale, self.settings, self.templates)
        reference = SimpleNamespace(case_key="case-2", case_name=before.detection.name)
        report = {}
        region = verify_answered_explanation(before, reading, (17, 424), reference, self.scale, report)
        self.assertEqual(region.box, (34, 1048, 926, 1480))
        self.assertTrue(report["explanation_probe"]["gray_bands"][0]["bottom_verified"])

    def test_logical_ink_recovery_rejects_reverse_scroll_and_a_wrong_displacement(self):
        for paths, raw, overlap in ((self.paths[::-1], self.raw[::-1], 545 / 665),
                                    (self.paths, self.raw, 0.74)):
            with self.subTest(overlap=overlap), self.assertRaisesRegex(LayoutError, "位移及重叠"):
                build_reading(paths, raw, self.scale, self.settings, self.templates,
                              [{"shift_points": round(665 * (1 - overlap)), "overlap": overlap}])

    def test_resume_commits_scrolled_question_with_its_existing_case(self):
        if not Path(self.case["capture_dir"]).is_dir() or not Path(self.case["ocr_dir"]).is_dir():
            self.skipTest("formal Case 2 artifacts unavailable")
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            session = ProductionSession(root, self.screen.scope, "resume", total=424, reserve_mib=0,
                                        settings=self.settings)
            self.addCleanup(session.close)
            ledger = session.prepare()
            case = dict(self.case)
            old_base = Path(case["capture_dir"]).parents[1]
            for label in ("capture_dir", "ocr_dir"):
                source = Path(case[label])
                target = ledger.root / "cases" / case["uid"] / source.relative_to(old_base)
                copytree(source, target)
                case[label] = str(target)
            uid = self.screen.uid
            ledger.identify(uid, asdict(self.screen))
            ledger.advance(uid, "case_bound", case_ref=encode(case))
            ledger.advance(uid, "before_saved")
            ledger.intent(uid, "answer", asdict(self.screen))
            ledger.advance(uid, "answer_intent")
            ledger.resolve(uid, "answer", asdict(self.answered))
            ledger.advance(uid, "answered")
            cursor = ledger.cursor("resume", {"screen": asdict(self.screen), "stop_at": 17})
            question_dir = ledger.root / "questions" / uid
            copytree(FIXTURE / "before", question_dir / "before")
            staging = question_dir / ".capture.stage-replay"
            staging.mkdir()
            for source in self.paths + self.ocr_paths:
                copy2(source, staging / source.name)
            scratch = ledger.root / "scratch"
            scratch.mkdir()
            probe = scratch / "probe.png"
            copy2(self.paths[1], probe)
            session.driver = driver = ProductionLive(self.screen.scope, self.config, scratch, 1, cursor, total=424)
            driver.scale = self.scale
            practice = SimpleNamespace(window=self.window, scroll=Mock())
            driver.trial = SimpleNamespace(frame=lambda: self.snapshot(probe), scratch=probe, settings=self.settings,
                                           templates=self.templates, practice=practice, wait=2)
            value = {"uid": uid, "number": 17, "total": 424, "kind": "type2", "case": case, "stem": "題幹",
                     "options": dict(zip("ABCDE", "甲乙丙丁戊")), "answer": "B", "explanation": "解析",
                     "checked_answer": True, "checked_explanation": True, "needs_review": []}
            with (patch.object(driver, "require_window"),
                  patch.object(driver, "practice_layout", return_value="four_tabs"),
                  patch.object(driver, "answer", Mock(side_effect=AssertionError("repeated answer"))),
                  patch.object(driver, "case_for", Mock(side_effect=AssertionError("repeated case capture"))),
                  patch("src.app_scraping.type2_production.recognize_type2_capture", return_value=value)):
                driver.recover_capture(ledger, self.screen)
                self.assertIsNotNone(driver.recovered)
                status = session.run(17)
            self.assertEqual(status["status"], "completed")
            self.assertEqual(ledger.question(uid)["state"], "export_pending")
            self.assertEqual(Path(read_json(ledger.root / "questions" / uid / "result" / "question.json")["case"]["capture_dir"]),
                             Path(case["capture_dir"]))
            for source in self.paths:
                self.assertEqual(file_hash(question_dir / "capture" / source.name), file_hash(source))
            self.assertFalse(staging.exists())

            top = build_reading([self.paths[0]], [self.raw[0]], self.scale, self.settings, self.templates)
            next_screen = replace(self.screen, number=18, fingerprint="next stem")
            original_capture_top = driver.capture_top

            def rewind(distance, *, method, point):
                self.assertIsNone(ledger.operation(uid, "next"))
                self.assertEqual((distance, method, point), (-165, "drag", (559, 164)))
                copy2(self.paths[0], probe)

            def turn(frame):
                self.assertEqual(frame.next_button(), (489, 823))
                self.assertIsNotNone(ledger.operation(uid, "next"))
                driver.must_read_top = True
                copy2(self.paths[1], probe)
                return self.snapshot(probe)

            def observe_top(frame):
                if driver.expected_next is not None:
                    return next_screen, top, self.raw[0]
                return original_capture_top(frame)

            with (patch.object(driver, "require_window"),
                  patch.object(driver, "practice_layout", return_value="four_tabs"),
                  patch.object(practice, "scroll", side_effect=rewind) as scroll,
                  patch.object(driver, "turn", side_effect=turn) as next_click,
                  patch.object(driver, "capture_top", side_effect=observe_top),
                  patch.object(driver, "read_production_top", return_value=(self.answered, top, self.raw[0]))):
                # Restart again from the committed capture, with the footer
                # still hidden. The same proof is usable without its old stage.
                driver.recovered = None
                driver.recover_capture(ledger, self.screen)
                self.assertIsNotNone(driver.recovered)
                turned = session.advance(ledger, self.answered, self.answered)
            self.assertEqual(turned, next_screen)
            self.assertEqual(Screen.decode(read_field(ledger.operation(uid, "next"), "resolved")), next_screen)
            scroll.assert_called_once()
            next_click.assert_called_once()


class Question325SubpixelTests(unittest.TestCase):
    QDIR = ROOT / "data/production/eaqe/production/type2/questions/q-5b80efeb54d7a5fd426d12a8db49baafd91bb8bd2f36379ab561c4f413040ace"
    STAGE = QDIR / ".capture.stage-6a0e0611b6e74ac698713cbc27af9d5f"

    def setUp(self):
        capture = self.QDIR / "capture"
        if not capture.is_dir():
            capture = self.STAGE
        if not capture.is_dir():
            self.skipTest("Question 325 capture evidence unavailable")
        self.settings = yaml.safe_load((ROOT / "config.yaml").read_text())["collection"]["trial"]
        self.templates = load_templates()
        self.window = SimpleNamespace(width=859, height=844)
        images = ("after.png", "supplement-01.png", "supplement-02.png", "supplement-03.png")
        self.paths = [capture / name for name in images]
        self.raw = [read_json(p.with_name(f"{p.stem}-ocr.json")) for p in self.paths]

    def snapshot(self, path):
        frame = Frame(path, self.window, self.settings, self.templates)
        frame.bottom = frame.footer_top
        return frame

    def test_subpixel_bottom_clamp_and_odd_stack_stem_identity(self):
        frames = [self.snapshot(p) for p in self.paths]
        pairs = []
        for prev, after in zip(frames, frames[1:]):
            shift = scroll_displacement(prev, after)
            self.assertEqual(shift, 213)
            pairs.append({"shift_points": shift, "overlap": overlap_fraction(prev, after, shift)})
        reading = build_reading(self.paths, self.raw, 2, self.settings, self.templates, pairs)
        self.assertEqual(reading.stack.matches[-1]["shift_px"], 427)
        self.assertEqual(reading.stack.matches[-1]["method"], "corroborated_subpixel_ink")
        self.assertEqual(reading.stack.image.height % 2, 1)
        before, _, preflight = read_before(self.QDIR / "before", 2, self.settings, self.templates)
        reference = SimpleNamespace(case_key="case-22", case_name=before.detection.name)
        report = {"before": before.summary(), "scroll_pairs": pairs}
        region = verify_answered_explanation(before, reading, (325, 424), reference, 2, report,
                                             preflight_scrolled=preflight)
        self.assertEqual(reading.layout.answer, "B")
        self.assertEqual(region.box, (34, 1049, 926, 2334))

    def test_subpixel_fallback_rejects_reverse_and_wrong_offset(self):
        with self.assertRaisesRegex(LayoutError, "位移及重叠"):
            build_reading(self.paths[2:][::-1], self.raw[2:][::-1], 2, self.settings, self.templates,
                          [{"shift_points": 213, "overlap": overlap_fraction(self.snapshot(self.paths[2]),
                                                                               self.snapshot(self.paths[3]), 213)}])
        with self.assertRaisesRegex(LayoutError, "位移及重叠"):
            build_reading(self.paths[2:], self.raw[2:], 2, self.settings, self.templates,
                          [{"shift_points": 173, "overlap": 0.74}])


if __name__ == "__main__":
    unittest.main()
