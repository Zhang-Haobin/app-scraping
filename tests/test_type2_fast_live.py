from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import yaml

from archive_fixtures import read_archived_question
from src.app_scraping.case_navigation import Detection
from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_cases import Cases, CaseVersion
from src.app_scraping.pipeline_state import Pause, Scope, read_json
from src.app_scraping.practice_trial import Frame
from src.app_scraping.type2_live import Type2Live
from src.app_scraping.unified_live import Live, live_driver
from src.app_scraping.unified_pipeline import Screen, main


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "archive/analysis/substep6b-pilot/eaqe/pilot/type2"


class Type2FastDriverTests(unittest.TestCase):
    def setUp(self):
        self.scope = Scope("bank", "edition", "sequence")
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.driver = Type2Live(self.scope, {}, self.root, 1)
        scratch = self.root / "probe.png"
        scratch.write_bytes(b"first")
        self.driver.trial = Mock(scratch=scratch)
        self.driver.require_window = Mock()
        self.driver.request = object()
        self.green = Screen(self.scope, "type2", 1, 424, "stem-1", True, case_number="1")
        self.screen = Screen(self.scope, "type2", 1, 424, "stem-1", False, case_number="1")

    def test_fast_driver_is_explicit_type2_only(self):
        config = self.root / "config.yaml"
        config.write_text("{}")
        args = SimpleNamespace(data_root=self.root, config=config, run_id="run", start_at=1, mode="type2")
        self.assertIs(type(live_driver(args, self.scope)), Live)
        args.fast_type2 = True
        self.assertIs(type(live_driver(args, self.scope)), Type2Live)

    def test_unified_flag_reaches_pdf_navigation_on_a_cold_cache(self):
        config = self.root / "config.yaml"
        config.write_text("{}")
        screen = Screen(self.scope, "type2", 1, 424, "first", False, case_number="1")
        version = CaseVersion("a", "1", "capture", "ocr", "c", "o")
        work = self.root / "cold"

        def fake_session(_root, scope, mode, _run_id, driver, **_limits):
            self.assertEqual((scope, mode), (self.scope, "type2"))
            self.assertIs(type(driver), Type2Live)
            store = Mock()

            def resolve(_detection, navigate, *, reuse_capture_evidence):
                self.assertTrue(reuse_capture_evidence)
                self.assertEqual(navigate(work, None), work / "cache" / "case-1")
                return version

            def run(stop_at):
                self.assertEqual(stop_at, 100)
                driver.reading = Mock(detection=Detection("type2", number="1", name="案例一"))
                store.resolve.side_effect = resolve
                with patch.object(driver, "observe", return_value=screen):
                    self.assertEqual(driver.case_for(store, screen), version)
                return {"status": "completed"}

            return SimpleNamespace(run=run, close=Mock())

        base_args = ["unified_pipeline.py", "--data-root", str(self.root), "--bank-id", "bank", "--edition", "edition",
                     "--sequence-id", "sequence", "--mode", "type2", "live", "--config", str(config),
                     "--run-id", "pilot", "--start-at", "1", "--stop-at", "100", "--fast-type2"]
        for fast in (True, False):
            args = [*base_args, "--fast-case-scroll"] if fast else base_args
            with (self.subTest(fast=fast), patch("sys.argv", args),
                  patch("src.app_scraping.unified_pipeline.Session", side_effect=fake_session),
                  patch("src.app_scraping.unified_live.run_navigation", return_value={"status": "completed"}) as navigation,
                  redirect_stdout(StringIO())):
                self.assertEqual(main(), 0)
                navigation.assert_called_once_with({}, work / "cache", work / "navigation", fast_case_scroll=fast)

    def test_pdf_fast_flag_rejected_before_opening_type1_driver(self):
        args = ["unified_pipeline.py", "--bank-id", "bank", "--edition", "edition", "--sequence-id", "sequence",
                "--mode", "type1", "live", "--run-id", "pilot", "--start-at", "1", "--stop-at", "100",
                "--fast-case-scroll"]
        out = StringIO()
        with (patch("sys.argv", args), patch("src.app_scraping.unified_live.live_driver") as driver, redirect_stderr(out)):
            self.assertEqual(main(), 1)
        self.assertIn("requires explicit Type 2 mode", out.getvalue())
        driver.assert_not_called()

    def test_pending_frame_reused_and_aged_frame_refetched(self):
        frame = Mock()
        with (patch("src.app_scraping.type2_live.monotonic", return_value=1),
              patch.object(self.driver, "observe_frame", return_value=self.screen) as observe_frame):
            self.driver.pending = self.driver.frame_record(frame)
            self.assertEqual(self.driver.observe(), self.screen)
            self.driver.current, self.driver.must_read_top = self.screen, False
            self.assertEqual(self.driver.observe(), self.screen)
        observe_frame.assert_called_once_with(frame)
        self.driver.trial.frame.assert_not_called()
        self.driver.trial.frame.return_value = frame
        with (patch("src.app_scraping.type2_live.monotonic", return_value=2),
              patch.object(self.driver, "observe_frame", return_value=self.screen)):
            self.driver.observe()
        self.driver.trial.frame.assert_called_once()

    def test_final_scrolled_view_never_reuses_raw_ocr_from_previous_view(self):
        top, scrolled = (SimpleNamespace(original=Image.new("RGB", (16, 32), value)) for value in ("green", "white"))
        self.driver.current = self.green
        self.driver.raw = {"lines": []}
        self.driver.raw_view = top
        self.driver.viewport = self.driver.frame_record(top)
        with (patch.object(self.driver, "observe", return_value=self.green),
              patch.object(self.driver, "save_type2_capture", return_value=scrolled) as save):
            self.driver.capture(self.screen, self.root)
        self.assertIs(save.call_args.kwargs["first_ocr"], self.driver.raw)
        self.assertIs(self.driver.viewport.frame, scrolled)
        with (patch.object(self.driver, "observe", return_value=self.green),
              patch.object(self.driver, "save_type2_capture", return_value=scrolled) as save):
            self.driver.capture(self.screen, self.root)
        self.assertIsNone(save.call_args.kwargs["first_ocr"])

    def test_header_change_forces_reclassification_even_with_same_body_pixels(self):
        old, changed = (SimpleNamespace(original=Image.new("RGB", (16, 32), "white")) for _ in range(2))
        changed.original.putpixel((3, 2), (0, 0, 0))
        self.driver.viewport = self.driver.frame_record(old, before=-100)
        self.driver.must_read_top = False
        self.driver.trial.frame.return_value = changed

        def verify(_):
            self.assertTrue(self.driver.must_read_top)
            return self.screen

        with patch.object(self.driver, "observe_frame", side_effect=verify):
            self.driver.observe()

    def test_changed_view_or_foreground_cannot_trigger_an_input(self):
        old, changed = (SimpleNamespace(original=Image.new("RGB", (16, 32), value)) for value in ("white", "gray"))
        self.driver.viewport = self.driver.frame_record(old)
        self.driver.trial.frame.return_value = changed
        with patch.object(self.driver, "observe", return_value=self.screen):
            with self.assertRaisesRegex(Pause, "viewport changed"):
                self.driver.answer(self.screen)
        self.driver.trial.practice.click.assert_not_called()
        self.driver.current, self.driver.must_read_top = self.screen, False
        self.driver.require_window.side_effect = Pause("foreground changed")
        with self.assertRaisesRegex(Pause, "foreground changed"):
            self.driver.answer(self.screen)
        self.driver.trial.practice.click.assert_not_called()

    def test_case_binding_reuses_observation_only_without_pdf_navigation(self):
        self.driver.must_read_top = False
        self.driver.reading = Mock(detection=Detection("type2", number="1", name="案例一"))
        store = Mock()
        store.resolve.return_value = CaseVersion("a", "1", "capture", "ocr", "c", "o")
        with patch.object(self.driver, "observe", return_value=self.screen):
            self.driver.case_for(store, self.screen)
            self.assertFalse(self.driver.must_read_top)
        self.assertTrue(store.resolve.call_args.kwargs["reuse_capture_evidence"])
        second_case = Screen(self.scope, "type2", 1, 424, "stem-1", False, case_number="2")
        with patch.object(self.driver, "observe", return_value=second_case):
            with self.assertRaisesRegex(Pause, "requires the verified"):
                self.driver.case_for(store, self.screen)
        store.resolve.assert_called_once()

    def test_same_case_number_with_changed_title_cannot_be_answered(self):
        self.driver.bound_case = (self.screen.uid, Detection("type2", number="1", name="原案例",
                                                            card_title="原案例"))
        self.driver.reading = Mock(detection=Detection("type2", number="1", name="其他案例",
                                                       card_title="其他資料"))
        with patch.object(self.driver, "input_frame"):
            with self.assertRaisesRegex(Pause, "identity changed"):
                self.driver.answer(self.screen)
        self.driver.trial.practice.click.assert_not_called()

    def test_new_case_after_turn_requires_new_identity_from_the_settled_frame(self):
        body = np.zeros((4, 4), dtype=np.uint8)
        old = SimpleNamespace(original=Image.new("RGB", (16, 32), "white"))
        new = SimpleNamespace(original=Image.new("RGB", (16, 32), "gray"), body=lambda: body)
        second = Screen(self.scope, "type2", 2, 424, "stem-2", False, case_number="2")
        self.driver.initial = False
        self.driver.current, self.driver.last_body = self.green, body
        self.driver.viewport = self.driver.frame_record(old)
        self.driver.pending = self.driver.frame_record(new)
        evidence = Mock(detection=Detection("type2", number="2", name="新案例", card_title="新案例"))
        with patch.object(self.driver, "capture_top", return_value=(second, evidence, {})) as classify:
            observed = self.driver.observe()
        classify.assert_called_once_with(new)
        self.green.verify_next(observed)
        self.assertEqual(self.driver.reading.detection.case_key, "case-2")
        self.driver.trial.frame.assert_not_called()

    @unittest.skipUnless(PILOT.exists(), "Type 2 pilot evidence unavailable")
    def test_real_window_records_both_local_identity_reads_and_falls_back_on_disagreement(self):
        capture = next(PILOT.glob("questions/*/before/reading.json")).parent
        config = yaml.safe_load((ROOT / "config.yaml").read_text())
        with Image.open(capture / "window.png") as image:
            window = SimpleNamespace(width=image.width // 2, height=image.height // 2)
        copyfile(capture / "window.png", self.driver.trial.scratch)
        self.driver.scale = 2
        self.driver.trial.settings = config["collection"]["trial"]
        self.driver.trial.templates = load_templates()
        frame = Frame(self.driver.trial.scratch, window, self.driver.trial.settings, self.driver.trial.templates)
        stored = read_json(capture / "ocr.json")
        x, y = (frame.left - 8) * 2, frame.top * 2

        def local(image, *_):
            selected = []
            for line in stored["lines"]:
                left, top, w, h = line["bbox_px"]
                if x <= left + w / 2 < x + image.width and y <= top + h / 2 < y + image.height:
                    selected.append({**line, "bbox_px": [left - x, top - y, w, h]})
            return {"text": "", "size_px": list(image.size), "lines": selected}

        with (patch.object(self.driver, "practice_layout", return_value="type2"),
              patch("src.app_scraping.type2_live.recognize_pixels", side_effect=local),
              patch("src.app_scraping.type2_live.secondary_identity", side_effect=[{"matches": True}, {"matches": False}]) as check,
              patch.object(Live, "capture_top", return_value=(self.screen, Mock(), {})) as fallback):
            observed, _, raw = self.driver.capture_top(frame)
            self.assertEqual(observed.number, read_json(capture / "reading.json")["question_number"])
            self.assertIn("source_region_window_px", raw)
            self.driver.capture_top(frame)
        self.assertEqual(check.call_count, 2)
        fallback.assert_called_once_with(frame)

    @unittest.skipUnless(PILOT.exists(), "Type 2 pilot evidence unavailable")
    def test_warm_caches_revalidate_identity_and_reject_changed_bytes(self):
        stage = sorted(PILOT.glob("questions/*/result/question.json"), key=lambda p: read_json(p)["number"])[0]
        entry = read_archived_question(stage)
        capture = Path(entry["case"]["capture_dir"])
        ocr = Path(entry["case"]["ocr_dir"])
        uid = entry["case"]["uid"]
        root = PILOT / "cases" / uid
        before = read_json(stage.parent.parent / "before" / "reading.json")
        detected = Detection("type2", number=entry["case"]["number"], name=before["case_name"],
                             card_title=before["pdf_card_title"])
        ledger = SimpleNamespace(kind="type2", root=self.root, scope=Scope("eaqe", "pilot", "type2-main"))
        self.assertEqual(ledger.scope.case_uid(detected.number), uid)
        copied = self.root / "cases" / uid
        copytree(root, copied, ignore=lambda *_: {"work"})
        store = Cases(ledger, recognize=Mock(side_effect=Pause("OCR needs repair")))
        navigate = Mock(side_effect=Pause("capture needs repair"))
        key = {"reuse_capture_evidence": True}
        self.assertEqual(store.resolve(detected, navigate, **key).capture, capture.name)
        # Even after a hit, a same-number identity conflict must stop.
        other = Detection("type2", number=detected.number, name="完全不同的個案", card_title="其他資料")
        with self.assertRaisesRegex(Pause, "identity conflict"):
            store.resolve(other, navigate, **key)
        relative = ocr.relative_to(root)
        (copied / relative / "ocr.md").write_text("changed")
        with self.assertRaisesRegex(Pause, "OCR needs repair"):
            store.resolve(detected, navigate, **key)
        (copied / capture.relative_to(root) / "pages/page-001/page.png").write_bytes(b"changed")
        with self.assertRaisesRegex(Pause, "capture needs repair"):
            store.resolve(detected, navigate, **key)


if __name__ == "__main__":
    unittest.main()
