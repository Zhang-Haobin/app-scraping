from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.app_scraping.case_navigation import Detection, VerifiedCache, close_and_verify, page_hashes
from src.app_scraping.case_reader import CaseCapture, Paper, complete_paper_boxes, page_digest, paper_positions
from src.app_scraping.case_scroll import (Navigator, NoScrollProgress, PdfTiming, Profile, View, measure_shift,
                                         navigate, needs_portrait_capture, plan_viewport_move)
from src.app_scraping.estate_scraper import Window
from src.app_scraping.pipeline_state import Ledger, Pause, Scope, read_json
from src.app_scraping.pipeline_cases import Cases
from src.app_scraping.reference_layout import VIEWER_TOP as REFERENCE_VIEWER_TOP


ARCHIVE = Path("archive/analysis/case-reader-substep3/terminal-runs/20261222T061808.384690Z")
SUBSTEP2 = Path("archive/analysis/case-reader-substep2/live-full")
D2 = Path("archive/analysis/type2-stability-100/run-20261223T020440Z-szdPR5")


class EffectiveViewportTests(unittest.TestCase):
    def setUp(self):
        self.view = View(np.zeros((1000, 800), dtype=np.uint8), 120, 2, footer=100)

    def test_visible_height_matches_overlap_and_caps_fallback(self):
        self.assertEqual(self.view.visible_height, len(self.view.content()))
        self.assertEqual(plan_viewport_move(self.view, [], (2, -80, 280), 0, 3), (226, False, 3))
        self.assertEqual(plan_viewport_move(self.view, [], (3, 271, 850), 0, 1), (-226, False, 2))

    def test_near_bottom_shortens_forward_move_in_physical_pixels(self):
        partly_visible = Paper((80, 228, 720, self.view.bottom), True, False)
        self.assertEqual(plan_viewport_move(self.view, [partly_visible], (2, -300, 191), 0, 3), (88, True, 3))

    def test_backward_landing_uses_effective_bottom(self):
        partly_visible = Paper((80, self.view.top, 720, 797), False, True)
        self.assertEqual(plan_viewport_move(self.view, [partly_visible], (3, 825, 1700), 0, 1), (-83, True, 2))

    def test_tight_viewport_can_correct_without_losing_the_visible_edge(self):
        partly_visible = Paper((80, self.view.top + 23, 720, self.view.bottom), True, False)
        result = plan_viewport_move(self.view, [partly_visible], None, 0, 1)
        self.assertEqual(result, (6, True, 1))

    def test_visible_page_without_verified_footer_does_not_advance(self):
        full = Paper((80, 240, 720, 837), True, True)
        with self.assertRaisesRegex(RuntimeError, "双语页码"):
            plan_viewport_move(self.view, [full], (1, -530, 212), 0, 2)

    def test_sheet_too_tall_or_no_safe_room_stops(self):
        spans_view = Paper((80, self.view.top, 720, self.view.bottom), False, False)
        too_near = Paper((80, self.view.top + 8, 720, self.view.bottom), True, False)
        with self.assertRaisesRegex(RuntimeError, "上下边界"):
            plan_viewport_move(self.view, [spans_view], None, 0, 1)
        with self.assertRaisesRegex(RuntimeError, "有效阅读区边界"):
            plan_viewport_move(self.view, [too_near], None, 0, 1)

    def test_needs_portrait_capture_distinguishes_portrait_and_landscape(self):
        # Landscape whole page stays on fast whole-page loop.
        whole = Paper((80, 180, 720, 820), True, True)
        self.assertFalse(needs_portrait_capture(self.view, [whole]))
        # Landscape clipped page with ample space above stays on whole-page loop.
        lower_clipped = Paper((80, 380, 720, self.view.bottom), True, False)
        self.assertFalse(needs_portrait_capture(self.view, [lower_clipped]))
        # Sheet starting near top and still clipped past effective bottom switches to portrait stitching.
        tall_clipped = Paper((80, self.view.top + 23, 720, self.view.bottom), True, False)
        self.assertTrue(needs_portrait_capture(self.view, [tall_clipped]))
        # Empty detections stay on whole-page loop.
        self.assertFalse(needs_portrait_capture(self.view, []))

    def test_type2a_navigation_captures_portrait_pages_using_effective_viewport(self):
        width, height, top_bar, visible, footer = 420, 600, 168, 420, 98
        left, gap = 50, 20
        rng = np.random.default_rng(325)
        document = np.full((2 * height + 3 * gap, width + 2 * left), 230, dtype=np.uint8)
        pages = []
        for number in (1, 2):
            top = gap + (number - 1) * (height + gap)
            page = document[top:top + height, left:left + width]
            page[:] = 255
            for y in range(15, height - 15, 13):
                for x in rng.integers(24, width - 30, size=15):
                    page[y:y + 5, x:x + 8] = rng.integers(10, 130)
            page[-20:-15, 12:20] = number * 40
            pages.append(page.copy())

        class ReplayReader:
            def __init__(self, _config, viewer_top, source):
                self.source, self.top, self.footer, self.position = source, viewer_top, footer, 0

            def send(self, method, units):
                if method != "drag":
                    raise AssertionError(method)
                self.position = min(self.position + round(units * 120 / 140), len(document) - visible)

            def stable(self, _previous=None):
                gray = np.full((self.top + visible + self.footer, document.shape[1]), 230, dtype=np.uint8)
                gray[self.top:self.top + visible] = document[self.position:self.position + visible]
                Image.fromarray(gray).save(self.source)
                return View(gray, self.top, 1, footer=self.footer)

        def replay_footer(page, _request):
            self.assertEqual(page.size, (width, height))
            number = page.getpixel((12, height - 20)) // 40
            text = f"EAQE1152337496 第 {number} 頁，共 2 頁 PAGE {number} OF 2"
            return {"reading": {"text": text, "lines": [{"text": text, "confidence": 1.0}]}}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detected = Detection("type2", number="22", name="海庭軒的獨家放盤與雙邊代理",
                                 card_title="海庭軒的獨家放盤與雙邊代理")
            capture = VerifiedCache(root, detected)

            def authorize_first(_image, page, _request):
                self.assertEqual(page.number, 1)
                capture.authorize({"status": "verified", "case_key": detected.case_key, "number": "22",
                                   "name": detected.name, "card_title": detected.card_title,
                                   "document_numbers": ["EAQE1152337496"],
                                   "pdf_title_matches": [detected.name]}, root / "quarantine")

            with (patch("src.app_scraping.case_scroll.LiveReader", ReplayReader),
                  patch("src.app_scraping.case_scroll.make_request", return_value=None),
                  patch("src.app_scraping.case_reader.inspect_footer", side_effect=replay_footer)):
                navigate(capture, {}, top_bar, paper_positions,
                         first_check=authorize_first, fast_case_scroll=True)
            self.assertEqual(capture.missing, [])
            run, = (root / "navigation").glob("*/navigation.json")
            report = read_json(run)
            self.assertEqual((report["status"], report["saved_order"]), ("captured", [1, 2]))
            for number, expected in enumerate(pages, 1):
                path = root / "pages" / f"page-{number:03d}" / "page.png"
                with Image.open(path) as saved:
                    np.testing.assert_array_equal(np.asarray(saved), expected)

    def test_real_case22_frames_select_portrait_capture(self):
        diag = Path("data/production/eaqe/production/type2/cases/"
                    "case-a94a382cd7f49df2134d917fc050cc427308925d8ea9cda29065962dc2c02fb0/"
                    "work/a8a5e4e541514371ac8603036c1cde42/cache/case-22/navigation/20261223T093902.976320Z")
        if not diag.is_dir():
            self.skipTest("Case 22 diagnostic screenshots unavailable")
        for name in ("before.png", "view.png"):
            with Image.open(diag / name) as image:
                view = View(np.asarray(image.convert("L")), 336, 2.0, footer=98)
            papers = paper_positions(view.gray, view.top, view.scale, viewport_bottom=view.bottom)
            self.assertTrue(needs_portrait_capture(view, papers), name)

    def test_reference_navigation_captures_two_portrait_pages_through_production_entry(self):
        width, height, visible = 420, 600, 420
        left, gap = 50, 28
        rng = np.random.default_rng(311)
        document = np.full((2 * height + 3 * gap, width + 2 * left), 230, dtype=np.uint8)
        pages = []
        for number in (1, 2):
            top = gap + (number - 1) * (height + gap)
            page = document[top:top + height, left:left + width]
            page[:] = 255
            for y in range(15, height - 15, 13):
                for x in rng.integers(24, width - 30, size=15):
                    page[y:y + 5, x:x + 8] = rng.integers(10, 130)
            page[-20:-15, 12:20] = number * 40
            pages.append(page.copy())

        class ReplayReader:
            def __init__(self, _config, viewer_top, source):
                self.source, self.top, self.position = source, viewer_top, 0

            def send(self, method, units):
                if method != "drag":
                    raise AssertionError(method)
                self.position = min(self.position + round(units * 120 / 140), len(document) - visible)

            def stable(self, _previous=None):
                gray = np.full((self.top + visible, document.shape[1]), 230, dtype=np.uint8)
                gray[self.top:] = document[self.position:self.position + visible]
                Image.fromarray(gray).save(self.source)
                return View(gray, self.top, 1)

        def replay_footer(page, _request):
            self.assertEqual(page.size, (width, height))
            number = page.getpixel((12, height - 20)) // 40
            text = f"EAQE1540846237 第 {number} 頁，共 2 頁 PAGE {number} OF 2"
            return {"reading": {"text": text, "lines": [{"text": text, "confidence": 1.0}]}}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detected = Detection("type2", number="21", name="案例 21", card_title="案例 21")
            capture = VerifiedCache(root, detected)

            def authorize_first(_image, page, _request):
                self.assertEqual(page.number, 1)
                capture.authorize({"status": "verified", "case_key": detected.case_key, "number": "21",
                                   "name": detected.name, "card_title": detected.card_title,
                                   "source": "reference_pdf", "reference_control": "EAQE1540846237",
                                   "background_agreement": 1.0}, root / "quarantine")

            detect_paper = Mock(wraps=paper_positions)
            first_check = Mock(side_effect=authorize_first)
            with (patch("src.app_scraping.case_scroll.LiveReader", ReplayReader),
                  patch("src.app_scraping.case_scroll.make_request", return_value=None),
                  patch("src.app_scraping.case_reader.inspect_footer", side_effect=replay_footer) as footer):
                navigate(capture, {}, REFERENCE_VIEWER_TOP, detect_paper,
                         first_check=first_check, fast_case_scroll=True)
            first_check.assert_called_once()
            self.assertEqual(footer.call_count, 2)
            self.assertGreater(detect_paper.call_count, 2)
            self.assertEqual(detect_paper.call_args_list[0].kwargs, {"viewport_bottom": REFERENCE_VIEWER_TOP + visible})
            self.assertEqual(capture.missing, [])
            run, = (root / "navigation").glob("*/navigation.json")
            report = read_json(run)
            self.assertEqual((report["status"], report["saved_order"]), ("captured", [1, 2]))
            self.assertTrue(report["moves"])
            self.assertTrue(all(row["verified_shift_px"] > 0 for row in report["moves"]))
            for number, expected in enumerate(pages, 1):
                path = root / "pages" / f"page-{number:03d}" / "page.png"
                with Image.open(path) as saved:
                    np.testing.assert_array_equal(np.asarray(saved), expected)
                self.assertGreater(len(capture.pages[number]["native_source_frames"]), 1)

    @unittest.skipUnless(ARCHIVE.is_dir(), "historical Case 1 screenshots unavailable")
    def test_true_image_detects_clipped_next_paper_and_keeps_current_crop(self):
        directory = ARCHIVE / "cache/case-1/pages/page-002"
        saved = read_json(directory / "metadata.json")
        with Image.open(directory / "window.png") as window:
            gray = np.asarray(window.convert("L"))
            view = View(gray, 336, 2, 98)
            original = paper_positions(gray, view.top, view.scale)
            clipped = paper_positions(gray, view.top, view.scale, viewport_bottom=view.bottom)
            self.assertEqual(len(clipped), len(original) + 1)
            self.assertEqual(clipped[-1].box[3], view.bottom)
            self.assertTrue(clipped[-1].top_edge)
            self.assertFalse(clipped[-1].bottom_edge)
            boxes = complete_paper_boxes(clipped, gray.shape[0])
            self.assertEqual(boxes, [tuple(saved["paper_bbox_window_px"])])
            self.assertEqual(page_digest(window.crop(boxes[0])), saved["page_sha256"])

    @unittest.skipUnless(SUBSTEP2.is_dir(), "historical unoccluded PDF screenshots unavailable")
    def test_true_image_paper_crossing_effective_bottom_cannot_be_published(self):
        folder = SUBSTEP2 / "pages/page-002"
        with Image.open(folder / "window.png") as window, TemporaryDirectory() as tmp:
            view = View(np.asarray(window.convert("L")), 336, 2, 98)
            papers = paper_positions(view.gray, view.top, view.scale, viewport_bottom=view.bottom)
            self.assertTrue(any(p.top_edge and not p.bottom_edge for p in papers))
            legacy = complete_paper_boxes(paper_positions(view.gray, view.top, view.scale), window.height)
            self.assertEqual(legacy, [tuple(read_json(folder / "metadata.json")["paper_bbox_window_px"])])
            capture = CaseCapture(Path(tmp), "test case", 6)
            with patch("src.app_scraping.case_reader.inspect_footer") as footer:
                self.assertEqual(list(capture.identify(window, view.gray, view.top, view.scale, None, papers=papers)), [])
            footer.assert_not_called()

    @unittest.skipUnless(ARCHIVE.is_dir(), "true scroll pair unavailable")
    def test_adaptive_view_retains_real_signed_overlap_verification(self):
        directory = ARCHIVE / "repair-cache/case-1/navigation/20261222T062015.376828Z"
        with Image.open(directory / "before.png") as before, Image.open(directory / "view.png") as after:
            first, second = (View(np.asarray(im.convert("L")), 336, 2, 98) for im in (before, after))
        self.assertEqual(measure_shift(first.content(), second.content()), 434)
        self.assertEqual(measure_shift(second.content(), first.content()), -434)

    @unittest.skipUnless(ARCHIVE.is_dir(), "historical return evidence unavailable")
    def test_fast_paper_detection_can_close_and_verify_archived_return(self):
        evidence = ARCHIVE / "A"
        before = read_json(evidence / "pre_open_snapshot.json")
        after = read_json(evidence / "post_close_snapshot.json")["question"]["ocr"]
        history = read_json(evidence / "return_validation.json")
        frames = iter([evidence / "pdf_before_close_1.png", evidence / "post_close.png"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with Image.open(evidence / "pre_open.png") as image:
                image.save(root / "pre_open.png")
            reader = SimpleNamespace(source=root / "probe.png", window=Window(**before["window"]),
                                     fast_case_scroll=True)

            def stable(previous=None):
                with Image.open(next(frames)) as image:
                    image.save(reader.source)
                    return View(np.asarray(image.convert("L")), 336, 2, 98)

            reader.stable = stable
            timing = PdfTiming()
            with (patch("src.app_scraping.case_navigation.ocr_region", return_value={}),
                  patch("src.app_scraping.case_navigation.viewer_close_button", return_value=history["observations"][0]["close_box"]),
                  patch("src.app_scraping.case_navigation.press_close") as press,
                  patch("src.app_scraping.case_navigation.recognize_image", return_value=after)):
                result = close_and_verify(reader, None, before, root, 130, 49, timing=timing)
            self.assertTrue(result["passed"])
            self.assertEqual(result["vertical_offset_px"], 0)
            self.assertEqual(timing.snapshot()["ocr_calls"], 2)
            self.assertEqual(timing.snapshot()["calls"]["return_identity_verification"], 1)
            press.assert_called_once()

    def test_rejected_shift_does_not_advance_anchor_and_metrics_are_kept(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "view.png"
            source.write_bytes(b"fixture")
            reader = SimpleNamespace(source=source, stable=Mock(return_value=self.view), send=Mock())
            nav = Navigator(SimpleNamespace(), Profile("drag", .85), root, fast_case_scroll=True, timing=PdfTiming())
            with patch("src.app_scraping.case_scroll.measure_shift", return_value=-20):
                with self.assertRaisesRegex(RuntimeError, "方向"):
                    nav.scroll(reader, self.view, 2, 24, True, root / "before.png")
            self.assertEqual(nav.position, 0)
            self.assertEqual(nav.moves[0]["status"], "failed")
            self.assertIn("stable_wait_seconds", nav.moves[0])
            self.assertIn("overlap_check_seconds", nav.moves[0])
            reader.send.assert_called_once()

    def test_zero_shift_retries_once_only_when_the_entire_view_is_unchanged(self):
        shifted = self.view.gray.copy()
        shifted[0, 0] ^= 255
        changed = View(shifted, self.view.top, self.view.scale, self.view.footer)
        for stationary, expected in ((self.view, 2), (changed, 1)):
            with self.subTest(attempts=expected), TemporaryDirectory() as tmp:
                nav = Navigator(SimpleNamespace(complete=False, missing=[2], expected_pages=2),
                                Profile("drag", .85), Path(tmp) / "navigation", fast_case_scroll=True)
                reader = SimpleNamespace(stable=Mock(return_value=self.view))

                def fail(*_args):
                    nav.moves.append({"requested_px": 24})
                    raise NoScrollProgress(stationary)

                with (patch("src.app_scraping.case_scroll.LiveReader", return_value=reader),
                      patch("src.app_scraping.case_scroll.plan_viewport_move", return_value=(24, False, 2)),
                      patch.object(nav, "inspect", return_value=None),
                      patch.object(nav, "scroll", side_effect=fail) as scroll):
                    with self.assertRaises(NoScrollProgress):
                        nav.run({}, 0, Mock(return_value=[]))
                self.assertEqual(scroll.call_count, expected)
                self.assertEqual(nav.status, "paused")

    @unittest.skipUnless(D2.is_dir(), "D2 PDF pause screenshots unavailable")
    def test_d2_stationary_end_accepts_only_the_whole_verified_final_page(self):
        source_cache = next(D2.glob("**/cache/case-1"))
        trial = next((source_cache / "navigation").glob("*/navigation.json"))
        log = read_json(trial)
        archived = read_json(source_cache / "manifest.json")
        identity = archived["identity"]
        detection = Detection("type2", number=identity["number"], name=identity["name"],
                              card_title=identity["card_title"])
        previous_path, source = (trial.parent / name for name in ("before.png", "view.png"))
        with Image.open(previous_path) as before, Image.open(source) as after:
            first, last = (View(np.asarray(image.convert("L")), 336, 2, 98) for image in (before, after))
        papers = paper_positions(first.gray, first.top, first.scale, viewport_bottom=first.bottom)
        last_move = log["moves"][-1]
        page_timings = log["page_timings"][-1]
        prior_position = sum(move["verified_shift_px"] for move in log["moves"][:page_timings["moves_through_this_page"]])
        position = sum(move["verified_shift_px"] for move in log["moves"])
        _, top, _, bottom = page_timings["box_window_px"]
        for text, complete in (("第 5 頁，共 6 頁 PAGE 5 OF 6", False), ("第 6 頁，共 6 頁 PAGE 6 OF 6", True)):
            with self.subTest(complete=complete), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cache = root / "case"
                copytree(source_cache, cache, ignore=lambda _path, names: {"navigation"} & set(names))
                session = VerifiedCache(cache, detection)
                session.authorize(identity, root / "quarantine")
                nav = Navigator(session, Profile("drag", .85), root, fast_case_scroll=True, timing=PdfTiming())
                nav.anchor = (5, top + prior_position, bottom + prior_position)
                nav.position = position
                reader = SimpleNamespace(source=source, stable=Mock(return_value=last), send=Mock())
                with self.assertRaises(NoScrollProgress) as stopped:
                    # Use the first frame as the pre-drag archive; no native input is sent.
                    nav.scroll(reader, first, 6, last_move["requested_px"], True, root / "before.png")
                self.assertEqual(nav.moves[-1]["verified_shift_px"], 0)
                footer = {"reading": {"text": text, "lines": [{"text": text, "confidence": 1.0}]}}
                with patch("src.app_scraping.case_reader.inspect_footer", return_value=footer):
                    self.assertEqual(nav.inspect_stationary_last(
                        source, first, stopped.exception.view, None, papers, paper_positions), complete)
                self.assertEqual(session.complete, complete)
                self.assertEqual(nav.position, position)
                reader.send.assert_called_once()
                for entry in archived["pages"]:
                    self.assertEqual(page_hashes(cache / entry["path"]), entry["files_sha256"])
                if complete:
                    self.assertEqual(nav.saved, [6])
                    self.assertEqual(nav.moves[-1]["status"], "stationary_last_page")
                    self.assertEqual(session.pages[6]["paper_bbox_window_px"], (168, 668, 1551, 1645))

    @unittest.skipUnless(D2.is_dir(), "D2 partial PDF cache unavailable")
    def test_unified_case_resolution_reuses_the_partial_workspace(self):
        original = next(D2.glob("**/cache/case-1"))
        manifest = read_json(original / "manifest.json")
        identity = manifest["identity"]
        detected = Detection("type2", number=identity["number"], name=identity["name"],
                             card_title=identity["card_title"])
        with TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp), Scope("bank", "test", "case"), "type2")
            self.addCleanup(ledger.close)
            work = ledger.root / "cases" / ledger.scope.case_uid(detected.number) / "work" / "kept"
            cache = work / "cache" / detected.case_key
            copytree(original, cache, ignore=lambda _path, names: {"navigation"} & set(names))
            store = Cases(ledger, recognize=Mock(side_effect=AssertionError("case OCR before completion")))

            def resume(directory, previous):
                self.assertEqual((directory, previous), (work, cache))
                self.assertEqual(VerifiedCache(previous, detected).missing, [6])
                raise Pause("resume point proved")

            with self.assertRaisesRegex(Pause, "resume point proved"):
                store.resolve(detected, resume, reuse_capture_evidence=True)
            self.assertEqual(list(work.parent.iterdir()), [work])
            self.assertEqual(read_json(cache / "manifest.json"), manifest)


if __name__ == "__main__":
    unittest.main()
