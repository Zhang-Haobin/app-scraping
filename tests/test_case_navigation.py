import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from src.app_scraping.atomic_files import atomic_json
from src.app_scraping.case_navigation import (Detection, NavigationError, VerifiedCache, close_and_verify, compare_snapshots,
                             detect_case, name_matches, option_ink_matches, snapshot, verify_identity,
                             verify_returned_question, wait_for_viewer)
from src.app_scraping.case_reader import VerifiedPage, page_digest
from src.app_scraping.case_scroll import Navigator, Profile, View
from src.app_scraping.estate_scraper import Window


NAME = "長橋物業公司查冊及業主資料個案"


def line(text, x, y, width=100, height=12):
    return {"text": text, "confidence": .9, "bbox_px": [x, y, width, height]}


def display(*, kind="type2", multiple=False, shift=(0, 0)):
    image = Image.new("RGB", (850, 780), "white")
    draw = ImageDraw.Draw(image)
    dx, dy = shift
    text = []

    def row(label, x, y, width=90):
        text.append(line(label, x + dx, y + dy, width))

    def card(top, bottom, color="#ffffff"):
        draw.rounded_rectangle((190 + dx, top + dy, 660 + dx, bottom + dy), 9,
                               fill=color, outline="#e4e4e4", width=2)

    row(f"個案題 › 74：{NAME}" if kind == "type2" else "業主責任", 195, 148, 310)
    if kind != "unknown":
        row("12 / 75", 600, 179, 52)
    opt = 240
    if kind == "type2":
        card(200, 280, "#ededed")
        row("長橋物業公司查冊", 240, 210)
        row("及業主資料個案", 240, 231)
        row("開啟個案 PDF", 240, 251)
        opt = 330
        if multiple:
            card(288, 344, "#ededed")
            row("開啟第二份 PDF", 240, 318)
            opt = 392
    row("下列何者正確？", 195, opt - 27)
    for i in range(5):
        top = opt + i * 54
        card(top, top + 45)
        row(f"選項 {i+1}", 235, top + 14)
    return image, {"size_px": list(image.size), "lines": text}


def candidate(number="74", name=NAME):
    return Detection("type2", number=number, name=name, card_title=name)


def pdf(*titles):
    return {"size_px": [800, 600], "lines": [line(value, 70, 10 + i * 18) for i, value in enumerate(titles)]}


class NavigationTests(unittest.TestCase):
    def test_type1(self):
        self.assertEqual(detect_case(*display(kind="type1"), 130, 1).kind, "type1")

    def test_type2_and_breadcrumb_counter(self):
        result = detect_case(*display(), 130, 1)
        self.assertEqual((result.kind, result.current, result.total, result.case_key), ("type2", 12, 75, "case-74"))
        self.assertTrue(name_matches(result.card_title, NAME))

    def test_unknown_without_counter(self):
        self.assertEqual(detect_case(*display(kind="unknown"), 130, 1).kind, "unknown")

    def test_dynamic_multiline_card_location(self):
        first = detect_case(*display(), 130, 1)
        second = detect_case(*display(shift=(22, 29)), 130, 1)
        self.assertEqual(second.card_box, tuple(value + (22 if index % 2 == 0 else 29)
                                                for index, value in enumerate(first.card_box)))

    def test_multiple_document_entries(self):
        result = detect_case(*display(multiple=True), 130, 1)
        self.assertEqual((result.kind, result.reason), ("unknown", "multiple_pdf_entries"))

    def test_explicit_case_id_conflict(self):
        self.assertEqual(verify_identity(candidate(), pdf(NAME, "CASE NO 75"))["status"], "rejected")
        self.assertEqual(verify_identity(candidate(), pdf(NAME, "PRINT CONTROL: ABC-C075-LR"))["status"], "rejected")
        self.assertEqual(verify_identity(candidate(), pdf(NAME, "PRINT CONTROL: ABC-C074-LR"))["status"], "verified")

    def test_identical_case_titles_distinguished_by_id(self):
        self.assertNotEqual(candidate().case_key, candidate("75").case_key)

    def test_title_punctuation_and_literal_truncation(self):
        self.assertTrue(name_matches(NAME, "長橋物業公司查冊及業主…"))
        self.assertTrue(name_matches(NAME, "長橋物業公司查冊、及業主資料個案"))
        self.assertFalse(name_matches(NAME, "長樵物業公司查冊及業主資料個案"))

    def test_generic_title_without_link_is_rejected(self):
        self.assertEqual(verify_identity(candidate(), pdf("物業查冊文件套裝"), pdf(NAME))["status"], "rejected")
        self.assertEqual(verify_identity(candidate(), pdf("物業查冊文件套裝", "PRINT CONTROL: ABC-C074-LR"),
                                         pdf("另一資料"))["status"], "rejected")
        self.assertEqual(verify_identity(candidate(), pdf("物業查冊文件套裝", "PRINT CONTROL: ABC-C074-LR"),
                                         pdf(NAME))["status"], "verified")

    def make_cache(self, root, pages=2, *, repeated_content=False):
        detection = candidate()
        cache = VerifiedCache(root, detection)
        cache.authorize(verify_identity(detection, pdf(NAME, "PRINT CONTROL: ABC-C074-LR")), root / "quarantine")
        for number in range(1, pages + 1):
            image = Image.new("RGB", (90, 120), "white" if number == 1 or repeated_content else "#fffffe")
            raw = root / "source.png"
            image.save(raw)
            footer = {"reading": pdf(f"第{number}頁，共{pages}頁 PAGE {number} OF {pages}")}
            cache.publish(raw, image.size, image, number, pages, (0, 0, 90, 120), page_digest(image), footer)
            cache.confirm_total(pages)
        cache.update_manifest()
        return detection

    def test_cache_hit_requires_intact_files_and_does_not_rewrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detection = self.make_cache(root)
            manifest = root / "manifest.json"
            original = manifest.stat().st_mtime_ns
            self.assertTrue(VerifiedCache(root, detection).is_case_complete())
            self.assertEqual(manifest.stat().st_mtime_ns, original)

    def test_missing_and_hash_mismatch_are_detected(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), TemporaryDirectory() as tmp:
                root = Path(tmp)
                detection = self.make_cache(root)
                target = root / "pages/page-002/window.png"
                if corrupt:
                    with target.open("ab") as file:
                        file.write(b"not the cached bytes")
                else:
                    target.unlink()
                cache = VerifiedCache(root, detection)
                self.assertFalse(cache.is_case_complete())
                self.assertEqual(cache.missing, [2])
                self.assertEqual(list(cache.pages), [1])

    def test_duplicate_manifest_entry_and_duplicate_image_pause(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detection = self.make_cache(root)
            path = root / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["pages"].append(manifest["pages"][0])
            atomic_json(path, manifest)
            with self.assertRaisesRegex(NavigationError, "冲突"):
                VerifiedCache(root, detection)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detection = self.make_cache(root, repeated_content=True)
            with self.assertRaisesRegex(NavigationError, "重复"):
                VerifiedCache(root, detection)

    def test_historical_capture_has_no_verified_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detection = self.make_cache(root)
            path = root / "manifest.json"
            manifest = json.loads(path.read_text())
            del manifest["identity"]
            atomic_json(path, manifest)
            self.assertFalse(VerifiedCache(root, detection).is_case_complete())

    def test_cache_conflict_never_overwrites(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_cache(root)
            path = root / "manifest.json"
            original = path.read_bytes()
            with self.assertRaisesRegex(NavigationError, "身份冲突"):
                VerifiedCache(root, candidate("75"))
            self.assertEqual(path.read_bytes(), original)

    def test_first_page_gate_refuses_to_save_from_later_page(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "frame.png"
            Image.new("RGB", (90, 120), "white").save(source)
            old = VerifiedPage(3, 8, (0, 40, 90, 120), "third", {})
            first = VerifiedPage(1, 8, (0, 40, 90, 120), "first", {})
            events = []
            session = SimpleNamespace(expected_pages=8, complete=False, missing=[4], identify=lambda *args: [old],
                                      accept=lambda *args: self.fail("identity has not passed"))
            nav = Navigator(session, Profile("drag", 1), Path(tmp))
            view = View(np.zeros((120, 90), dtype=np.uint8), 20, 1)
            gate = lambda image, page, req: events.append(page.number)
            self.assertIs(nav.inspect(source, view, None, gate), gate)
            self.assertEqual(nav.anchor[0], 3)
            session.identify = lambda *args: [first]
            self.assertIsNone(nav.inspect(source, view, None, gate))
            self.assertEqual(events, [1])

    def test_return_to_same_question_with_ocr_variation(self):
        prior = {"question": {"current": 12, "total": 75, "number": "74", "name": NAME, "stem_lines": ["題目"]},
                 "stem_fingerprint": "ink", "answered": False, "options": [{"green": False}]}
        updated = {**prior, "question": {**prior["question"], "stem_lines": ["題日"]}}
        result = compare_snapshots(prior, updated)
        self.assertTrue(result["passed"])
        self.assertFalse(result["stem_text_equal"])

    def test_return_to_wrong_question_or_selection(self):
        base = {"question": {"current": 12, "total": 75, "number": "74", "name": NAME, "stem_lines": ["題目"]},
                "stem_fingerprint": "ink", "answered": False, "options": [{"green": False}]}
        moved = {**base, "question": {**base["question"], "current": 13}}
        answered = {**base, "answered": True, "options": [{"green": True}]}
        self.assertFalse(compare_snapshots(base, moved)["passed"])
        self.assertFalse(compare_snapshots(base, answered)["passed"])

    def test_return_does_not_require_pdf_link_ocr_and_allows_vertical_alignment(self):
        original, ocr = display()
        window = Window(1, 0, 0, 850, 780)
        before = snapshot(original, detect_case(original, ocr, 130, 1), window, 1)
        current, after_ocr = display(shift=(0, 23))
        after_ocr["lines"] = [reading for reading in after_ocr["lines"] if "PDF" not in reading["text"]]
        self.assertEqual(detect_case(current, after_ocr, 130, 1).kind, "unknown")
        view = View(np.asarray(current.convert("L")), 168, 1)
        _, result = verify_returned_question(current, after_ocr, view, before, original, window, 130)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["vertical_offset_px"], 23)
        counter = next(reading for reading in after_ocr["lines"] if reading["text"] == "12 / 75")
        counter["text"] = "13 / 75"
        _, result = verify_returned_question(current, after_ocr, view, before, original, window, 130)
        self.assertEqual(result["failures"], ["current"])

    def test_open_pdf_frame_is_not_a_returned_question(self):
        original, ocr = display()
        window = Window(1, 0, 0, 850, 780)
        before = snapshot(original, detect_case(original, ocr, 130, 1), window, 1)
        still_open = Image.new("RGB", original.size, "#ededed")
        ImageDraw.Draw(still_open).rectangle((90, 200, 760, 689), fill="white")
        view = View(np.asarray(still_open.convert("L")), 168, 1)
        _, result = verify_returned_question(still_open, ocr, view, before, original, window, 130)
        self.assertEqual(result["failures"], ["pdf_viewer_still_open"])

    def test_unresponsive_close_is_retried_at_most_twice(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            original, ocr = display()
            window = Window(1, 0, 0, 850, 780)
            before = snapshot(original, detect_case(original, ocr, 130, 1), window, 1)
            original.save(root / "pre_open.png")
            source = root / "live.png"
            raw = Image.new("RGB", original.size, "#ededed")
            ImageDraw.Draw(raw).rectangle((90, 200, 760, 689), fill="white")
            raw.save(source)
            view = View(np.asarray(raw.convert("L")), 168, 1)
            reader = SimpleNamespace(source=source, stable=lambda previous=None: view, window=window)
            with patch("src.app_scraping.case_navigation.ocr_region", return_value=pdf(NAME)), patch(
                "src.app_scraping.case_navigation.viewer_close_button", return_value=(800, 130, 820, 150)
            ), patch("src.app_scraping.case_navigation.press_close") as pressed:
                with self.assertRaisesRegex(NavigationError, "pdf_viewer_still_open"):
                    close_and_verify(reader, None, before, root, 130)
            self.assertEqual(pressed.call_count, 2)
            evidence = json.loads((root / "return_validation.json").read_text())
            self.assertEqual(evidence["close_attempts"], 2)
            self.assertFalse(evidence["passed"])

    def test_close_reacquires_then_verifies_stable_question(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            original, ocr = display()
            window = Window(1, 0, 0, 850, 780)
            before = snapshot(original, detect_case(original, ocr, 130, 1), window, 1)
            original.save(root / "pre_open.png")
            source = root / "live.png"
            raw = Image.new("RGB", original.size, "#ededed")
            ImageDraw.Draw(raw).rectangle((90, 200, 760, 689), fill="white")
            frames = iter([raw, raw, original])

            def stable(previous=None):
                frame = next(frames)
                frame.save(source)
                return View(np.asarray(frame.convert("L")), 168, 1)

            reader = SimpleNamespace(source=source, stable=stable, window=window)
            with patch("src.app_scraping.case_navigation.ocr_region", return_value=pdf(NAME)), patch(
                "src.app_scraping.case_navigation.viewer_close_button", return_value=(800, 130, 820, 150)
            ), patch("src.app_scraping.case_navigation.press_close") as pressed, patch("src.app_scraping.case_navigation.recognize_image", return_value=ocr):
                result = close_and_verify(reader, None, before, root, 130)
            self.assertEqual(pressed.call_count, 2)
            self.assertTrue(result["passed"])

    def test_hover_tint_on_option_is_tolerated_but_text_change_fails(self):
        original, ocr = display()
        window = Window(1, 0, 0, 850, 780)
        det = detect_case(original, ocr, 130, 1)
        before = snapshot(original, det, window, 1)
        hovered = original.copy()
        opt_c = det.option_boxes[2]
        pixels = np.asarray(hovered.crop(opt_c)).copy()
        # Simulate light-gray mouse hover tint (#ffffff -> #f5f5f5)
        pixels[pixels >= 250] = 245
        hovered.paste(Image.fromarray(pixels), opt_c[:2])
        view = View(np.asarray(hovered.convert("L")), 168, 1)
        _, result = verify_returned_question(hovered, ocr, view, before, original, window, 130)
        self.assertTrue(result["passed"], result)
        # Mutate option C ink substantially -> must still fail
        changed = hovered.copy()
        ImageDraw.Draw(changed).rectangle((opt_c[0] + 60, opt_c[1] + 10, opt_c[0] + 130, opt_c[1] + 24), fill="black")
        self.assertFalse(option_ink_matches(original, opt_c, changed, opt_c, 1))
        view_changed = View(np.asarray(changed.convert("L")), 168, 1)
        _, result_changed = verify_returned_question(changed, ocr, view_changed, before, original, window, 130)
        self.assertEqual(result_changed["failures"], ["answer_or_option_state"])

    def test_wait_for_viewer_reports_zoomed_pdf_without_gutters(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "live.png"
            raw = Image.new("RGB", (850, 780), "white")
            raw.save(source)
            view = View(np.asarray(raw.convert("L")), 168, 1)
            reader = SimpleNamespace(source=source, stable=lambda previous=None: view)
            with patch("src.app_scraping.case_navigation.paper_positions", return_value=[]), patch(
                "src.app_scraping.case_navigation.ocr_region", return_value=pdf(NAME)
            ), patch("src.app_scraping.case_navigation.viewer_close_button", return_value=(800, 130, 820, 150)), patch(
                "src.app_scraping.case_navigation.time.monotonic", side_effect=[0.0, 0.1, 8.0]
            ):
                with self.assertRaisesRegex(NavigationError, "缩放"):
                    wait_for_viewer(reader, None, view, candidate())

    def test_real_question_2_with_footer_next_button_detects_five_options(self):
        evidence = Path("archive/analysis/case-reader-substep3/terminal-runs/20261222T061152.597006Z/A")
        image = Image.open(evidence / "failure_window.png")
        ocr = json.loads((evidence / "pre_open_snapshot.json").read_text(encoding="utf-8"))["question"]["ocr"]
        # Both with explicit footer exclusion AND without (column alignment alone excludes the footer bar).
        for bottom in (image.height - 49 * 2, None):
            with self.subTest(content_bottom=bottom):
                det = detect_case(image, ocr, 130 * 2, 2, content_bottom=bottom)
                self.assertEqual((det.kind, det.current, det.total, det.case_key), ("type2", 2, 424, "case-1"))
                self.assertEqual(len(det.option_boxes), 5)
                self.assertTrue(det.options_fully_visible)
                self.assertEqual(det.card_box, (422, 409, 1297, 516))
                self.assertTrue(all(box[3] < 1600 for box in det.option_boxes))

    def test_long_case_question_with_partial_visible_options_supports_return_check(self):
        image = Image.new("RGB", (850, 620), "white")
        draw = ImageDraw.Draw(image)
        text = [
            line(f"個案題 › 74：{NAME}", 195, 148, 310),
            line("12 / 75", 600, 179, 52),
            line("長橋物業公司查冊及業主資料個案", 240, 215),
            line("開啟個案 PDF", 240, 245),
            line("長題干第一行……", 195, 310),
            line("長題干第二行……", 195, 380),
        ]
        draw.rounded_rectangle((190, 200, 660, 275), 9, fill="#ededed", outline="#e4e4e4", width=2)
        for i in range(2):
            top = 450 + i * 54
            draw.rounded_rectangle((190, top, 660, top + 45), 9, fill="#ffffff", outline="#e4e4e4", width=2)
            text.append(line(f"選項 {i+1}", 235, top + 14))
        ocr = {"size_px": list(image.size), "lines": text}
        det = detect_case(image, ocr, 130, 1, content_bottom=571)
        self.assertEqual(det.kind, "type2")
        self.assertEqual(len(det.option_boxes), 2)
        self.assertFalse(det.options_fully_visible)
        window = Window(1, 0, 0, 850, 620)
        before = snapshot(image, det, window, 1)
        view = View(np.asarray(image.convert("L")), 168, 1)
        _, result = verify_returned_question(image, ocr, view, before, image, window, 130, content_bottom=571)
        self.assertTrue(result["passed"], result)
        wrong_ocr = {"size_px": list(image.size),
                     "lines": [{**item, "text": "13 / 75"} if item["text"] == "12 / 75" else item for item in text]}
        _, wrong_result = verify_returned_question(image, wrong_ocr, view, before, image, window, 130, content_bottom=571)
        self.assertEqual(wrong_result["failures"], ["current"])


if __name__ == "__main__":
    unittest.main()
