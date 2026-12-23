import copy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw
import yaml

from src.app_scraping.case_navigation import Detection
from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.type2_question import (SafetyPause, build_reading, completed_question, continue_questions, explanation_probe,
                            explanation_region, read_before, replay, require_question, resolve_case, review_notes,
                            verify_answered_question, verify_transition)


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "archive/analysis/case-reader-substep3/terminal-runs"
RUN = HISTORY / "20261222T061808.384690Z"
CACHE = RUN / "cache/case-1"
CASE_OCR = ROOT / "archive/analysis/case-ocr-substep4/case-1/ocr.json"
STAGE_B = ROOT / "archive/analysis/type2-question-substep5/stage-b/terminal-20261222T080742.500094Z"
FIXTURES = (
    (HISTORY / "20261222T061152.597006Z/A", "failure_window.png"),
    (RUN / "A", "pre_open.png"),
    (RUN / "B", "pre_open.png"),
)


class Type2QuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = yaml.safe_load((ROOT / "config.yaml").read_text())["collection"]["trial"]
        cls.templates = load_templates()
        cls.samples = [replay(folder / filename, folder / "pre_open_snapshot.json", 2, cls.settings, cls.templates)
                       for folder, filename in FIXTURES]
        cls.reference = resolve_case(CACHE, CASE_OCR, cls.samples[0][0].detection)

    def viewport(self, path, height, shift=0, *, hide_e=False):
        folder, filename = FIXTURES[1]
        raw = self.samples[1][1]
        band_top, footer = self.settings["header_height"] * 2, self.settings["footer_height"] * 2
        bottom = band_top + shift + height - band_top - footer
        with Image.open(folder / filename) as image:
            page = Image.new("RGB", (image.width, height), "white")
            page.paste(image.crop((0, 0, image.width, band_top)), (0, 0))
            page.paste(image.crop((0, band_top + shift, image.width, bottom)), (0, band_top))
            page.paste(image.crop((0, image.height - footer, image.width, image.height)), (0, height - footer))
            if hide_e:
                e = self.samples[1][0].detection.option_boxes[-1]
                left, top, right, end = (v + (380 if i % 2 == 0 else band_top) for i, v in enumerate(e))
                ImageDraw.Draw(page).rectangle((left - 5, top - 5, right + 5, end + 5), fill="white")
            page.save(path, icc_profile=image.info.get("icc_profile"))
        rows = []
        for row in raw["lines"]:
            x, y, w, h = row["bbox_px"]
            if band_top + shift <= y and y + h <= bottom and not (hide_e and top <= y < end):
                rows.append({**row, "bbox_px": [x, y - shift, w, h]})
        return {"lines": rows, "size_px": list(page.size)}

    def test_real_questions_exclude_pdf_and_footer(self):
        for expected, (reading, _) in enumerate(self.samples, 2):
            with self.subTest(expected=expected):
                require_question(reading, (expected, 424), self.reference, unanswered=True, full_options=True)
                summary = reading.summary()
                self.assertEqual(summary["pdf_card_window_px"], (422, 409, 1297, 516))
                self.assertEqual(summary["stem_window_px"][1], summary["pdf_card_window_px"][3])
                self.assertEqual(summary["visible_options"], list("ABCDE"))
                self.assertFalse(any("PDF" in line["text"] for line in summary["stem_lines"]))
                self.assertEqual(summary["effective_viewport_window_px"][3], 1590)
                self.assertNotIn("下一題", {line["text"] for line in reading.document["lines"]})

    def test_answer_marker_numpy_boolean_can_be_serialized(self):
        original, raw = self.samples[0]
        with patch("src.app_scraping.type2_question.ImageView.answer_marker_visible", return_value=np.bool_(True)):
            reading = build_reading([original.frames[0].path], [raw], 2, self.settings, self.templates)
        self.assertIs(reading.answered, True)
        self.assertIs(json.loads(json.dumps(reading.summary()))["answered"], True)

    def test_transition_requires_expected_identity_and_changed_stem(self):
        first, second, third = (sample[0] for sample in self.samples)
        verify_transition(first, second, self.reference)
        verify_transition(second, third, self.reference)
        with self.assertRaisesRegex(SafetyPause, "question_counter_mismatch"):
            verify_transition(first, third, self.reference)
        with self.assertRaisesRegex(SafetyPause, "question_stem_unchanged"):
            verify_transition(first, replace(second, stem_ink=first.stem_ink), self.reference)
        with self.assertRaisesRegex(SafetyPause, "question_already_answered"):
            verify_transition(first, replace(second, answered=True), self.reference)
        with self.assertRaisesRegex(SafetyPause, "case_identity_conflict"):
            verify_transition(first, replace(second, detection=replace(second.detection, number="999")), self.reference)

    def test_missing_counter_is_not_guessed(self):
        reading, raw = self.samples[1]
        raw = copy.deepcopy(raw)
        raw["lines"] = [line for line in raw["lines"] if "3/424" not in line["text"].replace(" ", "")]
        with self.assertRaisesRegex(SafetyPause, "question_counter_ambiguous"):
            build_reading([reading.frames[0].path], [raw], 2, self.settings, self.templates)

    def test_all_three_use_the_same_immutable_case_reference(self):
        for reading, _ in self.samples:
            self.assertEqual(resolve_case(CACHE, CASE_OCR, reading.detection), self.reference)
        self.assertEqual(self.reference.page_count, 6)

    def test_different_case_number_cannot_reuse_same_title(self):
        original = self.samples[0][0].detection
        with self.assertRaisesRegex(SafetyPause, "case_identity_conflict"):
            resolve_case(CACHE, CASE_OCR, replace(original, number="99"))
        with self.assertRaisesRegex(SafetyPause, "case_identity_conflict"):
            resolve_case(CACHE, CASE_OCR, Detection("type2", number=original.number, name="另一個案", card_title="另一個案"))

    def test_bad_case_source_hash_is_rejected(self):
        data = json.loads(CASE_OCR.read_text())
        entry = next(name for name in data["input"]["files_sha256"] if name.endswith("/window.png"))
        data["input"]["files_sha256"][entry] = "0" * 64
        with TemporaryDirectory() as temp:
            path = Path(temp) / "ocr.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(SafetyPause, "case_ocr_source_mismatch"):
                resolve_case(CACHE, path, self.samples[0][0].detection)

    def test_bad_per_page_ocr_source_is_rejected(self):
        data = json.loads(CASE_OCR.read_text())
        data["pages"][0]["source"]["sha256"] = "0" * 64
        with TemporaryDirectory() as temp:
            path = Path(temp) / "ocr.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(SafetyPause, "case_ocr_page_mismatch"):
                resolve_case(CACHE, path, self.samples[0][0].detection)

    def test_two_three_and_four_visible_options_are_partial(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "partial.png"
            for height, count in ((1020, 2), (1130, 3), (1220, 4)):
                with self.subTest(visible=count):
                    ocr = self.viewport(path, height)
                    reading = build_reading([path], [ocr], 2, self.settings, self.templates)
                    self.assertEqual(len(reading.option_spans), count)
                    self.assertFalse(reading.complete_options)
                    with self.assertRaisesRegex(SafetyPause, "options_end_unconfirmed"):
                        require_question(reading, (3, 424), self.reference, full_options=True)

    def test_four_options_with_visible_end_is_complete(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "four.png"
            ocr = self.viewport(path, 1688, hide_e=True)
            reading = build_reading([path], [ocr], 2, self.settings, self.templates)
            self.assertTrue(reading.complete_options)
            self.assertEqual(reading.summary()["visible_options"], list("ABCD"))

    def test_verified_scroll_recovers_hidden_options_and_rejects_missing_overlap(self):
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ("top.png", "supplement.png")]
            height, shift = 1020, 340
            raw = [self.viewport(path, height, i * shift) for i, path in enumerate(paths)]
            overlap = 1 - shift / (height - 358)
            with self.assertRaisesRegex(SafetyPause, "missing_scroll_evidence"):
                build_reading(paths, raw, 2, self.settings, self.templates)
            with self.assertRaisesRegex(SafetyPause, "invalid_scroll_evidence"):
                build_reading(paths, raw, 2, self.settings, self.templates,
                              [{"shift_points": 170, "overlap": .1}])
            reading = build_reading(paths, raw, 2, self.settings, self.templates,
                                    [{"shift_points": 170, "overlap": overlap}])
            self.assertTrue(reading.complete_options)
            self.assertEqual(reading.stack.matches[0]["shift_px"], shift)
            self.assertEqual(len(reading.option_spans), 5)
            self.assertEqual(len(reading.summary()["stem_lines"]), 1)

    def test_long_option_preview_must_complete_before_capture_and_can_rebuild_on_resume(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            top, extra = (root / name for name in ("window.png", "options-01.png"))
            first, second = self.viewport(top, 1020), self.viewport(extra, 1020, 340)
            pairs = [{"shift_points": 170, "overlap": 1 - 340 / (1020 - 358)}]
            (root / "ocr.json").write_text(json.dumps(first))
            (root / "options-01.json").write_text(json.dumps(second))
            (root / "options.json").write_text(json.dumps({"pairs": pairs}))
            reading, _, scrolled = read_before(root, 2, self.settings, self.templates)
            narrow = build_reading([top], [first], 2, self.settings, self.templates)
            self.assertTrue(scrolled and reading.complete_options)
            self.assertEqual(reading.summary()["visible_options"], list("ABCDE"))
            self.assertFalse(narrow.complete_options)
            with self.assertRaisesRegex(SafetyPause, "post_answer_question_mismatch"):
                verify_answered_question(reading, narrow, (3, 424), self.reference)
            verify_answered_question(reading, narrow, (3, 424), self.reference, allow_partial=True)
            self.assertFalse(narrow.complete_options)
            with self.assertRaisesRegex(SafetyPause, "correct_answer_mark_unconfirmed"):
                verify_answered_question(reading, reading, (3, 424), self.reference, allow_partial=True)

    def test_unanswered_reading_does_not_treat_precision_placeholder_as_explanation(self):
        reading, _ = self.samples[1]
        probe = explanation_probe(reading, 2)
        self.assertTrue(any("精讀" in row["text"] for row in probe["heading_candidates"]))
        with self.assertRaisesRegex(SafetyPause, "explanation_layout_unconfirmed"):
            explanation_region(reading, probe, 2)

    def test_type2_review_preserves_uncertain_original_value(self):
        line = {"text": "文件𨍭讓", "confidence": .5, "canvas_bbox_px": [4, 8, 80, 15]}
        output = {"notes": [], "selected_lines": {"test_answer_d": [line]}}
        self.assertEqual(review_notes(output), [{"code": "low_confidence", "field": "test_answer_d",
                                                "bbox_px": [4, 8, 80, 15], "text": "文件𨍭讓", "confidence": .5}])
        self.assertEqual(line["text"], "文件𨍭讓")

    def test_stage_b_output_can_be_read_without_modifying_source(self):
        source = STAGE_B / "question.json"
        old = source.read_bytes()
        result = completed_question(STAGE_B, (2, 424))
        self.assertEqual((result["correct_answer"], result["screenshots"]), ("D", ["before.png", "after.png"]))
        self.assertEqual(source.read_bytes(), old)
        with self.assertRaisesRegex(SafetyPause, "prior_question_artifacts_unconfirmed"):
            completed_question(STAGE_B, (3, 424))

    def test_invalid_stage_c_limit_stops_before_live_session(self):
        with patch("src.app_scraping.type2_question.open_trial") as start, self.assertRaisesRegex(SafetyPause, "invalid_two_question_limit"):
            continue_questions({}, Path("/unused"), STAGE_B, (2, 424), (5, 424), {})
        start.assert_not_called()

    def test_stage_c_uses_prior_result_and_stops_after_two_verified_turns(self):
        saved = completed_question(STAGE_B, (2, 424))
        saved["case_reference"].update(cache_dir=str(CACHE), ocr_json=str(CASE_OCR),
                                       ocr_markdown=str(CASE_OCR.with_suffix(".md")))
        current, _ = replay(STAGE_B / "after.png", STAGE_B / "after-ocr.json", 2, self.settings, self.templates)
        trace = []
        trial = SimpleNamespace(frame=Mock(return_value="frame"), settings=self.settings, templates=self.templates,
                                scratch=Path("/nonexistent"))

        def turn(_trial, _path, _frame, local, report):
            trace.append(("turn", local["question_number"]))
            report["next_click_count"] += 1

        def finish(_trial, directory, _before, expected, _ref, _request, _scale, local):
            trace.append(("answer", expected[0]))
            data = {**saved, "question_number": expected[0]}
            (directory / "question.json").write_text(json.dumps(data), encoding="utf-8")
            local["status"] = "completed"
            return "frame"

        def validate(directory, expected):
            if directory == STAGE_B:
                return saved
            trace.append(("verify_saved", expected[0]))
            return json.loads((directory / "question.json").read_text(encoding="utf-8"))

        with (
            TemporaryDirectory() as temp,
            patch("src.app_scraping.type2_question.open_trial", return_value=(trial, 2, {})),
            patch("src.app_scraping.type2_question.make_request"),
            patch("src.app_scraping.type2_question.read_screen", return_value=current),
            patch("src.app_scraping.type2_question.resolve_case", return_value=self.reference),
            patch("src.app_scraping.type2_question.secondary_identity", return_value={"matches": True}),
            patch("src.app_scraping.type2_question.turn_page", side_effect=turn),
            patch("src.app_scraping.type2_question.wait_next_question", side_effect=(self.samples[1][0], self.samples[2][0])),
            patch("src.app_scraping.type2_question.collect_answer", side_effect=finish),
            patch("src.app_scraping.type2_question.completed_question", side_effect=validate),
        ):
            root = Path(temp)
            report = {"next_click_count": 0}
            continue_questions({}, root, STAGE_B, (2, 424), (4, 424), report)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["stopped_at"], [4, 424])
            self.assertEqual(report["next_click_count"], 2)
            self.assertEqual([row["question"] for row in report["questions"]], [2, 3, 4])
            self.assertFalse((root / "question-005").exists())
        self.assertEqual(trace, [("turn", 3), ("answer", 3), ("verify_saved", 3),
                                 ("turn", 4), ("answer", 4), ("verify_saved", 4)])


if __name__ == "__main__":
    unittest.main()
