from pathlib import Path
import unittest

import yaml

from src.app_scraping.ocr_layout import LayoutError, capture_overlap_hints, find_layout, load_screenshots, load_templates, stitch
from src.app_scraping.pipeline_state import read_json, verify_bundle
from src.app_scraping.type1_recovery import verify_capture_content
from src.app_scraping.unified_pipeline import Screen


ROOT = Path(__file__).resolve().parents[1]
QUESTION = ROOT / (
    "data/production/eaqe/production/type1/questions/"
    "q-9ac7ecd4ee34cb1ffccad2048e852ac296838660ccae53a488cdc125aa6831ce"
)
QUESTION_406 = QUESTION.parent / "q-b174a41afcedd15a3f72b5a593cfdadd853b7e58972330ec22c57fb91494f61b"


@unittest.skipUnless(QUESTION.is_dir(), "Type 1 question 398 capture unavailable")
class OptionBorderStitchTests(unittest.TestCase):
    def setUp(self):
        capture = QUESTION / "capture"
        verify_bundle(capture, {"uid": QUESTION.name})
        originals = capture / "originals"
        metadata = read_json(originals / "metadata.json")
        settings = yaml.safe_load((ROOT / "config.yaml").read_text())["collection"]["trial"]
        self.scale = metadata["pixel_scale"]
        self.frames = load_screenshots([originals / name for name in metadata["screenshots"]], self.scale, settings)
        self.hints = capture_overlap_hints(metadata)

    def test_real_long_question_recovers_after_option_border_render_changes(self):
        with self.assertRaisesRegex(LayoutError, "位移及重叠"):
            stitch(self.frames, self.scale, self.hints)
        stack = stitch(self.frames, self.scale, self.hints, recovery=True)
        match, = stack.matches
        self.assertEqual(match["method"], "corroborated_overlap_without_option_border")
        self.assertEqual(match["shift_px"], 892)
        self.assertGreaterEqual(match["overlap"], 0.30)
        self.assertGreaterEqual(match["ink_agreement"], 0.95)
        layout = find_layout(stack.image, self.scale, load_templates())
        self.assertEqual(layout.answer, "D")
        self.assertEqual([region.field for region in layout.regions], [
            "test_content", *(f"test_answer_{letter}" for letter in "abcde"), "real_answer_description",
        ])

    def test_border_recovery_still_requires_direction_and_matching_hint(self):
        with self.assertRaises(LayoutError):
            stitch(self.frames[::-1], self.scale, self.hints, recovery=True)
        with self.assertRaises(LayoutError):
            stitch(self.frames, self.scale, (0.55,), recovery=True)

    @unittest.skipUnless(QUESTION_406.is_dir(), "Type 1 question 406 capture unavailable")
    def test_question_406_has_complete_evidence_and_recovers_red_and_green_borders(self):
        capture = QUESTION_406 / "capture"
        verify_bundle(capture, {"uid": QUESTION_406.name})
        originals = capture / "originals"
        metadata = read_json(originals / "metadata.json")
        settings = yaml.safe_load((ROOT / "config.yaml").read_text())["collection"]["trial"]
        paths = [originals / name for name in metadata["screenshots"]]
        frames = load_screenshots(paths, self.scale, settings)
        hint = capture_overlap_hints(metadata)
        diagnostic = next(QUESTION_406.parent.parent.glob("diagnostics/*-366a73b5c4a8475bbe239f654724e1fb.json"))
        verify_capture_content(capture, Screen.decode(read_json(diagnostic)["cursor"]["screen"]), settings=settings)
        with self.assertRaises(LayoutError):
            stitch(frames, self.scale, hint)
        stack = stitch(frames, self.scale, hint, recovery=True)
        self.assertEqual(stack.offsets, [0, 892])
        self.assertGreaterEqual(stack.matches[0]["ink_agreement"], 0.94)
        layout = find_layout(stack.image, self.scale, load_templates())
        self.assertEqual(layout.answer, "C")
        self.assertEqual(len(layout.regions), 7)
        self.assertEqual(layout.regions[-1].field, "real_answer_description")
