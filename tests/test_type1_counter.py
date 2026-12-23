from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageEnhance
import yaml

from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_state import Pause, Scope, read_json
from src.app_scraping.practice_trial import Frame
from src.app_scraping.type1_counter import CounterVerifier, locate, same_total
from src.app_scraping.unified_live import Type1Live
from src.app_scraping.unified_pipeline import Screen


ROOT = Path(__file__).resolve().parents[1]
PROD = ROOT / "data/production/eaqe/production/type1"
D1 = ROOT / "archive/analysis/type1-stability-100/run-20261223T013541Z-SuC6oK/eaqe/stability-100/type1"


def ocr(*text):
    return {"lines": [{"text": value, "confidence": 1.0} for value in text]}


@unittest.skipUnless(PROD.is_dir() and D1.is_dir(), "production 970 or D1 1394 snapshots unavailable")
class CounterEvidenceTests(unittest.TestCase):
    def setUp(self):
        diagnostic = next(PROD.glob("diagnostics/*-d86ebd7858ab4a8da2d217dcdf184f78.json"))
        self.cursor = read_json(diagnostic)["cursor"]
        self.previous = Screen.decode(self.cursor["screen"])
        self.before = PROD / "questions" / self.previous.uid / "before"
        self.settings = yaml.safe_load((ROOT / "config.yaml").read_text())["collection"]["trial"]
        self.templates = load_templates()
        self.old = self.frame(self.before / "window.png")
        self.new = self.frame(diagnostic.with_suffix(".png"))
        self.other = self.frame(next(D1.glob("diagnostics/*.png")))

    def frame(self, path):
        with Image.open(path) as image:
            window = SimpleNamespace(width=image.width // 2, height=image.height // 2)
        return Frame(path, window, self.settings, self.templates)

    def test_production_resume_uses_committed_total_pixels_and_reads_101(self):
        with TemporaryDirectory() as tmp:
            live = Type1Live(self.previous.scope, {}, Path(tmp), 1, self.cursor)
            live.counter_identity.path = Path(tmp) / "identity.json"
            live.counter_identity.legacy_before = self.before
            with (patch.object(live, "read_ordinary_tabs", return_value={"source_region": "practice_tabs"}),
                  patch.object(live, "read_counter", side_effect=[ocr("101 / 97ąłś"), ocr("101")]) as vision):
                current = live.observe_frame(self.new)
            self.previous.verify_next(current)
            self.assertEqual((current.number, current.total, current.answered), (101, 970, False))
            self.assertEqual([call.args[1] for call in vision.call_args_list], ["full_counter", "question_number"])
            saved = read_json(live.counter_identity.path)
            self.assertEqual(saved["scope"]["sequence_id"], self.previous.scope.sequence_id)
            self.assertEqual(saved["counter"]["total"], 970)
            self.assertEqual(saved["counter"]["sha256"], locate(self.new).evidence(970)["sha256"])

            restarted = CounterVerifier(self.previous.scope)
            restarted.path = live.counter_identity.path
            vision.reset_mock(side_effect=True)
            vision.side_effect = [ocr("101 / 97ąłś"), ocr("101")]
            pair, evidence = restarted.verify(self.new, vision, previous=self.previous,
                                               expected={(101, 970)}, force_full=True)
            self.assertEqual(pair, (101, 970))
            self.assertEqual(evidence["method"], "local_ocr_verified_total")
            self.assertEqual(vision.call_count, 2)
            self.assertEqual(read_json(restarted.path), saved)

    def test_complete_start_and_normal_transition_read_only_current_number(self):
        verifier = CounterVerifier(self.previous.scope)
        with TemporaryDirectory() as tmp:
            verifier.path = Path(tmp) / "identity.json"
            full = Mock(return_value=ocr("100 / 970"))
            verifier.verify(self.old, full, start=100, force_full=True)
            self.assertEqual(full.call_args.args[1], "full_counter")
            self.assertEqual(read_json(verifier.path)["counter"]["total"], 970)
            again = Mock(return_value=ocr("101"))
            pair, proof = verifier.verify(self.new, again, expected={(101, 970)})
            self.assertEqual(pair, (101, 970))
            self.assertEqual(proof["method"], "current_ocr_verified_total")
            again.assert_called_once()
            self.assertEqual(again.call_args.args[1], "question_number")

    def test_changed_total_requires_actual_complete_identity_and_rejects_conflict(self):
        verifier = CounterVerifier(self.previous.scope)
        verifier.verify(self.old, Mock(return_value=ocr("100 / 970")), force_full=True)
        wrong_total = Mock(return_value=ocr("30 / 1394"))
        with self.assertRaisesRegex(Pause, "counter identity unconfirmed"):
            verifier.verify(self.other, wrong_total, expected={(30, 970)})
        self.assertEqual(wrong_total.call_args.args[1], "full_counter")
        local = Mock(side_effect=[ocr("30 / 139ą"), ocr("30"), ocr("1394")])
        fresh = CounterVerifier(Scope("bank", "other", "different"))
        pair, proof = fresh.verify(self.other, local, start=30, force_full=True)
        self.assertEqual(pair, (30, 1394))
        self.assertEqual(proof["method"], "separate_counter_ocr")

    def test_ambiguous_or_missing_numerator_cannot_use_expected_number(self):
        verifier = CounterVerifier(self.previous.scope)
        verifier.verify(self.old, Mock(return_value=ocr("100 / 970")), force_full=True)
        for result in (ocr("101", "102"), ocr(), ocr("10"), ocr("102"), ocr("101x")):
            with self.subTest(result=result), self.assertRaisesRegex(Pause, "counter identity unconfirmed"):
                verifier.verify(self.new, Mock(return_value=result), expected={(101, 970)})

    @unittest.skipUnless((ROOT / "archive/analysis/type1-production-970-final/question-969-next-probe.png").is_file(),
                         "question 969 pause screenshot unavailable")
    def test_question_969_uses_alternate_crop_when_current_read_is_wrong(self):
        frame = self.frame(ROOT / "archive/analysis/type1-production-970-final/question-969-next-probe.png")
        verifier = CounterVerifier(self.previous.scope)
        verifier.reference = locate(self.old).evidence(970)
        reader = Mock(side_effect=[ocr("696"), ocr("969 /")])
        pair, proof = verifier.verify(frame, reader, expected={(969, 970)})
        self.assertEqual(pair, (969, 970))
        self.assertEqual(proof["question_number_recheck"], ocr("969 /"))
        self.assertEqual([call.args[1] for call in reader.call_args_list], ["question_number", "question_number"])
        with self.assertRaisesRegex(Pause, "counter identity unconfirmed"):
            verifier.verify(frame, Mock(side_effect=[ocr("696"), ocr("968 /")]), expected={(969, 970)})

    def test_total_image_tolerates_small_resampling_and_is_scoped_to_layout(self):
        before = locate(self.old).evidence(970)
        softer = ImageEnhance.Brightness(self.new.original).enhance(.98)
        self.assertTrue(same_total(before, locate(self.new, softer).evidence(970)))
        self.assertFalse(same_total(before, locate(self.other).evidence(1394)))
        original_top = self.new.top
        self.new.top += 1
        self.assertFalse(same_total(before, locate(self.new).evidence(970)))
        self.new.top = original_top
