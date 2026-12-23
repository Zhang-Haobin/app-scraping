from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import yaml

from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_state import read_json
from src.app_scraping.type2_live import Type2Live
from src.app_scraping.type2_production import SCOPE
from src.app_scraping.type2_production_live import ProductionLive
from src.app_scraping.type2_question import SafetyPause, build_reading
from src.app_scraping.unified_pipeline import Screen, Session


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "archive/analysis/type2-q249"


@unittest.skipUnless((FIXTURE / "paused-ocr.json").is_file(), "production q249 replay is unavailable")
class Turn249Tests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        self.settings = self.config["collection"]["trial"]
        self.templates = load_templates()
        self.paused = FIXTURE / "paused.png"
        self.raw = read_json(FIXTURE / "paused-ocr.json")

    def test_saved_turn_has_five_real_cards_despite_sparse_ocr(self):
        reading = build_reading([self.paused], [self.raw], 2, self.settings, self.templates)
        self.assertEqual(reading.counter, (249, 424))
        self.assertEqual(reading.detection.number, "16")
        self.assertFalse(reading.answered)
        self.assertEqual(reading.summary()["visible_options"], list("ABCDE"))
        self.assertTrue(reading.complete_options)
        old = Screen(SCOPE, "type2", 248, 424, "old verified stem", True, case_number="16")
        new = Screen(SCOPE, "type2", 249, 424, "new verified stem", False, case_number="16")
        ledger = SimpleNamespace(operation=Mock(return_value={"resolved": None}), resolve=Mock())
        session = Session(ROOT, SCOPE, "type2", "resume", Mock())
        self.assertEqual(session.advance(ledger, old, new), new)
        session.driver.next.assert_not_called()
        ledger.resolve.assert_called_once()

    def test_partial_cards_keep_identity_and_verified_overlap_completes_options(self):
        def viewport(original, path, height, offset):
            top, footer = 260, 98
            output = original.crop((0, 0, original.width, height))
            bottom = height - footer
            output.paste(original.crop((0, top + offset, original.width, bottom + offset)), (0, top))
            output.paste(original.crop((0, 1590, original.width, 1688)), (0, bottom))
            output.save(path)
            lines = [{**line, "bbox_px": [x, y - offset, w, h]}
                     for line in self.raw["lines"] for x, y, w, h in [line["bbox_px"]]
                     if top + offset <= y and y + h <= bottom + offset]
            return {"size_px": list(output.size), "lines": lines}

        with TemporaryDirectory() as directory, Image.open(self.paused) as original:
            paths = [Path(directory) / f"{index}.png" for index in range(3)]
            stem_only = original.copy()
            stem_only.paste("white", (0, 610, original.width, 1590))
            raw = [viewport(stem_only, paths[0], 800, 0),
                   viewport(original, paths[1], 1250, 0), viewport(original, paths[2], 1250, 230)]
            raw[0]["lines"] = [line for line in raw[0]["lines"] if line["bbox_px"][1] < 610]
            heading = build_reading(paths[:1], raw[:1], 2, self.settings, self.templates)
            first = build_reading(paths[1:2], raw[1:2], 2, self.settings, self.templates)
            self.assertEqual(heading.counter, first.counter)
            self.assertEqual(heading.option_spans, [])
            self.assertFalse(first.complete_options)
            pair = {"shift_points": 115, "overlap": 1 - 230 / (1250 - 98 - 260)}
            complete = build_reading(paths[1:], raw[1:], 2, self.settings, self.templates, [pair])
            self.assertEqual(complete.counter, (249, 424))
            self.assertTrue(complete.complete_options)

    def test_pending_turn_retries_only_observation_and_stops_at_three_attempts(self):
        old = Screen(SCOPE, "type2", 248, 424, "old", True, case_number="16")
        # Exercise the same guard at a case boundary.
        next_case = Screen(SCOPE, "type2", 249, 424, "new", False, case_number="17")
        driver = ProductionLive(SCOPE, self.config, Path("/tmp/unused-q249"), 1, total=424)
        driver.expected_next = 249
        driver.trial = Mock(wait=1)
        failure = SafetyPause("type2_unconfirmed", "insufficient_case_evidence")
        with (patch.object(Type2Live, "observe", side_effect=[failure, next_case]) as observe,
              patch("src.app_scraping.type2_production_live.wait_for_probe")):
            old.verify_next(driver.observe())
            self.assertEqual(observe.call_count, 2)
        with (patch.object(Type2Live, "observe", side_effect=failure) as observe,
              patch("src.app_scraping.type2_production_live.wait_for_probe")):
            with self.assertRaises(SafetyPause):
                driver.observe()
            self.assertEqual(observe.call_count, 3)
        driver.trial.practice.click.assert_not_called()
