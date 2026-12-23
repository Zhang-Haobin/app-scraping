from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import yaml

from src.app_scraping.case_navigation import detect_case
from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_cases import CaseVersion
from src.app_scraping.pipeline_state import read_json
from src.app_scraping.practice_trial import Frame
from src.app_scraping.type2_production import SCOPE
from src.app_scraping.type2_production_live import ProductionLive
from src.app_scraping.type2_question import SafetyPause, build_reading


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "archive/analysis/type2-q176"


@unittest.skipUnless((FIXTURE / "verified.json").exists(), "real question 176 archive unavailable")
class Question176Replay(unittest.TestCase):
    def test_title_reread_and_case_change_keep_the_correct_number(self):
        config = yaml.safe_load((ROOT / "config.yaml").read_text())
        settings = config["collection"]["trial"]
        templates = load_templates()
        path = FIXTURE / "q176.png"
        raw = read_json(FIXTURE / "q176-ocr.json")
        verified = read_json(FIXTURE / "verified.json")
        with self.assertRaisesRegex(SafetyPause, "header_card_name_unconfirmed"):
            build_reading([path], [raw], 2, settings, templates)
        with TemporaryDirectory() as temp:
            driver = ProductionLive(SCOPE, config, Path(temp) / "scratch", 1, total=424)
            driver.request, driver.scale = None, 2
            driver.trial = SimpleNamespace(scratch=path, settings=settings, templates=templates)
            window = SimpleNamespace(width=859, height=844)
            previous = Frame(FIXTURE / "q175.png", window, settings, templates)
            driver.counter.remember(previous, 424)
            driver.verified_card = {**verified["case_card"], "number": "11", "name": "上一個案", "title": "上一個案"}
            frame = Frame(path, window, settings, templates)
            with (patch.object(driver, "practice_layout", return_value="four_tabs"),
                  patch("src.app_scraping.type2_counter.recognize_pixels",
                        return_value={"lines": [{"text": "176 /", "confidence": 1.0}]}) as counter,
                  patch("src.app_scraping.type2_production_live.recognize_pixels", return_value=raw),
                  patch.object(driver, "reread_card_title", return_value=verified["case_card"]["title"]) as reread,
                  patch("src.app_scraping.type2_production_live.secondary_identity", return_value={"matches": True})):
                screen, reading, evidence = driver.read_production_top(frame, {(175, 424), (176, 424)})
                counter.assert_called_once()
                reread.assert_called_once()
            self.assertEqual((screen.number, screen.total, screen.case_number, screen.answered), (176, 424, "12", False))
            self.assertEqual(evidence["case_card"], verified["case_card"])
            with Image.open(path) as image:
                replay = detect_case(image, evidence, 260, 2, 1590)
            self.assertEqual(replay.number, "12")
            self.assertEqual(replay.card_title, "海嵐臺歷史與現時查冊個案")

            store = Mock()
            driver.reading = reading
            driver.observe = Mock(return_value=screen)
            version = CaseVersion(SCOPE.case_uid("12"), "12", "capture", "ocr", "capture_dir", "ocr_dir")
            driver.verified_card, driver.verified_version, driver.version_stamps = reading.detection.card_proof, version, ()
            with patch.object(driver, "case_stamps", return_value=()):
                self.assertEqual(driver.case_for(store, screen), version)
            store.resolve.assert_not_called()
