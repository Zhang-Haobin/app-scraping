from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import yaml

from src.app_scraping.case_navigation import (CASE_HEADER, Detection, IdentityConflict, VIEWER_TOP_POINTS,
                                              title_particle_variant, verify_identity, verify_returned_question,
                                              viewer_close_button)
from src.app_scraping.case_scroll import View
from src.app_scraping.estate_scraper import Window
from src.app_scraping.ocr_layout import load_templates
from src.app_scraping.pipeline_state import read_json
from src.app_scraping.practice_trial import Frame
from src.app_scraping.type2_production import SCOPE
from src.app_scraping.type2_production_live import ProductionLive
from src.app_scraping.type2_question import SafetyPause, build_reading
from src.app_scraping.unified_pipeline import Session


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "archive/analysis/type2-layout-transitions"
TABS = {"題目", "個案", "筆記", "統計"}


@unittest.skipUnless((FIXTURE / "q325-verified.json").is_file(), "real transition screenshots unavailable")
class LayoutTransitionTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        self.settings = self.config["collection"]["trial"]
        self.templates = load_templates()
        self.local = read_json(FIXTURE / "q325-local-ocr.json")

    def test_real_consecutive_screens_cover_all_four_layout_transitions(self):
        pairs = ((309, 310, "four_tabs", "four_tabs", "20"),
                 (310, 311, "four_tabs", "three_tabs", "21"),
                 (323, 324, "three_tabs", "three_tabs", "21"),
                 (324, 325, "three_tabs", "four_tabs", "22"))
        for old, target, old_layout, new_layout, case in pairs:
            with self.subTest(transition=f"{old_layout}→{new_layout}"), TemporaryDirectory() as tmp:
                selected = old
                scratch = Path(tmp) / "probe.png"
                docs = {n: read_json(FIXTURE / f"q{n}-ocr.json") for n in (old, target)}
                driver = ProductionLive(SCOPE, self.config, Path(tmp) / "scratch", old, total=424)
                driver.scale, driver.request = 2, None

                def frame():
                    copyfile(FIXTURE / f"q{selected}.png", scratch)
                    return Frame(scratch, Window(1, 0, 0, 859, 844), self.settings, self.templates)

                def navigation_ocr(*_args):
                    return {"lines": [{**line, "bbox_px": [x, y - 190, w, h]}
                                      for line in docs[selected]["lines"] if line["text"] in TABS
                                      for x, y, w, h in [line["bbox_px"]]]}

                def counter_check(_frame, raw, _expected):
                    return raw, {"counter": [selected, 424]}

                def breadcrumb_ocr(*_args):
                    if selected == 325:
                        return self.local["breadcrumb"][0]
                    return {"lines": [line for line in docs[selected]["lines"] if CASE_HEADER.search(line["text"])]}

                def local_ocr(_image, _request, label):
                    self.assertEqual(selected, 325)
                    return self.local["card" if label == "案例卡片标题复核" else "breadcrumb"][0]

                driver.trial = SimpleNamespace(scratch=scratch, frame=frame, settings=self.settings,
                                               templates=self.templates, wait=1, practice=Mock())
                driver.require_window = Mock()
                driver.verified_card = docs[old]["case_card"]
                with (patch("src.app_scraping.practice_navigation.recognize_pixels", side_effect=navigation_ocr),
                      patch("src.app_scraping.type2_production_live.recognize_image",
                            side_effect=lambda *_args: docs[selected]),
                      patch("src.app_scraping.case_navigation.recognize_pixels", side_effect=local_ocr) as local,
                      patch("src.app_scraping.type2_question.recognize_pixels", side_effect=breadcrumb_ocr),
                      patch.object(driver.counter, "cached_number", return_value=None),
                      patch.object(driver.counter, "recheck", side_effect=counter_check),
                      patch("src.app_scraping.type2_production_live.wait_for_probe", return_value=True)):
                    previous = driver.observe()
                    self.assertEqual((previous.number, driver.confirmed_layout), (old, old_layout))
                    original_proof = driver.verified_card
                    driver.verified_version = version = object()
                    driver.bound_case = (previous.uid, driver.reading.detection)
                    selected = target
                    driver.expected_next = target
                    driver.must_read_top = True
                    current = driver.observe()
                self.assertEqual((current.number, current.total, current.case_number, current.answered),
                                 (target, 424, case, False))
                self.assertEqual(driver.confirmed_layout, new_layout)
                self.assertIsNone(driver.bound_case)
                if previous.case_number == case:
                    self.assertIs(driver.verified_card, original_proof)
                    self.assertIs(driver.verified_version, version)
                else:
                    self.assertIsNone(driver.verified_card)
                    self.assertIsNone(driver.verified_version)
                driver.trial.practice.click.assert_not_called()
                if target == 325:
                    self.assertEqual(local.call_count, 2)
                    self.assertTrue(driver.reading.detection.card_proof["title_alias_verified"])
                    ledger = SimpleNamespace(operation=Mock(return_value={"resolved": None}), resolve=Mock())
                    session = Session(ROOT, SCOPE, "type2", "resume", driver)
                    self.assertEqual(session.advance(ledger, replace(previous, answered=True), current), current)
                    ledger.resolve.assert_called_once()
                    driver.trial.practice.click.assert_not_called()

    def test_returned_title_evidence_is_replayable_but_case_conflicts_still_stop(self):
        path = FIXTURE / "q325.png"
        raw = read_json(FIXTURE / "q325-ocr.json")
        verified = read_json(FIXTURE / "q325-verified.json")
        with self.assertRaisesRegex(SafetyPause, "header_card_name_unconfirmed"):
            build_reading([path], [raw], 2, self.settings, self.templates)
        reading = build_reading([path], [verified], 2, self.settings, self.templates)
        detected = reading.detection
        card_crop = self.local["card"][0]["lines"][0]["text"]
        with self.assertRaisesRegex(IdentityConflict, "编号不一致"):
            build_reading([path], [raw], 2, self.settings, self.templates,
                          reread_title=lambda *_: card_crop,
                          reread_breadcrumb=lambda *_: f"個案題 99：{detected.name}")
        with self.assertRaisesRegex(SafetyPause, "header_card_name_unconfirmed"):
            build_reading([path], [raw], 2, self.settings, self.templates,
                          reread_title=lambda *_: "海庭軒的買賣成交與收取按金",
                          reread_breadcrumb=lambda *_: f"個案題 22：{detected.name}")
        for title in (detected.name, detected.card_title):
            with self.subTest(pdf_title=title), Image.open(path) as screenshot:
                doc = {"size_px": list(screenshot.size), "lines": [
                    {"text": title, "confidence": 1, "bbox_px": [100, 200, 400, 20]},
                ]}
                self.assertEqual(verify_identity(detected, doc)["status"], "verified")
                doc["lines"].append({"text": "CASE NO: 99", "confidence": 1, "bbox_px": [100, 230, 300, 20]})
                self.assertEqual(verify_identity(detected, doc)["status"], "rejected")

    def test_title_particle_variant_handles_q335_and_rejects_real_conflicts(self):
        self.assertTrue(title_particle_variant("翠湖臺的空白臨約與誠意金", "翠湖臺空白臨約與誠意金"))
        self.assertTrue(title_particle_variant("甲乙丙的丁戊己的庚辛", "甲乙丙丁戊己庚辛"))
        self.assertFalse(title_particle_variant("翠湖臺的空白臨約與誠意金", "翠湖臺的空白臨約與訂金"))
        self.assertFalse(title_particle_variant("甲乙丙丁戊", "甲乙丙的丁戊"))
        self.assertFalse(title_particle_variant("的甲乙丙丁戊己", "甲乙丙丁戊己"))
        self.assertFalse(title_particle_variant("甲乙丙丁戊己的", "甲乙丙丁戊己"))
        path = FIXTURE / "q325.png"
        raw = read_json(FIXTURE / "q325-ocr.json")
        short_card = "翠湖臺空白臨約與誠意金"
        full_name = "翠湖臺的空白臨約與誠意金"
        mutated = {**raw, "lines": [
            {**line, "text": (line["text"].replace("22", "23").replace("海庭軒的獨家放盤與雙邊代理", full_name)
                              .replace("海庭軒獨家放盤與雙邊代理", short_card))}
            for line in raw["lines"]
        ]}
        reading = build_reading([path], [mutated], 2, self.settings, self.templates,
                                reread_title=lambda *_: short_card,
                                reread_breadcrumb=lambda *_: f"個案題 23：{full_name}")
        self.assertEqual((reading.detection.number, reading.detection.name, reading.detection.card_title),
                         ("23", full_name, short_card))
        self.assertTrue(reading.detection.card_proof["title_alias_verified"])

    def test_case24_portrait_pdf_viewer_is_detected_with_dropped_particle(self):
        rec = (ROOT / "data/production/eaqe/production/type2/cases/"
               "case-da25c0ce494a0d37a0507eb04ddfa7742f68076509c18132dd15ff9592225396/"
               "work/89f7a7fd01854363828f6b90506b4bd5/return-recovery/9a7724d55f3f45cabf660125fe7c4ea3")
        if not rec.is_dir():
            self.skipTest("Case 24 return-recovery screenshots unavailable")
        import numpy as np
        pre = read_json(rec / "pre_open_snapshot.json")
        det = Detection(**pre["question"])
        ocr = {"lines": [{"text": "映月居租賃文件與交樓安排", "confidence": 1.0, "bbox_px": [18, 286, 280, 26]}]}
        with Image.open(rec / "post_close.png") as im, Image.open(rec / "pre_open.png") as orig:
            view = View(np.asarray(im.convert("L")), round(VIEWER_TOP_POINTS * 2), 2.0, footer=98)
            self.assertEqual(viewer_close_button(im, ocr, view, det), (1671, 286, 1692, 308))
            _, check = verify_returned_question(im, ocr, view, pre, orig, None, 260, 1590)
            self.assertEqual(check, {"passed": False, "failures": ["pdf_viewer_still_open"]})
            conflict = {"lines": [{"text": "另一案例的租賃文件與交樓安排", "confidence": 1.0, "bbox_px": [18, 286, 280, 26]}]}
            self.assertIsNone(viewer_close_button(im, conflict, view, det))

    def test_saved_card_accepts_dropped_particle_in_breadcrumb_but_rejects_other_title(self):
        from src.app_scraping.case_navigation import detect_case, ink_fingerprint
        path = FIXTURE / "q325.png"
        raw = read_json(FIXTURE / "q325-ocr.json")
        full = "映月居的租賃文件與交樓安排"
        short = "映月居租賃文件與交樓安排"
        with Image.open(path) as image:
            base = detect_case(image, raw, 260, 2, 1590,
                               reread_title=lambda *_: "海庭軒獨家放盤與雙邊代理",
                               reread_breadcrumb=lambda *_: "個案題 22：海庭軒的獨家放盤與雙邊代理")
            saved = {"number": "24", "ink": ink_fingerprint(image, base.card_box), "name": full, "title": full}
            ocr = {**raw, "case_card": saved, "lines": [
                {**line, "text": line["text"].replace("22", "24").replace("海庭軒的獨家放盤與雙邊代理", short)
                                              .replace("海庭軒獨家放盤與雙邊代理", short)}
                for line in raw["lines"]
            ]}
            ok = detect_case(image, ocr, 260, 2, 1590,
                             reread_breadcrumb=lambda *_: f"個案題 24：{short}")
            self.assertEqual((ok.kind, ok.number, ok.name), ("type2", "24", full))
            bad_ocr = {**raw, "case_card": saved, "lines": [
                {**line, "text": line["text"].replace("22", "24").replace("海庭軒的獨家放盤與雙邊代理", "另一物業的完全不同標題")
                                              .replace("海庭軒獨家放盤與雙邊代理", "另一物業的完全不同標題")}
                for line in raw["lines"]
            ]}
            bad = detect_case(image, bad_ocr, 260, 2, 1590,
                              reread_breadcrumb=lambda *_: "個案題 24：另一物業的完全不同標題")
            self.assertEqual((bad.kind, bad.reason), ("unknown", "header_card_name_unconfirmed"))

    def test_case28_pdf_title_reread_recovers_blurred_glyph_and_keeps_conflict_checks(self):
        from src.app_scraping.case_navigation import reread_pdf_title
        from src.app_scraping.vision_ocr import make_request
        nav = (ROOT / "data/production/eaqe/production/type2/cases/"
               "case-4011f38167a24dbae6f2b3f0f28d10379e797475e87ce66997fbf053620213a4/"
               "work/ea15d8621c4945f786aa606662125e8c/navigation")
        if not (nav / "pdf_first.png").is_file():
            self.skipTest("Case 28 pdf_first.png unavailable")
        saved = read_json(nav / "identity.json")
        detection = Detection("type2", number=saved["number"], name=saved["name"], card_title=saved["card_title"])
        request = make_request()
        with Image.open(nav / "pdf_first.png") as window:
            paper = window.crop((168, 0, 1551, 1954))
            verified = reread_pdf_title(paper, detection, saved["pdf_reading"], saved["viewer_reading"], saved, request)
            self.assertEqual(verified["status"], "verified")
            self.assertIn("海港商舖收購與不尋常付款安排", verified["pdf_title_matches"])
            self.assertTrue(verified["pdf_title_reread"])
            # A wrong case number or wrong title must still be rejected.
            wrong_title = Detection("type2", number="28", name="海港商舖租賃與不尋常付款安排",
                                    card_title="海港商舖租賃與不尋常付款安排")
            wrong_initial = verify_identity(wrong_title, saved["pdf_reading"], saved["viewer_reading"])
            rejected = reread_pdf_title(paper, wrong_title, saved["pdf_reading"], saved["viewer_reading"],
                                        wrong_initial, request)
            self.assertEqual(rejected["status"], "rejected")
