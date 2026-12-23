from dataclasses import asdict, replace
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from archive_fixtures import read_archived_question
from PIL import Image

from src.app_scraping.atomic_files import atomic_json
from src.app_scraping.case_navigation import Detection, recover_interrupted_return
from src.app_scraping.ocr_layout import LayoutError
from src.app_scraping.pipeline_cases import CaseVersion
from src.app_scraping.pipeline_state import Pause, Scope, file_hash, lock, read_json
from src.app_scraping.type2_delivery import export_delivery
from src.app_scraping.type2_production import ProductionSession
from src.app_scraping.type2_production_live import ProductionLive
from src.app_scraping.type2_live import Type2Live
from src.app_scraping.type2_question import SafetyPause
from src.app_scraping.unified_pipeline import Screen, read_field
from src.app_scraping.vision_ocr import RecognitionError


ROOT = Path(__file__).resolve().parents[1]
CASE_1_RESULTS = ROOT / "archive/old_exports/outputs/substep6a-92207b17/questions"
CASE_2_RESULTS = ROOT / "archive/analysis/type2-performance/stage-a-live/case2-20-29-retest-01/fast/data/eaqe/prod/type2/questions"


class PracticeReplay:
    def __init__(self, scope):
        self.current = Screen(scope, "type2", 1, 2, "stem-one", False, case_number="1")
        self.answers, self.turns = [], []

    def observe(self):
        return self.current

    def case_for(self, cases, screen):
        uid = screen.scope.case_uid(screen.case_number)
        root = cases.ledger.root / "cases" / uid
        return CaseVersion(uid, screen.case_number, "capture", "ocr",
                           str(root / "captures" / "capture"), str(root / "ocr" / "task" / "ocr"))

    def save_before(self, screen, out):
        atomic_json(out / "screen.json", asdict(screen))

    def answer(self, screen):
        self.answers.append(screen.number)
        self.current = replace(screen, answered=True)

    def capture(self, screen, out):
        Image.new("RGB", (60, 80), "white").save(out / "after.png")
        before = {"question_number": screen.number, "total_questions": screen.total, "case_key": f"case-{screen.case_number}",
                  "options_complete": True, "case_name": "案例名稱", "pdf_card_title": "案例名稱",
                  "visible_options": list("ABCD"), "answered": False}
        after = {**before, "answered": True, "correct_answer": "A", "stitch_matches": []}
        layout = {"report": {"before": before, "after": after, "explanation_probe": {
            "gray_bands": [{"top_px": 49, "bottom_px": 74, "bottom_verified": True, "title_template": True}]}},
            "box": [0, 55, 60, 74], "scale": 1, "pairs": []}
        atomic_json(out / "layout.json", layout)
        atomic_json(out / "capture.json", {"screenshots": ["after.png"], "capture_complete": True, "scale": 1})

    @staticmethod
    def validate_capture(path, screen):
        from src.app_scraping.unified_live import Live
        Live.validate_capture(path, screen)

    def next(self, screen):
        self.turns.append(screen.number)
        self.current = Screen(screen.scope, "type2", 2, 2, "stem-two", False, case_number="2")

    @staticmethod
    def recognize(capture, screen, case):
        return result(capture, screen, case)


def result(_capture, screen, case, **_opts):
    return {"uid": screen.uid, "number": screen.number, "total": screen.total, "kind": screen.kind,
            "case": case, "stem": "題幹", "options": dict(zip("ABCD", "甲乙丙丁")), "answer": "A",
            "explanation": "解析", "checked_answer": True, "checked_explanation": True, "needs_review": [],
            "audit_events": []}


class ProductionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.scope = Scope("bank", "edition", "sequence")
        self.driver = PracticeReplay(self.scope)
        self.session = self.new_session()
        self.ledger = self.session.prepare()

    def new_session(self, **kwargs):
        session = ProductionSession(self.root, self.scope, "run", total=2, reserve_mib=0, settings={}, **kwargs)
        session.driver = self.driver
        self.addCleanup(session.close)
        return session

    def test_complete_screenshots_with_failed_ocr_can_turn_once_and_finish_offline(self):
        def online(capture, screen, case, **kwargs):
            if screen.number == 1:
                raise LayoutError("拼接回放失败")
            return result(capture, screen, case)

        with (patch("src.app_scraping.type2_production.recognize_type2_capture", side_effect=online),
              patch("src.app_scraping.type2_production.verified_case")):
            status = self.session.run(2)
        self.assertEqual((status["status"], self.driver.answers, self.driver.turns), ("completed", [1, 2], [1]))
        uid = self.scope.question_uid("type2", 1)
        row = self.ledger.question(uid)
        self.assertEqual(row["state"], "ocr_pending")
        self.assertTrue((Path(row["capture"]) / "after.png").is_file())
        self.assertEqual(self.session.deferred(self.ledger, uid)["attempts"], 1)
        with (patch("src.app_scraping.type2_production.recognize_type2_capture", side_effect=result) as offline,
              patch("src.app_scraping.type2_production.verified_case")):
            self.session.drain(self.ledger)
            self.assertTrue(offline.call_args.kwargs["offline"])
        self.assertEqual(self.ledger.question(uid)["state"], "export_pending")
        self.assertEqual(self.session.verify_terminal(self.ledger, self.ledger.cursor("run")).number, 2)

    def test_disk_failure_and_case_conflict_are_never_deferred(self):
        errors = [OSError("disk write failure"), Pause("case identity mismatch")]
        for error in errors:
            with self.subTest(error=error):
                with patch("src.app_scraping.type2_production.recognize_type2_capture", side_effect=error):
                    with self.assertRaisesRegex(Pause, str(error)):
                        self.session.run(2)
        self.assertEqual(self.driver.answers, [1])
        self.assertEqual(self.driver.turns, [])
        self.assertIsNone(self.session.deferred(self.ledger, self.scope.question_uid("type2", 1)))

    def test_safe_ocr_parsing_pauses_defer_but_identity_conflicts_still_stop(self):
        def defer_error(capture, screen, case, **kwargs):
            if screen.number == 1:
                raise SafetyPause("explanation_layout_unconfirmed")
            return result(capture, screen, case)

        with (patch("src.app_scraping.type2_production.recognize_type2_capture", side_effect=defer_error),
              patch("src.app_scraping.type2_production.verified_case")):
            status = self.session.run(2)
        self.assertEqual((status["status"], self.driver.turns), ("completed", [1]))
        uid1 = self.scope.question_uid("type2", 1)
        self.assertEqual(self.ledger.question(uid1)["state"], "ocr_pending")
        self.assertIsNotNone(self.session.deferred(self.ledger, uid1))
        # Fatal safety pause must never be deferred (question 1 is ocr_pending).
        q1 = Screen.decode(read_field(self.ledger.question(uid1), "evidence"))
        with self.assertRaisesRegex(SafetyPause, "case_identity_conflict"):
            with (patch("src.app_scraping.type2_production.recognize_type2_capture",
                        side_effect=SafetyPause("case_identity_conflict")),
                  patch("src.app_scraping.type2_production.verified_case")):
                self.session.process_ocr(self.ledger, q1, offline=False)

    def test_confirm_scroll_origin_retries_transient_flicker_then_stops(self):
        live = object.__new__(Type2Live)
        first, flicker = object(), object()
        live.same_view = staticmethod(lambda a, b: a is b)
        live.trial = SimpleNamespace(frame=Mock(side_effect=[flicker, first]))
        with patch("src.app_scraping.type2_live.sleep") as pause:
            live.confirm_scroll_origin(first)
        self.assertEqual(pause.call_count, 1)
        live.trial = SimpleNamespace(frame=Mock(side_effect=[flicker, flicker, flicker]))
        with patch("src.app_scraping.type2_live.sleep") as pause:
            with self.assertRaisesRegex(Pause, "viewport changed before explanation scroll"):
                live.confirm_scroll_origin(first)
        self.assertEqual(pause.call_count, 2)

    def test_incomplete_capture_does_not_reach_deferred_ocr(self):
        original = self.driver.capture

        def clip(screen, out):
            original(screen, out)
            layout = read_json(out / "layout.json")
            layout["report"]["explanation_probe"]["gray_bands"][0]["bottom_verified"] = False
            atomic_json(out / "layout.json", layout)

        with (patch.object(self.driver, "capture", side_effect=clip),
              patch("src.app_scraping.type2_production.recognize_type2_capture",
                    side_effect=RecognitionError("OCR failed")) as recognize):
            with self.assertRaisesRegex(Pause, "解析标题或末端"):
                self.session.run(2)
            recognize.assert_not_called()
        self.assertEqual(self.driver.turns, [])

    def test_resume_after_capture_publish_does_not_answer_twice(self):
        def interrupt(point):
            if point == "after_capture_publish":
                raise KeyboardInterrupt

        first = self.new_session(fault=interrupt)
        first.prepare()
        with self.assertRaises(KeyboardInterrupt):
            first.run(2)
        uid = self.scope.question_uid("type2", 1)
        self.assertEqual(self.ledger.question(uid)["state"], "answered")
        with (patch.object(self.driver, "capture", wraps=self.driver.capture) as captures,
              patch("src.app_scraping.type2_production.recognize_type2_capture", side_effect=result)):
            second = self.new_session()
            second.prepare()
            second.run(2)
        self.assertEqual([call.args[0].number for call in captures.call_args_list], [2])
        self.assertEqual((self.driver.answers, self.driver.turns), ([1, 2], [1]))

    def test_fresh_run_rejects_an_already_answered_first_question(self):
        self.session.fresh_start = True
        self.driver.current = replace(self.driver.current, answered=True)
        with self.assertRaisesRegex(Pause, "未作答"):
            self.session.run(2)
        self.assertEqual(self.ledger.db.execute("SELECT COUNT(*) FROM intents").fetchone()[0], 0)

    def test_bounded_validation_keeps_the_production_stop_and_can_resume(self):
        with (patch("src.app_scraping.type2_production.recognize_type2_capture", side_effect=result),
              patch("src.app_scraping.type2_production.verified_case")):
            checkpoint = self.session.run_locked(2, checkpoint=1)
            self.assertEqual(checkpoint["status"], "checkpoint")
            cursor = self.ledger.cursor("run")
            self.assertEqual(cursor["stop_at"], 2)
            self.assertNotIn("status", cursor)
            self.assertEqual((self.driver.answers, self.driver.turns), ([1], []))
            resumed = self.new_session().run(2)
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual((self.driver.answers, self.driver.turns), ([1, 2], [1]))

    def test_second_owner_is_rejected_before_observing_the_screen(self):
        with (lock(self.root / ".ui.lock"), patch.object(self.driver, "observe") as observe):
            with self.assertRaisesRegex(Pause, "another process holds"):
                self.session.run(2)
            observe.assert_not_called()

    def test_incomplete_delivery_publishes_missing_report_and_no_workbook(self):
        target = self.root / "delivery" / "Type2"
        with self.assertRaisesRegex(Pause, "0/2"):
            export_delivery(self.session, self.ledger, None, target)
        self.assertFalse(target.exists())
        self.assertEqual(read_json(self.ledger.root / "audit" / "missing.json")["unverified_capture"], [1, 2])

    def test_pdf_recovery_does_not_act_when_pre_open_evidence_changed(self):
        screen = self.driver.current
        self.ledger.identify(screen.uid, asdict(screen))
        self.ledger.intent(screen.uid, "case_navigation", asdict(screen))
        work = self.ledger.root / "cases" / self.scope.case_uid("1") / "work" / "work1"
        previous = work / "navigation"
        previous.mkdir(parents=True)
        (previous / "pre_open.png").write_bytes(b"recorded window")
        atomic_json(previous / "pre_open_snapshot.json", {"question": {"number": "1"}})
        driver = ProductionLive(self.scope, {}, self.root / "run" / "scratch", 1, total=2)
        atomic_json(driver.pdf_open, {"screen": asdict(screen), "work": str(work), "evidence": str(previous),
                                     "window_sha256": file_hash(previous / "pre_open.png"),
                                     "snapshot_sha256": file_hash(previous / "pre_open_snapshot.json")})
        with patch("src.app_scraping.type2_production_live.recover_interrupted_return", Mock()) as recover:
            driver.recover_pdf(self.ledger, screen)
            self.assertEqual(recover.call_args.args[:3], ({}, work / "cache", previous))
            recover.reset_mock()
            (previous / "pre_open.png").write_bytes(b"different")
            with self.assertRaisesRegex(Pause, "证据未通过"):
                driver.recover_pdf(self.ledger, screen)
            recover.assert_not_called()

    @unittest.skipUnless(CASE_1_RESULTS.is_dir(), "case replay fixture unavailable")
    def test_verified_pdf_return_keeps_an_already_complete_capture(self):
        case = read_archived_question(next(CASE_1_RESULTS.glob("*.json")))["case"]
        source = Path(case["capture_dir"])
        directory = self.root / "cache" / "case-1"
        copytree(source, directory)
        manifest = read_json(directory / "manifest.json")
        manifest.update(return_validation={"status": "pending"}, pending_checks=["return_to_question_page"])
        atomic_json(directory / "manifest.json", manifest)
        identity = manifest["identity"]
        before = self.root / "prior"
        before.mkdir()
        (before / "pre_open.png").write_bytes(b"source snapshot")
        atomic_json(before / "pre_open_snapshot.json", {"question": asdict(Detection(
            "type2", current=1, total=2, number=identity["number"], name=identity["name"], card_title=identity["card_title"]))})
        pages = {path: file_hash(path) for path in directory.glob("pages/*/*")}
        with (patch("src.app_scraping.case_navigation.LiveReader"),
              patch("src.app_scraping.case_navigation.close_and_verify") as returned):
            recover_interrupted_return({"collection": {"trial": {"header_height": 130}}},
                                       directory.parent, before, self.root / "return")
        returned.assert_called_once()
        self.assertEqual(read_json(directory / "manifest.json")["return_validation"]["status"], "verified")
        self.assertEqual(pages, {path: file_hash(path) for path in pages})

    @unittest.skipUnless(CASE_1_RESULTS.is_dir() and CASE_2_RESULTS.is_dir(), "case replay fixtures unavailable")
    def test_cumulative_delivery_audits_cases_and_is_repeatable(self):
        cases = {}
        for path in (next(CASE_1_RESULTS.glob("*.json")), next(CASE_2_RESULTS.glob("*/result/question.json"))):
            case = read_archived_question(path)["case"]
            cases[case["number"]] = case

        def bind(store, screen):
            accepted = cases[screen.case_number]
            capture, ocr = (Path(accepted[field]) for field in ("capture_dir", "ocr_dir"))
            identity = read_json(capture / "manifest.json")["identity"]
            detection = Detection("type2", number=identity["number"], name=identity["name"],
                                  card_title=identity["card_title"])
            return store.resolve(detection, lambda *_: capture, supplied_ocr=ocr)

        original = self.driver.capture

        def capture(screen, out):
            original(screen, out)
            layout = read_json(out / "layout.json")
            identity = read_json(Path(cases[screen.case_number]["capture_dir"]) / "manifest.json")["identity"]
            layout["report"]["before"].update(case_name=identity["name"], pdf_card_title=identity["card_title"])
            atomic_json(out / "layout.json", layout)

        with (patch.object(self.driver, "case_for", side_effect=bind),
              patch.object(self.driver, "capture", side_effect=capture),
              patch("src.app_scraping.type2_production.recognize_type2_capture", side_effect=result)):
            self.session.run(2)
        target = self.root / "delivery" / "Type2"
        cursor = self.ledger.cursor("run")

        def workbook(path, tables):
            self.assertEqual([len(tables[name]) for name in ("Questions", "Cases", "Case_Pages")],
                             [3, 3, sum(row[4] for row in tables["Cases"][1:]) + 1])
            (path / "Type2.xlsx").write_bytes(b"test uses the production workbook data")

        with patch("src.app_scraping.type2_delivery.write_xlsx", side_effect=workbook) as write:
            export_delivery(self.session, self.ledger, cursor, target)
            export_delivery(self.session, self.ledger, cursor, target)
            write.assert_called_once()
        self.assertTrue(read_json(target / "quality-audit.json")["complete"])
        self.assertFalse(any(read_json(target / "missing.json").values()))
        self.assertEqual(self.ledger.db.execute("SELECT COUNT(*) FROM questions WHERE state='exported'").fetchone()[0], 2)
        self.assertTrue(list(target.glob("cases/**/window.png")))
