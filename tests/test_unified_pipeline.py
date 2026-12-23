import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from src.app_scraping.case_navigation import Detection
from src.app_scraping.ocr_risk import summarize, type2_passes
from src.app_scraping.pipeline_cases import Cases
from src.app_scraping.pipeline_state import Ledger, Pause, Scope, file_hash, read_json
from src.app_scraping.question_ocr import empty_record
from src.app_scraping.type2_excel import cell_text, export_mode
from src.app_scraping.unified_pipeline import Screen, Session
from src.app_scraping.unified_replay import normalize_result


PROJECT = Path(__file__).resolve().parents[1]
STAGE_C = PROJECT / "archive/analysis/type2-question-substep5/stage-c/terminal-20261222T081955.435537Z"
CASE = PROJECT / "archive/analysis/case-reader-substep3/terminal-runs/20261222T061808.384690Z/cache/case-1"
OCR = PROJECT / "archive/analysis/case-ocr-substep4/case-1"
NAME = "翠嶺軒按揭及建築命令個案"


class Crash(BaseException):
    pass


def interruption(point):
    def fire(event):
        if point == event:
            raise Crash(event)
    return fire


class Driver:
    def __init__(self, scope, questions=("type1", "type1"), numbers=None):
        self.scope = scope
        self.kinds = questions
        self.numbers = numbers or list(range(1, len(questions) + 1))
        self.index = 0
        self.answers = []
        self.turns = []
        self.recognitions = []
        self.case_requests = []
        self.proof = True

    def observe(self):
        kind = self.kinds[self.index]
        number = self.numbers[self.index]
        return Screen(self.scope, kind, number, max(self.numbers), f"visual-{number}",
                      number in self.answers, case_number="2" if number == 3 and kind == "type2" else "1" if kind == "type2" else None)

    def save_before(self, screen, path):
        (path / "evidence").write_text(screen.fingerprint)

    def answer(self, screen):
        if screen.number in self.answers:
            raise AssertionError("sent duplicate answer")
        self.answers.append(screen.number)

    def proved_no_effect(self, action, screen):
        return self.proof and screen.number not in (self.answers if action == "answer" else self.turns)

    def capture(self, screen, path):
        (path / "evidence").write_text(str(screen.number))

    def validate_capture(self, path, screen):
        if (path / "evidence").read_text() != str(screen.number):
            raise Pause("capture mismatch")

    def recognize(self, path, screen, case):
        self.recognitions.append(screen.number)
        record = empty_record()
        options = {letter: letter * 2 for letter in "ABCD"}
        return normalize_result(screen, {"stem": "題幹", "options": options, "answer": "A", "explanation": "解釋"},
                                {"needs_review": [], "audit_events": []}, case, checked_answer=True,
                                checked_explanation=True, legacy_record=record if screen.kind == "type1" else None,
                                legacy_metadata={})

    def case_for(self, store, screen):
        from src.app_scraping.pipeline_cases import CaseVersion
        self.case_requests.append(screen.case_number)
        uid = store.ledger.scope.case_uid(screen.case_number)
        base = store.ledger.root / "cases" / uid
        return CaseVersion(uid, screen.case_number, f"capture-{screen.case_number}", "ocr-version",
                           str(base / "captures" / "capture"), str(base / "ocr" / "ocr-version"))

    def next(self, screen):
        if screen.number in self.turns or not self.observe().answered:
            raise AssertionError("sent duplicate or unsafe turn")
        self.turns.append(screen.number)
        self.index += 1


class StateTests(unittest.TestCase):
    def setUp(self):
        self.scope = Scope("bank", "2026", "all")

    def run_session(self, root, driver, mode="type1", fault=None, stop=2):
        settings = {"reserve_mib": 0, **({"fault": fault} if fault else {})}
        session = Session(root, self.scope, mode, "session", driver, **settings)
        try:
            return session.run(stop)
        finally:
            session.close()

    def test_all_action_and_publication_crash_boundaries(self):
        points = ("before_answer_intent", "after_answer_intent", "before_answer_click", "after_answer_click",
                  "before_capture_publish", "after_capture_publish", "before_ocr_publish", "after_ocr_publish",
                  "before_next_intent", "after_next_intent", "before_next_click", "after_next_click")
        for point in points:
            with self.subTest(point=point), TemporaryDirectory() as directory:
                root, driver = Path(directory), Driver(self.scope)
                with self.assertRaises(Crash):
                    self.run_session(root, driver, fault=interruption(point))
                result = self.run_session(root, driver)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(driver.answers, [1, 2])
                self.assertEqual(driver.turns, [1])
                self.assertEqual(driver.recognitions, [1, 2] if point != "before_ocr_publish" else [1, 1, 2])
                path = root / "bank/2026/type1/questions"
                self.assertEqual(len(list(path.glob("*/result/question.json"))), 2)
                self.assertEqual(list(path.rglob("*.stage-*")), [])

    def test_uncertain_answer_and_next_are_not_reissued(self):
        for action in ("answer", "next"):
            with self.subTest(action=action), TemporaryDirectory() as directory:
                root, driver = Path(directory), Driver(self.scope)
                with self.assertRaises(Crash):
                    self.run_session(root, driver, fault=interruption(f"before_{action}_click"))
                driver.proof = False
                with self.assertRaisesRegex(Pause, "unresolved"):
                    self.run_session(root, driver)
                self.assertEqual(driver.answers, [] if action == "answer" else [1])
                self.assertEqual(driver.turns, [])

    def test_mixed_route_keeps_actual_counter_but_independent_ledgers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            driver = Driver(self.scope, ("type1", "type2", "type1"))
            self.assertEqual(self.run_session(root, driver, mode="auto", stop=3)["status"], "completed")
            self.assertEqual(driver.turns, [1, 2])
            for kind, wanted in (("type1", [1, 3]), ("type2", [2])):
                ledger = Ledger(root, self.scope, kind)
                try:
                    seen = sorted(json.loads(row["evidence"])["number"] for row in ledger.ready())
                    self.assertEqual(seen, wanted)
                finally:
                    ledger.close()

    def test_independent_handoff_does_not_answer_other_kind(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            driver = Driver(self.scope, ("type1", "type2"))
            self.assertEqual(self.run_session(root, driver)["status"], "handoff")
            self.assertEqual(driver.answers, [1])
            self.assertFalse((root / "bank/2026/type2").exists())

    def test_same_case_then_new_case_bound_separately(self):
        with TemporaryDirectory() as directory:
            root, driver = Path(directory), Driver(self.scope, ("type2", "type2", "type2"))
            self.run_session(root, driver, mode="type2", stop=3)
            self.assertEqual(driver.case_requests, ["1", "1", "2"])
            ledger = Ledger(root, self.scope, "type2")
            try:
                cases = {json.loads(row["evidence"])["number"]: json.loads(row["case_ref"])["uid"] for row in ledger.ready()}
                self.assertEqual(cases[1], cases[2])
                self.assertNotEqual(cases[2], cases[3])
            finally:
                ledger.close()

    def test_counter_jump_stops_and_uses_bank_scoped_ids(self):
        with TemporaryDirectory() as directory:
            root, driver = Path(directory), Driver(self.scope, numbers=[1, 3])
            with self.assertRaisesRegex(Pause, "next question"):
                self.run_session(root, driver, stop=3)
            self.assertEqual(driver.answers, [1])
        other = Scope("other", "2026", "all")
        self.assertNotEqual(self.scope.question_uid("type1", 1), other.question_uid("type1", 1))
        self.assertNotEqual(self.scope.case_uid("1"), other.case_uid("1"))
        self.assertEqual(self.scope.question_uid("type1", 1, "source"), self.scope.question_uid("type1", 9, "source"))

    def test_exports_reconcile_after_publish_and_do_not_duplicate_rows(self):
        for point in ("before_export_publish", "after_export_publish"):
            with self.subTest(point=point), TemporaryDirectory() as directory:
                root = Path(directory)
                self.run_session(root, Driver(self.scope))
                ledger = Ledger(root, self.scope, "type1")
                try:
                    def output(path, records, review):
                        (path / "questions.csv").write_text("\n".join(row["uid"] for row in records))
                    with patch("src.app_scraping.type2_excel.export_type1", side_effect=output) as write:
                        with self.assertRaises(Crash):
                            export_mode(ledger, reserve_mib=0, fault=interruption(point))
                        first = export_mode(ledger, reserve_mib=0)
                        self.assertEqual(first, export_mode(ledger, reserve_mib=0))
                        self.assertEqual(write.call_count, 1 if point == "after_export_publish" else 2)
                    csv = (first[0] / "questions.csv").read_text().splitlines()
                    self.assertEqual(len(set(csv)), 2)
                    self.assertTrue(all(row["state"] == "exported" for row in ledger.ready()))
                finally:
                    ledger.close()

    def test_resource_gate_and_diagnostic_quota(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            d = Driver(self.scope)
            session = Session(root, self.scope, "type1", "session", d, diagnostic_files=1)
            try:
                for _ in range(2):
                    with patch("src.app_scraping.unified_pipeline.check_space", side_effect=Pause("disk full")), self.assertRaises(Pause):
                        session.run(2)
                self.assertFalse(d.answers)
                self.assertEqual(len(list(root.glob("bank/2026/type1/diagnostics/*.json"))), 1)
            finally:
                session.close()

    def test_preexisting_answer_is_captured_without_a_second_click(self):
        with TemporaryDirectory() as directory:
            root, driver = Path(directory), Driver(self.scope)
            driver.answers.append(1)
            with patch.object(driver, "answer", side_effect=AssertionError("unexpected answer")) as click:
                result = self.run_session(root, driver, stop=1)
            click.assert_not_called()
            self.assertTrue(result["screen"]["answered"])
            self.assertEqual(driver.recognitions, [1])

    def test_background_thread_cannot_invoke_driver_ui(self):
        with TemporaryDirectory() as directory:
            root, driver = Path(directory), Driver(self.scope)
            session = Session(root, self.scope, "type1", "session", driver)
            errors = []
            def worker():
                try:
                    session.ui("observe")
                except Pause as error:
                    errors.append(str(error))
            thread = Thread(target=worker)
            thread.start()
            thread.join()
            self.assertEqual(errors, ["UI operation requested by a background thread"])


class CaseAndRiskTests(unittest.TestCase):
    def test_case_cache_lifecycle(self):
        with TemporaryDirectory() as directory:
            ledger = Ledger(Path(directory), Scope("bank", "v1", "case"), "type2")
            try:
                calls = []
                detection = Detection("type2", number="1", name=NAME, card_title=NAME)
                def cold(work, previous):
                    calls.append(("capture", bool(previous)))
                    return CASE
                def ocr(cache):
                    calls.append(("ocr", cache.name))
                    return read_json(OCR / "ocr.json")
                store = Cases(ledger, recognize=ocr)
                # Cold cache and a supplied valid OCR, then a complete cache hit.
                first = store.resolve(detection, cold, OCR)
                self.assertEqual(store.resolve(detection, cold), first)
                self.assertEqual(calls, [("capture", False)])
                # Existing capture, strategy without OCR.
                missing_ocr = Cases(ledger, "another-policy", recognize=ocr)
                second = missing_ocr.resolve(detection, cold)
                self.assertEqual(calls[-1][0], "ocr")
                self.assertEqual(second.capture, first.capture)
                # Damaged OCR remains intact while a separate version is published.
                bad = Path(first.ocr_dir) / "ocr.json"
                bad.write_text("{}")
                recovered = store.resolve(detection, cold)
                self.assertNotEqual(first.ocr, recovered.ocr)
                self.assertEqual(bad.read_text(), "{}")
                # Damaged capture is repaired via the callback with the prior version.
                bad_page = Path(first.capture_dir) / "pages/page-002/page.png"
                bad_page.write_bytes(b"damaged")
                repaired = store.resolve(detection, cold)
                self.assertIn(("capture", True), calls)
                self.assertNotEqual(repaired.capture, first.capture)
                self.assertEqual(bad_page.read_bytes(), b"damaged")
                with self.assertRaisesRegex(Pause, "identity conflict"):
                    store.resolve(Detection("type2", number="1", name="不同個案", card_title="不同個案"), cold)
            finally:
                ledger.close()

    def test_real_low_confidence_stems_remain_in_review_after_high_field_confidence(self):
        for number in (3, 4):
            path = STAGE_C / f"question-{number:03}"
            source = path / "question.json"
            original = file_hash(source)
            result = read_json(source)
            stages = type2_passes(result, read_json(path / "run.json"),
                                  read_json(path / "before-ocr.json"), read_json(path / "after-ocr.json"))
            risk = summarize(stages, result["needs_review"])
            self.assertTrue(any(note["field"] == "test_content" and note.get("confidence") == .5
                                for note in risk["needs_review"]))
            self.assertFalse(any(note["code"] == "stat_badge_excluded" for note in risk["needs_review"]))
            self.assertTrue(any(note["code"] == "stat_badge_excluded" for note in risk["audit_events"]))
            self.assertEqual(file_hash(source), original)

    def test_whitespace_only_is_ignored_and_significant_punctuation_is_not(self):
        readings = {"stem": {"before": [{"text": "甲 乙\n12%"}], "fields": [{"text": "甲乙12%"}]}}
        self.assertEqual(summarize(readings)["needs_review"], [])
        changed = copy.deepcopy(readings)
        changed["stem"]["fields"][0]["text"] = "甲乙12"
        self.assertEqual(summarize(changed)["needs_review"][0]["code"], "ocr_readings_differ")

    def test_oversize_cell_retains_complete_external_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            value = "股" * 40000
            mark, status = cell_text(value, root, "overflow/test.txt")
            self.assertEqual(status, "external")
            self.assertIn("overflow/test.txt", mark)
            self.assertEqual((root / "overflow/test.txt").read_text(), value)


if __name__ == "__main__":
    unittest.main()
