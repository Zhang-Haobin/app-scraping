from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
import unittest
from unittest.mock import patch

from src.app_scraping.pipeline_state import Ledger, Pause, Scope, question_counts, read_json
from test_unified_pipeline import Crash, Driver, interruption
from src.app_scraping.type1_async import Type1AsyncSession
from src.app_scraping.type2_excel import export_mode
from src.app_scraping.unified_pipeline import Session


class NoUI:
    trial = None

    def __getattr__(self, name):
        raise AssertionError(f"offline check attempted UI {name}")


class AsyncType1Tests(unittest.TestCase):
    def setUp(self):
        self.scope = Scope("bank", "edition", "sequence")
        self.owner = get_ident()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.driver = Driver(self.scope, ("type1",) * 3)

    def session(self, *, recognize=None, driver=None, **kwargs):
        def factory():
            self.assertNotEqual(get_ident(), self.owner)
            return recognize or (lambda capture, screen: self.driver.recognize(capture, screen, None))

        session = Type1AsyncSession(self.root, self.scope, "type1", "pilot", driver or self.driver,
                                    ocr_factory=factory, validate_capture=self.driver.validate_capture,
                                    reserve_mib=0, **kwargs)
        self.addCleanup(session.close)
        return session

    def test_next_can_run_while_ocr_is_busy_and_queue_limit_blocks_next_answer(self):
        started, release = Event(), Event()
        self.addCleanup(release.set)
        original_next = self.driver.next

        def recognize(path, screen):
            if screen.number == 1:
                started.set()
                if not release.wait(2):
                    raise AssertionError("producer never reached backpressure")
            return self.driver.recognize(path, screen, None)

        def turn(screen):
            self.assertEqual(get_ident(), self.owner)
            if screen.number == 1:
                self.assertTrue(started.wait(1))
                self.assertFalse(release.is_set())
                self.assertEqual(self.driver.recognitions, [])
            original_next(screen)

        self.driver.next = turn
        session = self.session(recognize=recognize, queue_limit=1)
        wait = session.wait_for_progress

        def unstick(ledger):
            if not release.is_set():
                self.assertEqual(self.driver.answers, [1])
                self.assertEqual(self.driver.turns, [1])
                self.assertEqual(len(session.pending(ledger)), 1)
                release.set()
            wait(ledger)

        with patch.object(session, "wait_for_progress", side_effect=unstick):
            result = session.run(3)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["ocr_pipeline"]["peak_unfinished"], 1)
        self.assertEqual(self.driver.answers, [1, 2, 3])
        self.assertEqual(self.driver.turns, [1, 2])
        self.assertEqual(self.driver.recognitions, [1, 2, 3])

    def test_resume_after_turn_without_repeating_answer_or_export(self):
        fired = Event()
        self.addCleanup(fired.set)

        def recognize(*_args):
            fired.wait(2)
            raise AssertionError("interrupted worker must never publish")

        first = self.session(recognize=recognize, fault=interruption("after_next_click"))
        with self.assertRaises(Crash):
            first.run(3)
        ledger = first.ledger("type1")
        self.assertEqual(question_counts(ledger.db, self.scope)["ocr_pending_question_count"], 1)
        self.assertEqual(self.driver.answers, [1])
        self.assertEqual(self.driver.turns, [1])
        fired.set()
        self.assertEqual(self.session().run(3)["status"], "completed")
        self.assertEqual(self.driver.answers, [1, 2, 3])
        self.assertEqual(self.driver.turns, [1, 2])
        with patch("src.app_scraping.type2_excel.export_type1", side_effect=lambda out, *_: (out / "csv").write_text("rows")) as writer:
            self.assertEqual(export_mode(ledger, reserve_mib=0), export_mode(ledger, reserve_mib=0))
        self.assertEqual(writer.call_count, 1)
        self.assertEqual(question_counts(ledger.db, self.scope), {
            "captured_question_count": 3, "ocr_completed_question_count": 3, "ocr_pending_question_count": 0,
            "export_pending_question_count": 0, "exported_question_count": 3})

    def test_published_ocr_is_reconciled_without_recomputing(self):
        first = self.session(fault=interruption("after_ocr_publish"))
        with self.assertRaises(Crash):
            first.run(3)
        self.assertEqual(self.session().run(3)["status"], "completed")
        self.assertEqual(self.driver.recognitions, [1, 2, 3])
        self.assertEqual(self.driver.answers, [1, 2, 3])

    def test_worker_failure_pauses_leaves_a_durable_task_and_allows_offline_drain(self):
        def broken(*_args):
            raise ValueError("Vision failed")

        first = self.session(recognize=broken, queue_limit=1)
        with self.assertRaisesRegex(Pause, "Vision failed"):
            first.run(3)
        ledger = first.ledger("type1")
        self.assertEqual(self.driver.answers, [1])
        self.assertEqual(question_counts(ledger.db, self.scope)["ocr_pending_question_count"], 1)
        original_actions = self.driver.answers.copy(), self.driver.turns.copy()

        self.assertEqual(self.session(driver=NoUI()).drain_only()["status"], "completed")
        self.assertEqual((self.driver.answers, self.driver.turns), original_actions)
        self.assertEqual(question_counts(ledger.db, self.scope)["export_pending_question_count"], 1)

    def test_verified_failure_defers_once_and_excludes_it_from_csv_until_recovered(self):
        attempts = []
        capture_checks = []

        def verify(capture, screen):
            self.assertTrue(capture.joinpath("commit.json").is_file())
            capture_checks.append(screen.number)

        def recognize(capture, screen):
            attempts.append(screen.number)
            result = self.driver.recognize(capture, screen, None)
            if screen.number in (1, 3):
                result["explanation"] = None
                result["legacy_metadata"] = {
                    "stitch": None, "attempts": {"per_image": {"status": "layout_unconfirmed"}},
                    "notes": [{"code": "stitch_failed"}],
                }
            return result

        live = self.session(recognize=recognize, verify_capture_content=verify, queue_limit=1)
        result = live.run(3)
        self.assertEqual(result["ocr_pipeline"]["deferred_questions"], [1, 3])
        report = Path(result["ocr_pipeline"]["deferred_report"])
        ledger = live.ledger("type1")
        self.assertEqual([entry["failure"]["category"] for entry in read_json(report)["deferred"]],
                         ["stitch_failed", "stitch_failed"])
        self.assertEqual(self.driver.answers, [1, 2, 3])
        self.assertEqual(self.driver.turns, [1, 2])
        self.assertEqual(attempts, [1, 2, 3])
        self.assertEqual(capture_checks, [1, 3])

        checkpoint = self.session(verify_capture_content=verify, driver=NoUI(),
                                  recognize=lambda *_: self.fail("live resume retried deferred OCR"))
        self.assertTrue(checkpoint.run(3)["reused_completed_checkpoint"])
        self.assertEqual(attempts, [1, 2, 3])

        exported = []

        def export(out, rows, _review):
            exported.append([row["number"] for row in rows])
            (out / "csv").write_text("verified")

        with patch("src.app_scraping.type2_excel.export_type1", side_effect=export):
            self.assertEqual(export_mode(ledger, reserve_mib=0), export_mode(ledger, reserve_mib=0))
            retry = self.session(recognize=recognize, verify_capture_content=verify, driver=NoUI()).drain_only()
            self.assertEqual(retry["ocr_pipeline"]["deferred_questions"], [1, 3])
            self.assertEqual(attempts, [1, 2, 3, 1, 3])
            self.assertEqual([row["attempts"] for row in read_json(report)["deferred"]], [2, 2])
            recovered = self.session(verify_capture_content=verify, driver=NoUI()).drain_only()
            self.assertEqual(recovered["ocr_pipeline"]["deferred_count"], 0)
            self.assertEqual(read_json(report)["deferred"], [])
            export_mode(ledger, reserve_mib=0)
        self.assertEqual(exported, [[2], [1, 3]])
        self.assertEqual(self.driver.answers, [1, 2, 3])
        self.assertEqual(self.driver.turns, [1, 2])

    def test_structural_failure_cannot_defer_an_incomplete_capture(self):
        def recognize(path, screen):
            value = self.driver.recognize(path, screen, None)
            value["answer"] = None
            return value

        def incomplete(*_):
            raise Pause("explanation capture is incomplete")

        live = self.session(recognize=recognize, verify_capture_content=incomplete)
        with self.assertRaisesRegex(Pause, "explanation capture is incomplete"):
            live.run(1)
        ledger = live.ledger("type1")
        self.assertEqual(ledger.db.execute("SELECT count(*) FROM type1_ocr_deferred").fetchone()[0], 0)
        self.assertEqual(self.driver.answers, [1])
        self.assertEqual(self.driver.turns, [])

    def test_stalled_worker_cannot_commit_late(self):
        release = Event()
        self.addCleanup(release.set)

        def stuck(path, screen):
            release.wait(2)
            return self.driver.recognize(path, screen, None)

        session = self.session(recognize=stuck, queue_limit=1, ocr_timeout=.03)
        with self.assertRaisesRegex(Pause, "timed out"):
            session.run(3)
        release.set()
        session.worker.thread.join(1)
        self.assertFalse(session.worker.thread.is_alive())
        self.assertEqual(list(self.root.rglob("result/question.json")), [])

    def test_tampered_capture_is_rejected_before_offline_ocr(self):
        release = Event()
        self.addCleanup(release.set)
        first = self.session(recognize=lambda *_: release.wait(2),
                             fault=interruption("before_next_click"))
        with self.assertRaises(Crash):
            first.run(3)
        release.set()
        next(self.root.rglob("capture/evidence")).write_text("tampered")
        with self.assertRaisesRegex(Pause, "commit verification"):
            self.session().drain_only()

    def test_counter_mismatch_prevents_answering_skipped_question(self):
        self.driver = Driver(self.scope, numbers=[1, 3])
        with self.assertRaisesRegex(Pause, "next question"):
            self.session().run(3)
        self.assertEqual(self.driver.answers, [1])

    def test_keyboard_interrupt_keeps_capture_and_does_not_send_next(self):
        release = Event()
        self.addCleanup(release.set)

        def interrupt(point):
            if point == "before_next_click":
                raise KeyboardInterrupt

        session = self.session(recognize=lambda *_: release.wait(2), fault=interrupt)
        with self.assertRaisesRegex(Pause, "interrupted"):
            session.run(3)
        release.set()
        self.assertEqual(self.driver.turns, [])
        self.assertEqual(question_counts(session.ledger("type1").db, self.scope)["ocr_pending_question_count"], 1)
        self.assertEqual(self.session().drain_only()["status"], "completed")

    def test_stopped_checkpoint_reuses_verified_artifacts_without_ui_or_ocr(self):
        self.session().run(3)
        sync = Session(self.root, self.scope, "type1", "pilot", NoUI(), reserve_mib=0)
        self.addCleanup(sync.close)

        def unexpected_ocr(*_args):
            raise AssertionError("completed checkpoint triggered OCR")

        for session in (sync, self.session(driver=NoUI(), recognize=unexpected_ocr)):
            result = session.run(3)
            self.assertTrue(result["reused_completed_checkpoint"])
            self.assertEqual(result["count"], 0)
            self.assertEqual(result["screen"]["number"], 3)
        self.assertEqual(self.driver.answers, [1, 2, 3])
        self.assertEqual(self.driver.turns, [1, 2])
        self.assertEqual(self.driver.recognitions, [1, 2, 3])

    def test_stopped_async_checkpoint_can_finish_pending_ocr_without_ui(self):
        release = Event()
        self.addCleanup(release.set)

        def recognize(path, screen):
            if screen.number == 3:
                release.wait(2)
            return self.driver.recognize(path, screen, None)

        first = self.session(recognize=recognize)
        with patch.object(first, "drain", side_effect=KeyboardInterrupt):
            with self.assertRaisesRegex(Pause, "interrupted"):
                first.run(3)
        self.assertEqual(first.ledger("type1").cursor("pilot")["status"], "stopped")
        sync = Session(self.root, self.scope, "type1", "pilot", NoUI(), reserve_mib=0)
        self.addCleanup(sync.close)
        with self.assertRaisesRegex(Pause, "unfinished OCR"):
            sync.run(3)
        release.set()
        self.assertTrue(self.session(driver=NoUI()).run(3)["reused_completed_checkpoint"])
        self.assertEqual(question_counts(first.ledger("type1").db, self.scope)["ocr_pending_question_count"], 0)
        self.assertEqual(self.driver.answers, [1, 2, 3])
        self.assertEqual(self.driver.turns, [1, 2])

    def test_stopped_checkpoint_rejects_changed_stop_or_tampered_result(self):
        self.session().run(3)
        sync = Session(self.root, self.scope, "type1", "pilot", NoUI(), reserve_mib=0)
        self.addCleanup(sync.close)
        with self.assertRaisesRegex(Pause, "requested stop"):
            sync.run(4)
        ledger = sync.ledger("type1")
        result_path = Path(ledger.question(self.scope.question_uid("type1", 3))["result"])
        (result_path / "question.md").write_text("tampered")
        with self.assertRaisesRegex(Pause, "commit verification"):
            sync.run(3)

    def test_serial_and_async_output_match(self):
        serial_root = self.root / "serial"
        serial_driver = Driver(self.scope, ("type1",) * 3)
        serial = Session(serial_root, self.scope, "type1", "serial", serial_driver, reserve_mib=0)
        self.addCleanup(serial.close)
        serial.run(3)
        asynchronous = self.root / "async"
        self.root = asynchronous
        self.session().run(3)
        by_number = lambda base: sorted((read_json(path) for path in base.rglob("result/question.json")),
                                        key=lambda question: question["number"])
        self.assertEqual(by_number(serial_root), by_number(asynchronous))


if __name__ == "__main__":
    unittest.main()
