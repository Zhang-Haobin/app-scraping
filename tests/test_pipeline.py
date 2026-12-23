"""Fault injection for the disk checkpoints and single-worker lifecycle."""

from contextlib import ExitStack, nullcontext
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.app_scraping.atomic_files import atomic_json
from src.app_scraping import pipeline
from src.app_scraping.practice_trial import Trial, collect_trial
from src.app_scraping.question_ocr import empty_record


class PipelineTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.captures = self.root / "capture"
        self.captures.mkdir()
        self.output = self.root / "ocr"
        self.calls = []
        stack.enter_context(patch("src.app_scraping.pipeline.objc.autorelease_pool", side_effect=nullcontext))
        stack.enter_context(patch("src.app_scraping.pipeline.make_request"))
        pipeline.make_request.return_value.revision.return_value = 3
        stack.enter_context(patch("src.app_scraping.pipeline.load_templates"))
        stack.enter_context(patch("src.app_scraping.pipeline.process_question", side_effect=self.recognize))

    def capture(self, sequence, *, commit=True, second_frame=False):
        folder = self.captures / f"question-{sequence:03d}"
        folder.mkdir()
        images = ["01.png", "02.png"] if second_frame else ["01.png"]
        for name in images:
            (folder / name).touch()
        metadata = {
            "sequence": sequence, "capture_complete": True, "screenshots": images, "pixel_scale": 2,
            "scroll_pairs": [{"shift_points": 227, "overlap": 0.64912}] if second_frame else [],
            "capture_vision_ms": 12.34,
        }
        if commit:
            atomic_json(folder / "metadata.json", metadata)
        return folder, metadata

    def recognize(self, folder, hints, *args):
        self.calls.append((folder.name, hints))
        record = empty_record()
        record["test_content"] = folder.name
        return record, {
            "question": f"{self.captures.name}/{folder.name}", "status": "complete",
            "screenshots": [], "attempts": {}, "notes": [], "modes": {}, "fallback_attempted": False,
        }

    def run_pipeline(self, producer=None, **options):
        return pipeline.run_pipeline(
            self.captures, self.output, {}, producer or (lambda worker: pipeline.replay_captures(worker, 0, False)),
            reserve_mib=1, max_rss_mib=10000, **options,
        )

    def latest(self):
        return Path(pipeline.read_json(self.output / "latest.json")["export"])

    def reports(self):
        return [pipeline.read_json(path) for path in sorted((self.output / "metrics").glob("*.json"))]

    def test_interruption_drains_and_resume_uses_only_committed_captures(self):
        first = self.capture(1, second_frame=True)
        self.capture(2)
        self.capture(3, commit=False)

        def interrupt(worker):
            worker.submit(*first)
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.run_pipeline(interrupt)
        self.assertEqual(self.calls, [("question-001", (0.649,))])
        self.assertEqual(len(pipeline.read_json(self.latest() / "questions.json")), 1)
        metrics = self.reports()[-1]
        self.assertEqual(metrics["completed_this_run"], 1)
        self.assertEqual(metrics["phase_ms"]["capture_vision_ms"]["mean"], 12.34)

        # A loose temporary file after a crash never counts as a completion.
        (self.output / "items" / ".question-002.json-incomplete").write_text("{")
        final = self.run_pipeline()
        self.assertEqual(self.calls, [("question-001", (0.649,)), ("question-002", ())])
        self.assertEqual(len(pipeline.read_json(final / "questions.json")), 2)
        self.assertEqual(self.reports()[-1]["skipped_existing"], 1)
        self.assertFalse((self.output / "items" / "question-003.json").exists())

    def test_duplicate_and_exception_keep_following_question(self):
        first, bad, third = (self.capture(i) for i in range(1, 4))

        def recognize(folder, *args):
            if folder == bad[0]:
                raise ValueError("injected")
            return self.recognize(folder, *args)

        def produce(worker):
            first_task = pipeline.make_task(*first, None, 2)
            worker.enqueue(first_task)
            worker.enqueue(first_task)
            worker.submit(*bad)
            worker.submit(*third)

        with patch("src.app_scraping.pipeline.process_question", side_effect=recognize), self.assertLogs("estate_scraper"):
            result = self.run_pipeline(produce)
        self.assertEqual([item["test_content"] for item in pipeline.read_json(result / "questions.json")],
                         ["question-001", "question-003"])
        exceptions = pipeline.read_json(result / "exceptions.json")
        self.assertEqual(exceptions[0]["question"], "capture/question-002")
        self.assertEqual(exceptions[0]["notes"][0]["code"], "pipeline_task_failed")
        report = self.reports()[-1]
        self.assertEqual(report["skipped_duplicate"] + report["skipped_existing"], 1)
        self.run_pipeline()
        self.assertEqual(self.reports()[-1]["skipped_existing"], 3)

    def test_resume_resolves_an_archived_capture_path(self):
        self.capture(1)
        self.run_pipeline()
        manifest = self.output / "run.json"
        recorded_path = pipeline.read_json(manifest)["captures"]

        archive = self.root / "archive"
        archive.mkdir()
        archived = self.captures.rename(archive / self.captures.name)
        self.captures.symlink_to(archived, target_is_directory=True)
        self.capture(2)

        self.run_pipeline()
        self.assertEqual(self.calls, [("question-001", ()), ("question-002", ())])
        self.assertEqual(pipeline.read_json(manifest)["captures"], recorded_path)

        other = self.root / "other" / self.captures.name
        other.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "续跑的截图批次"):
            pipeline.run_pipeline(other, self.output, {}, lambda worker: self.fail("must not run"), reserve_mib=1)

    def test_worker_write_failure_unlocks_full_queue_and_resumes(self):
        captured = [self.capture(i) for i in range(1, 24)]
        entered, fail = Event(), Event()

        def failing_write(path, value):
            if path.parent.name == "items":
                entered.set()
                if not fail.wait(5):
                    raise AssertionError("queue did not fill in time")
                raise OSError("injected disk write failure")
            atomic_json(path, value)

        def produce(worker):
            worker.submit(*captured[0])
            self.assertTrue(entered.wait(5))
            for item in captured[1:21]:
                worker.submit(*item)
            self.assertEqual(worker.queue.qsize(), 20)
            fail.set()
            worker.submit(*captured[21])

        with patch("src.app_scraping.pipeline.atomic_json", side_effect=failing_write):
            with self.assertRaisesRegex(RuntimeError, "injected disk write failure"):
                self.run_pipeline(produce)
        self.assertEqual(self.reports()[-1]["queue_peak"], 20)
        self.assertFalse((self.output / "items" / "question-001.json").exists())
        self.run_pipeline()
        self.assertEqual(len(pipeline.read_json(self.latest() / "questions.json")), 23)

    def test_live_but_stalled_worker_does_not_publish_after_stop(self):
        requested = self.capture(1)
        entered, release, returned = Event(), Event(), Event()

        def stalled(folder, *args):
            entered.set()
            try:
                release.wait(5)
                return self.recognize(folder, *args)
            finally:
                returned.set()

        def produce(worker):
            self.worker = worker
            worker.submit(*requested)
            self.assertTrue(entered.wait(5))

        with patch("src.app_scraping.pipeline.process_question", side_effect=stalled):
            try:
                with self.assertRaisesRegex(RuntimeError, "长时间无进展"):
                    self.run_pipeline(produce, stall_seconds=0.25)
            finally:
                release.set()
                self.assertTrue(returned.wait(5))
                self.worker.thread.join(5)
        self.assertFalse((self.output / "items" / "question-001.json").exists())
        self.run_pipeline()
        self.assertEqual(self.reports()[-1]["completed_this_run"], 1)

    def test_locked_directory_refuses_second_runner(self):
        self.output.mkdir()
        with (self.output / ".ocr.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "已有 OCR 进程"):
                self.run_pipeline()

    def test_low_disk_refuses_before_producing(self):
        with patch("src.app_scraping.pipeline.disk_usage", return_value=type("Usage", (), {"free": 0})()):
            with self.assertRaisesRegex(RuntimeError, "可用空间"):
                self.run_pipeline(lambda worker: self.fail("producer must not run"))

    def test_high_memory_refuses_before_producing(self):
        peak = 10_001 * (pipeline.MIB if pipeline.sys.platform == "darwin" else 1024)
        with patch("src.app_scraping.pipeline.resource.getrusage", return_value=SimpleNamespace(ru_maxrss=peak)):
            with self.assertRaisesRegex(RuntimeError, "进程内存峰值"):
                self.run_pipeline(lambda worker: self.fail("producer must not run"))

    def test_capture_commit_precedes_notification_and_next_click(self):
        practice = SimpleNamespace(click=lambda x, y: events.append("click"))
        frame = SimpleNamespace(sx=2, next_button=lambda: (1, 2))
        events = []

        def save(current, content, sequence, folder):
            folder.mkdir()
            (folder / "01.png").touch()
            return frame, 1, []

        def notify(folder, metadata):
            self.assertEqual(pipeline.read_json(folder / "metadata.json"), metadata)
            self.assertEqual(metadata["screenshots"], ["01.png"])
            self.assertTrue(metadata["capture_complete"])
            events.append(f"ready-{metadata['sequence']}")

        with patch("src.app_scraping.practice_trial.Trial") as trial, patch("src.app_scraping.practice_trial.read_optional_counter",
                                                          side_effect=[(1, 2), (2, 2)]):
            trial.return_value.starting_frame.return_value = (frame, None)
            trial.return_value.wait_for_next.return_value = (frame, None)
            trial.return_value.save_question.side_effect = save
            collect_trial(practice, {}, self.captures, None, 2, on_ready=notify)
        self.assertEqual(events, ["ready-1", "click", "ready-2"])

    def test_retained_probe_records_overlap_between_saved_frames(self):
        trial = Trial.__new__(Trial)
        trial.scratch = self.root / "probe.png"
        trial.scratch.touch()
        first = SimpleNamespace(top=0, bottom=100, answered=lambda: True)
        after, end = (SimpleNamespace(top=0, bottom=100) for _ in range(2))
        scrolls = iter([(after, 50), (end, 30)])

        def scroll(previous, distance):
            trial.scratch.touch()
            return next(scrolls)

        trial.scroll_plan = lambda frame: (80, 60)
        trial.scroll_frame = scroll
        folder = self.captures / "question-001"
        with patch("src.app_scraping.practice_trial.Explanation") as explanation:
            explanation.return_value.complete.side_effect = [False, False, True]
            final, images, pairs = trial.save_question(first, None, 1, folder)
        self.assertIs(final, end)
        self.assertEqual(images, 3)
        self.assertEqual(pairs, [{"shift_points": 50, "overlap": 0.5}, {"shift_points": 30, "overlap": 0.7}])

    def test_close_race_drains_final_task(self):
        task = self.capture(1)
        real_queue_get = pipeline.TaskQueue.get
        ready = Event()
        empty_seen = Event()

        def get(queue, *args, **kwargs):
            try:
                return real_queue_get(queue, *args, **kwargs)
            except pipeline.Empty:
                empty_seen.set()
                ready.wait(5)
                raise

        def produce(worker):
            self.assertTrue(empty_seen.wait(5))
            worker.submit(*task)
            worker.closing.set()
            ready.set()

        with patch.object(pipeline.TaskQueue, "get", new=get):
            self.run_pipeline(produce)
        self.assertEqual(self.calls, [("question-001", ())])


if __name__ == "__main__":
    unittest.main()
