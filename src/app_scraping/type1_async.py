"""Durable Type 1 OCR scheduling. The UI owner also owns all commits."""

import logging
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread, get_ident
from time import monotonic

from .atomic_files import atomic_json
from .pipeline_state import COMPLETE, Pause, check_space, file_hash, lock, verify_bundle
from .type1_recovery import describe_failure
from .unified_pipeline import QuestionStructureError, Screen, Session, encode, read_field, validate_question


PENDING = ("capture_saved", "ocr_pending", "ocr_complete")
LOG = logging.getLogger(__name__)


def write_deferred_report(ledger):
    rows = ledger.db.execute(
        """SELECT q.uid, json_extract(q.evidence,'$.number') AS number, q.capture,
                  d.capture_commit, d.failure, d.attempts
           FROM type1_ocr_deferred d JOIN questions q ON q.uid = d.uid
           WHERE q.state = 'ocr_pending' AND json_extract(q.evidence,'$.scope.sequence_id') = ?
           ORDER BY number""", (ledger.scope.sequence_id,))
    deferred = [{**dict(row), "failure": read_field(row, "failure")} for row in rows]
    path = ledger.root / f"ocr-deferred-{ledger.scope.sequence_id}.json"
    if deferred or path.is_file():
        atomic_json(path, {"sequence_id": ledger.scope.sequence_id, "deferred": deferred})
    return path, deferred


class OCRWorker:
    POLL_SECONDS = .1

    def __init__(self, factory, timeout):
        self.factory, self.timeout = factory, timeout
        self.tasks, self.results = Queue(1), Queue(1)
        self.ready, self.stop = Event(), Event()
        self.error = None
        self.thread = Thread(target=self.work, name="type1-vision-ocr", daemon=True)

    def work(self):
        try:
            recognize = self.factory()
            self.ready.set()
            while not self.stop.is_set():
                try:
                    capture, screen = self.tasks.get(timeout=self.POLL_SECONDS)
                except Empty:
                    continue
                if self.stop.is_set():
                    return
                started = monotonic()
                result = recognize(capture, screen)
                self.results.put_nowait((screen, result, monotonic() - started))
        except BaseException as error:
            self.error = error
        finally:
            self.ready.set()

    def check(self):
        if self.error is not None:
            raise Pause(f"Type 1 OCR worker failed: {self.error}") from self.error
        if not self.thread.is_alive():
            raise Pause("Type 1 OCR worker stopped")

    def start(self):
        self.thread.start()
        deadline = monotonic() + self.timeout
        while not self.ready.wait(self.POLL_SECONDS):
            if monotonic() >= deadline:
                raise Pause("Type 1 OCR worker initialization timed out")
        self.check()

    def close(self):
        self.stop.set()
        # A stuck native request cannot publish anything after the owner exits.
        if self.thread.ident is not None:
            self.thread.join(self.POLL_SECONDS)


class Type1AsyncSession(Session):
    def __init__(self, root, scope, mode, run_id, driver, *, ocr_factory, validate_capture,
                 verify_capture_content=None, queue_limit=20, ocr_timeout=60, **kwargs):
        if mode != "type1" or queue_limit < 1 or ocr_timeout <= 0:
            raise Pause("asynchronous OCR requires explicit Type 1 mode and positive limits")
        super().__init__(root, scope, mode, run_id, driver, **kwargs)
        self.validate_capture = validate_capture
        self.verify_capture_content = verify_capture_content
        self.queue_limit = queue_limit
        self.worker = OCRWorker(ocr_factory, ocr_timeout)
        self.active = None
        self.stop_at = None
        self.queue_peak = 0
        self.backpressure_seconds = 0.
        self.ocr_times = {}
        self.committed_captures = {}
        self.retry_deferred = False
        self.offline_attempts = set()

    def pending(self, ledger):
        rows = ledger.db.execute(
            "SELECT q.*, d.capture_commit AS deferred_commit FROM questions q "
            "LEFT JOIN type1_ocr_deferred d ON d.uid = q.uid "
            "WHERE state IN ('capture_saved','ocr_pending','ocr_complete') "
            "AND json_extract(evidence,'$.scope.sequence_id') = ? "
            "AND (? IS NULL OR json_extract(evidence,'$.number') <= ?) "
            "AND (d.uid IS NULL OR ?) ORDER BY json_extract(evidence,'$.number'), q.uid",
            (self.scope.sequence_id, self.stop_at, self.stop_at, self.retry_deferred),
        ).fetchall()
        return [row for row in rows if row["uid"] not in self.offline_attempts]

    def defer_ocr(self, ledger, screen, result):
        row = ledger.question(screen.uid)
        capture = Path(row["capture"])
        if capture != ledger.root / "questions" / screen.uid / "capture":
            raise Pause("Type 1 deferred capture path does not match its question")
        verify_bundle(capture, {"uid": screen.uid})
        self.validate_capture(capture, screen)
        action = ledger.operation(screen.uid, "answer")
        resolved = read_field(action, "resolved") if action is not None else None
        if resolved is None:
            raise Pause("Type 1 OCR cannot be deferred without a confirmed answer")
        answered = Screen.decode(resolved).validate(self.scope)
        if not answered.answered or not screen.same_question(answered) or self.verify_capture_content is None:
            raise Pause("Type 1 OCR cannot be deferred without verified capture evidence")
        self.verify_capture_content(capture, screen)
        failure = describe_failure(result)
        marker = file_hash(capture / "commit.json")
        with ledger.db:
            ledger.db.execute(
                """INSERT INTO type1_ocr_deferred(uid, capture_commit, failure, attempts) VALUES (?, ?, ?, 1)
                   ON CONFLICT(uid) DO UPDATE SET failure = excluded.failure, attempts = attempts + 1""",
                (screen.uid, marker, encode(failure)))
        LOG.warning("Type 1 question %d deferred for offline OCR (%s)", screen.number, failure["category"])

    @staticmethod
    def deferred_commit(ledger, screen):
        entry = ledger.db.execute("SELECT capture_commit FROM type1_ocr_deferred WHERE uid = ?",
                                  (screen.uid,)).fetchone()
        return entry["capture_commit"] if entry is not None else None

    @staticmethod
    def no_recompute(*_args):
        raise Pause("published Type 1 OCR result cannot be recovered without its artifact")

    def pump(self, ledger):
        self.worker.check()
        if self.active is not None:
            active, started = self.active
            try:
                screen, result, elapsed = self.worker.results.get_nowait()
            except Empty:
                if monotonic() - started >= self.worker.timeout:
                    raise Pause(f"Type 1 OCR timed out on question {active.number}; capture remains pending")
                return
            if screen != active or ledger.question(screen.uid)["state"] != "ocr_pending":
                raise Pause("Type 1 OCR result did not match the active durable task")
            if (result.get("number"), result.get("total")) != (screen.number, screen.total):
                raise Pause("Type 1 OCR result question counter changed")
            try:
                validate_question(screen, result)
            except QuestionStructureError:
                self.defer_ocr(ledger, screen, result)
            else:
                self.finish_ocr(ledger, screen, lambda *_: result, self.validate_capture)
                if self.retry_deferred:
                    with ledger.db:
                        ledger.db.execute("DELETE FROM type1_ocr_deferred WHERE uid = ?", (screen.uid,))
            self.ocr_times[screen.number] = elapsed
            self.active = None

        for row in self.pending(ledger):
            screen = Screen.decode(read_field(row, "evidence")).validate(self.scope)
            if row["uid"] != screen.uid or screen.kind != "type1" or not row["capture"]:
                raise Pause("durable Type 1 OCR task identity is invalid")
            capture = Path(row["capture"])
            check_space(ledger.root, self.reserve_mib)
            verify_bundle(capture, {"uid": screen.uid})
            if row["deferred_commit"] and row["deferred_commit"] != file_hash(capture / "commit.json"):
                raise Pause("Type 1 deferred capture commit changed")
            if row["state"] == "capture_saved":
                self.validate_capture(capture, screen)
                ledger.advance(screen.uid, "ocr_pending")
            if row["state"] == "ocr_complete" or (capture.parent / "result").exists():
                self.finish_ocr(ledger, screen, self.no_recompute, self.validate_capture)
                continue
            self.validate_capture(capture, screen)
            self.active = screen, monotonic()
            if self.retry_deferred:
                self.offline_attempts.add(screen.uid)
            self.worker.tasks.put_nowait((capture, screen))
            break

    def wait_for_progress(self, ledger):
        self.worker.stop.wait(self.worker.POLL_SECONDS)
        self.pump(ledger)

    def ui(self, method, *args):
        if get_ident() == self.owner and method in ("observe", "capture"):
            self.pump(self.ledger("type1"))
        return super().ui(method, *args)

    def question(self, ledger, screen):
        row = ledger.question(screen.uid)
        if (row is None or row["state"] not in (*PENDING, *COMPLETE)) and len(self.pending(ledger)) >= self.queue_limit:
            started = monotonic()
            while len(self.pending(ledger)) >= self.queue_limit:
                self.wait_for_progress(ledger)
            self.backpressure_seconds += monotonic() - started
        return super().question(ledger, screen)

    def finish_question(self, ledger, screen, state):
        if state == "capture_saved":
            row = ledger.question(screen.uid)
            capture = Path(row["capture"])
            verify_bundle(capture, {"uid": screen.uid})
            ledger.advance(screen.uid, "ocr_pending")
            metadata = capture / "originals" / "metadata.json"
            timestamp = metadata if metadata.is_file() else capture / "commit.json"
            self.committed_captures[screen.number] = timestamp.stat().st_mtime_ns
        elif state not in (*PENDING, *COMPLETE):
            raise Pause("Type 1 capture has not been committed")
        elif state in COMPLETE:
            self.finish_ocr(ledger, screen, self.no_recompute, self.validate_capture)
        self.queue_peak = max(self.queue_peak, len(self.pending(ledger)))
        self.pump(ledger)

    def can_turn(self, ledger, screen):
        self.pump(ledger)
        row = ledger.question(screen.uid)
        if row["state"] not in ("ocr_pending", *COMPLETE):
            return False
        capture = Path(row["capture"])
        verify_bundle(capture, {"uid": screen.uid})
        if row["state"] == "ocr_pending":
            marker = self.deferred_commit(ledger, screen)
            if marker is not None and marker != file_hash(capture / "commit.json"):
                raise Pause("Type 1 deferred capture commit changed")
        return True

    def verify_stopped_result(self, ledger, screen):
        if ledger.question(screen.uid)["state"] in PENDING:
            self.drain(ledger)
        if (ledger.question(screen.uid)["state"] == "ocr_pending"
                and self.deferred_commit(ledger, screen) is not None and self.can_turn(ledger, screen)):
            return
        super().verify_stopped_result(ledger, screen)

    def drain(self, ledger):
        self.pump(ledger)
        while self.active is not None or self.pending(ledger):
            self.wait_for_progress(ledger)

    def run_with_worker(self, run=None):
        ledger = self.ledger("type1")
        with lock(ledger.root / ".export.lock"):
            started = monotonic()
            try:
                self.queue_peak = len(self.pending(ledger))
                self.worker.start()
                result = run() if run is not None else {"status": "completed"}
                draining = monotonic()
                self.drain(ledger)
                report, deferred = write_deferred_report(ledger)
                return {**result, "ocr_pipeline": {
                    "queue_limit": self.queue_limit, "peak_unfinished": self.queue_peak,
                    "backpressure_seconds": round(self.backpressure_seconds, 6),
                    "ocr_seconds_by_question": {key: round(value, 6) for key, value in self.ocr_times.items()},
                    "capture_metadata_mtime_ns_by_question": self.committed_captures,
                    "live_or_drain_seconds": round(monotonic() - started, 6),
                    "final_drain_seconds": round(monotonic() - draining, 6),
                    "deferred_count": len(deferred),
                    "deferred_questions": [row["number"] for row in deferred],
                    "deferred_report": str(report) if deferred else None,
                }}
            except KeyboardInterrupt as error:
                raise Pause("Type 1 interrupted; saved captures remain available for resume or drain-ocr") from error
            finally:
                self.worker.close()

    def run_locked(self, stop_at):
        self.stop_at = stop_at
        run_ui = super().run_locked
        return self.run_with_worker(lambda: run_ui(stop_at))

    def drain_only(self):
        with lock(self.root.resolve() / ".ui.lock"):
            self.retry_deferred = True
            return self.run_with_worker()
