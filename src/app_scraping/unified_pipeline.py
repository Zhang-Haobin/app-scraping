"""Unified dispatch and offline replay. Question and case artifacts remain separate."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copy2
import sys
from threading import get_ident

from .atomic_files import atomic_json
from .case_navigation import Detection
from .ocr_risk import summarize, type2_passes
from .pipeline_cases import Cases
from .paths import PROJECT_ROOT
from .pipeline_state import (COMPLETE, KINDS, Ledger, Pause, Scope, check_space, component, file_hash,
                            keep_diagnostic, lock, no_fault, publish, read_json, verify_bundle)


@dataclass(frozen=True)
class Screen:
    scope: Scope
    kind: str
    number: int
    total: int
    fingerprint: str
    answered: bool | None
    source_id: str | None = None
    case_number: str | None = None

    def validate(self, scope):
        if self.scope != scope or self.kind not in KINDS or not self.fingerprint:
            raise Pause("unknown type, bank, sequence or visual identity")
        if type(self.number) is not int or type(self.total) is not int or not 1 <= self.number <= self.total:
            raise Pause("question counter unconfirmed")
        if self.kind == "type2":
            component(self.case_number)
        elif self.case_number is not None:
            raise Pause("unexpected case for Type 1")
        if self.answered is not True and self.answered is not False:
            raise Pause("answer state unconfirmed")
        if self.source_id is not None and (not isinstance(self.source_id, str) or not self.source_id.strip()):
            raise Pause("invalid source ID")
        return self

    @classmethod
    def decode(cls, value):
        return cls(**{**value, "scope": Scope(**value["scope"])})

    @property
    def uid(self):
        return self.scope.question_uid(self.kind, self.number, self.source_id)

    def same_question(self, other):
        return (self.uid == other.uid and self.scope == other.scope and self.number == other.number
                and self.total == other.total and self.case_number == other.case_number
                and self.fingerprint == other.fingerprint)

    def verify_next(self, current):
        current.validate(self.scope)
        if (current.number != self.number + 1 or current.total != self.total
                or current.uid == self.uid or current.fingerprint == self.fingerprint or current.answered):
            raise Pause("next question is not verified")


class QuestionStructureError(Pause):
    """The OCR result could not satisfy the structured question schema."""


def validate_question(screen, result):
    if result.get("kind") != screen.kind or result.get("uid") != screen.uid:
        raise Pause("OCR result identity mismatch")
    options = result.get("options", {})
    if (sorted(options) not in (list("ABCD"), list("ABCDE")) or result.get("answer") not in options
            or not result.get("checked_answer") or not result.get("checked_explanation")
            or any(not isinstance(text, str) or not text.strip(" □\n\t\r")
                   for text in [result.get("stem"), result.get("explanation"), *options.values()])):
        raise QuestionStructureError("answer, options or explanation are structurally incomplete")
    if screen.kind == "type1":
        from .question_ocr import COLUMNS
        if set(result.get("legacy_record", {})) != set(COLUMNS):
            raise Pause("Type 1 legacy record lost its export schema")
        if result.get("case"):
            raise Pause("unexpected case in Type 1 result")
    elif (not result.get("case") or result["case"]["number"] != screen.case_number
          or result["case"]["uid"] != screen.scope.case_uid(screen.case_number)):
        raise Pause("Type 2 case reference mismatch")


def question_markdown(result):
    rows = [f"# {result['number']} / {result['total']}", "", result["stem"], ""]
    rows.extend(f"- **{letter}** {value}" for letter, value in result["options"].items())
    rows.extend(["", f"**正確答案** {result['answer']}", "", "## 解釋", "", result["explanation"], ""])
    return "\n".join(rows)


class Session:
    """One owner controls the screen. The driver must supply fresh visual evidence."""

    require_answer_intent = False

    def __init__(self, root, scope, mode, run_id, driver, *, fault=no_fault, reserve_mib=512,
                 diagnostic_files=30, diagnostic_bytes=4 * 1024**2):
        if mode not in (*KINDS, "auto"):
            raise Pause("explicit mode required")
        self.root = root
        self.scope, self.mode, self.run_id = scope, mode, component(run_id)
        self.driver, self.fault = driver, fault
        self.reserve_mib = reserve_mib
        self.diagnostic_files, self.diagnostic_bytes = diagnostic_files, diagnostic_bytes
        self.ledgers = {}
        self.owner = get_ident()

    def ledger(self, kind):
        if kind not in self.ledgers:
            self.ledgers[kind] = Ledger(self.root, self.scope, kind)
        return self.ledgers[kind]

    def close(self):
        for ledger in self.ledgers.values():
            ledger.close()

    def ui(self, method, *args):
        if get_ident() != self.owner:
            raise Pause("UI operation requested by a background thread")
        return getattr(self.driver, method)(*args)

    def observe(self):
        return self.ui("observe").validate(self.scope)

    def question(self, ledger, screen):
        uid = screen.uid
        row = ledger.identify(uid, asdict(screen))
        if hasattr(self.driver, "bind_ledger"):
            self.ui("bind_ledger", ledger, screen)
        original = Screen.decode(read_field(row, "evidence"))
        same_source = (screen.source_id is not None and original.uid == uid and original.kind == screen.kind
                       and original.case_number == screen.case_number and original.fingerprint == screen.fingerprint
                       and row["state"] in COMPLETE)
        if not original.same_question(screen) and not same_source:
            raise Pause("known question identity evidence changed")
        directory = ledger.root / "questions" / uid
        check_space(ledger.root, self.reserve_mib)
        state = row["state"]
        if state == "identified" and screen.kind == "type2":
            action = ledger.operation(uid, "case_navigation")
            if action is None:
                ledger.intent(uid, "case_navigation", asdict(screen), self.fault)
            case = self.ui("case_for", Cases(ledger), screen)
            self.validate_case_binding(ledger, screen, asdict(case))
            live = self.observe()
            if not screen.same_question(live) or live.answered != screen.answered:
                raise Pause("PDF returned to a different question or answer state")
            ledger.resolve(uid, "case_navigation", asdict(live))
            ledger.advance(uid, "case_bound", case_ref=encode(asdict(case)))
            state = "case_bound"
        if screen.kind == "type2":
            self.validate_case_binding(ledger, screen, read_field(ledger.question(uid), "case_ref"))
        if state in ("identified", "case_bound"):
            publish(directory / "before", {"uid": uid}, lambda out: self.ui("save_before", screen, out),
                    self.fault, "before")
            ledger.advance(uid, "before_saved")
            state = "before_saved"
        if state in ("before_saved", "answer_intent"):
            self.answer(ledger, screen)
            state = "answered"
        if state == "answered":
            capture = directory / "capture"
            def take(out):
                if hasattr(self.driver, "restore_evidence"):
                    self.ui("restore_evidence", directory / "before", read_field(ledger.question(uid), "case_ref"))
                self.ui("capture", screen, out)
            publish(capture, {"uid": uid}, take, self.fault, "capture")
            self.driver.validate_capture(capture, screen)
            ledger.advance(uid, "capture_saved", capture=str(capture))
            state = "capture_saved"
        self.finish_question(ledger, screen, state)

    def finish_question(self, ledger, screen, state):
        if state == "capture_saved":
            ledger.advance(screen.uid, "ocr_pending")
        self.finish_ocr(ledger, screen, self.driver.recognize, self.driver.validate_capture)

    def finish_ocr(self, ledger, screen, recognize, validate_capture):
        uid = screen.uid
        row = ledger.question(uid)
        state = row["state"]
        if state == "ocr_pending":
            capture = Path(row["capture"])
            verify_bundle(capture, {"uid": uid})
            validate_capture(capture, screen)
            result_path = capture.parent / "result"
            def build(out):
                value = recognize(capture, screen, read_field(row, "case_ref"))
                validate_question(screen, value)
                atomic_json(out / "question.json", value)
                (out / "question.md").write_text(question_markdown(value), encoding="utf-8")
            publish(result_path, {"uid": uid, "capture_commit": file_hash(capture / "commit.json")},
                    build, self.fault, "ocr")
            validate_question(screen, read_json(result_path / "question.json"))
            ledger.advance(uid, "ocr_complete", result=str(result_path))
            state = "ocr_complete"
        if state == "ocr_complete":
            ledger.advance(uid, "export_pending")
        self.verify_result(ledger, screen)

    @staticmethod
    def verify_result(ledger, screen):
        uid = screen.uid
        row = ledger.question(uid)
        if row["state"] not in COMPLETE:
            raise Pause("structured result is not durable")
        capture, result = Path(row["capture"]), Path(row["result"])
        verify_bundle(capture, {"uid": uid})
        verify_bundle(result, {"uid": uid, "capture_commit": file_hash(capture / "commit.json")})
        validate_question(screen, read_json(result / "question.json"))

    @staticmethod
    def validate_case_binding(ledger, screen, case):
        uid = screen.scope.case_uid(screen.case_number)
        base = ledger.root / "cases" / uid
        if (case is None or case["uid"] != uid or case["number"] != screen.case_number
                or not Path(case["capture_dir"]).resolve().is_relative_to(base / "captures")
                or not Path(case["ocr_dir"]).resolve().is_relative_to(base / "ocr")):
            raise Pause("case reference points outside its verified bank or case")

    def answer(self, ledger, screen):
        live = self.observe()
        if not screen.same_question(live):
            raise Pause("question changed before answer")
        action = ledger.operation(screen.uid, "answer")
        already_pending = action is not None
        if not already_pending:
            if live.answered and self.require_answer_intent:
                raise Pause("当前题已作答，正式账本缺少对应作答意图")
            ledger.intent(screen.uid, "answer", asdict(live), self.fault)
        if ledger.question(screen.uid)["state"] == "before_saved":
            ledger.advance(screen.uid, "answer_intent")
        if not live.answered:
            if already_pending and not self.ui("proved_no_effect", "answer", screen):
                raise Pause("previous answer action is unresolved")
            self.fault("before_answer_click")
            self.ui("answer", screen)
            self.fault("after_answer_click")
            live = self.observe()
        if not screen.same_question(live) or not live.answered:
            raise Pause("answer action could not be verified")
        ledger.resolve(screen.uid, "answer", asdict(live))
        ledger.advance(screen.uid, "answered")

    def advance(self, ledger, old, current):
        action = ledger.operation(old.uid, "next")
        if not old.same_question(current):
            if action is None:
                raise Pause("page changed without a persisted turn")
            old.verify_next(current)
            if action["resolved"] and not Screen.decode(read_field(action, "resolved")).same_question(current):
                raise Pause("turn evidence does not match the confirmed destination")
            ledger.resolve(old.uid, "next", asdict(current))
            return current
        if not current.answered or not self.can_turn(ledger, old):
            raise Pause("cannot turn before answer and result are verified")
        if action:
            if action["resolved"] or not self.ui("proved_no_effect", "next", old):
                raise Pause("previous turn is unresolved")
        else:
            ledger.intent(old.uid, "next", asdict(current), self.fault)
        self.fault("before_next_click")
        self.ui("next", old)
        self.fault("after_next_click")
        current = self.observe()
        old.verify_next(current)
        ledger.resolve(old.uid, "next", asdict(current))
        return current

    def can_turn(self, ledger, screen):
        return ledger.question(screen.uid)["state"] in COMPLETE

    def verify_stopped_result(self, ledger, screen):
        if ledger.question(screen.uid)["state"] not in ("export_pending", "exported"):
            raise Pause("Type 1 stopped with unfinished OCR finalization; run drain-ocr before the synchronous retry")
        self.verify_result(ledger, screen)

    def reuse_stopped_type1(self, ledger, cursor, stop_at):
        screen = Screen.decode(cursor["screen"]).validate(self.scope)
        if (cursor.get("stop_at") != stop_at or screen.kind != "type1"
                or screen.number != stop_at or not screen.answered):
            raise Pause("completed Type 1 checkpoint does not match the requested stop")
        row = ledger.question(screen.uid)
        action = ledger.operation(screen.uid, "answer")
        if (row is None or not screen.same_question(Screen.decode(read_field(row, "evidence")))
                or action is None or not action["resolved"] or ledger.operation(screen.uid, "next")):
            raise Pause("completed Type 1 checkpoint lacks matching answer or stop evidence")
        answered = Screen.decode(read_field(action, "resolved")).validate(self.scope)
        if not screen.same_question(answered) or not answered.answered:
            raise Pause("completed Type 1 checkpoint lacks a verified answer")
        self.verify_stopped_result(ledger, screen)
        return {"status": "completed", "screen": asdict(screen), "count": 0,
                "reused_completed_checkpoint": True}

    def run(self, stop_at):
        if type(stop_at) is not int or stop_at < 1:
            raise Pause("a positive stop question is required")
        self.root.mkdir(parents=True, exist_ok=True)
        # Also excludes concurrently running other modes on this data root.
        with lock(self.root.resolve() / ".ui.lock"):
            return self.run_locked(stop_at)

    def run_locked(self, stop_at, *, checkpoint=None):
        routing = self.ledger("route" if self.mode == "auto" else self.mode)
        cursor = routing.cursor(self.run_id)
        current = None
        try:
            if self.mode == "type1" and cursor and cursor.get("status") == "stopped":
                return self.reuse_stopped_type1(routing, cursor, stop_at)
            current = self.observe()
            if cursor:
                if cursor.get("stop_at") != stop_at:
                    raise Pause("the stop limit changed for this run")
                old = Screen.decode(cursor["screen"])
                previous_ledger = self.ledger(old.kind) if old.kind == self.mode or self.mode == "auto" else None
                pending = previous_ledger and previous_ledger.operation(old.uid, "next")
                if pending:
                    current = self.advance(previous_ledger, old, current)
                elif not old.same_question(current):
                    raise Pause("live position does not match the recorded cursor")
            count = 0
            while True:
                evidence = {"screen": asdict(current), "stop_at": stop_at}
                routing.cursor(self.run_id, evidence)
                if current.kind != self.mode and self.mode != "auto":
                    routing.cursor(self.run_id, {**evidence, "status": "handoff"})
                    return {"status": "handoff", "screen": asdict(current), "count": count}
                if current.number > stop_at or stop_at > current.total:
                    raise Pause("capture limit does not match the live sequence")
                ledger = self.ledger(current.kind)
                ledger.cursor(self.run_id, evidence)
                self.question(ledger, current)
                confirmed = self.observe()
                if not current.same_question(confirmed) or not confirmed.answered:
                    raise Pause("current question changed while publishing its result")
                current = confirmed
                evidence["screen"] = asdict(current)
                ledger.cursor(self.run_id, evidence)
                count += 1
                if current.number == stop_at:
                    routing.cursor(self.run_id, {**evidence, "status": "stopped"})
                    return {"status": "completed", "screen": asdict(current), "count": count}
                if current.number == checkpoint:
                    return {"status": "checkpoint", "screen": asdict(current), "count": count}
                current = self.advance(ledger, current, confirmed)
        except (Pause, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            diagnostic_root = self.ledger(current.kind).root if current and current.kind in KINDS else routing.root
            trial = getattr(self.driver, "trial", None)
            kept = keep_diagnostic(diagnostic_root, self.run_id,
                                   {"error": str(error), "cursor": routing.cursor(self.run_id),
                                    "observed": asdict(current) if current else None},
                                   self.diagnostic_files, self.diagnostic_bytes, getattr(trial, "scratch", None))
            raise Pause(f"{error}. Diagnostic {'saved' if kept else 'quota reached; cursor retained'}") from error


def encode(value):
    import json
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def read_field(row, name):
    import json
    return json.loads(row[name]) if row[name] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--bank-id", required=True)
    parser.add_argument("--edition", required=True)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument("--mode", choices=(*KINDS, "auto"), required=True)
    parser.add_argument("--reserve-mib", type=int, default=512)
    parser.add_argument("--diagnostic-files", type=int, default=30)
    parser.add_argument("--diagnostic-bytes", type=int, default=4 * 1024**2)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="simulate actions using saved local evidence")
    replay.add_argument("--fixture", type=Path, required=True)
    replay.add_argument("--run-id", required=True)
    replay.add_argument("--stop-at", type=int, required=True)
    live = commands.add_parser("live", help="collect from the approved current question (6B)")
    live.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    live.add_argument("--run-id", required=True)
    live.add_argument("--start-at", type=int, required=True)
    live.add_argument("--stop-at", type=int, required=True)
    live.add_argument("--conservative-type1", action="store_true", help="use the original unified Type 1 viewport checks")
    live.add_argument("--fast-type2", action="store_true", help="opt in to Type 2 viewport and cache reuse")
    live.add_argument("--fast-case-scroll", action="store_true", help="opt in to the validated PDF scroll strategy in Type 2 mode")
    live.add_argument("--async-ocr", action="store_true", help="enable durable background OCR in explicit Type 1 mode")
    live.add_argument("--ocr-queue-limit", type=int, default=20, help="maximum unfinished Type 1 captures")
    drain = commands.add_parser("drain-ocr", help="finish saved Type 1 OCR jobs offline")
    drain.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    export = commands.add_parser("export", help="publish one mode's pending questions")
    export.add_argument("--type2-csv-type", help="explicit downstream Type 2 type code")
    export.add_argument("--cp950-review", type=Path)
    args = parser.parse_args()
    try:
        if min(args.reserve_mib, args.diagnostic_files, args.diagnostic_bytes) < 0:
            raise Pause("resource limits must be non-negative")
        scope = Scope(args.bank_id, args.edition, args.sequence_id)
        asynchronous = getattr(args, "async_ocr", False) or args.command == "drain-ocr"
        if getattr(args, "fast_type2", False) and args.mode != "type2":
            raise Pause("fast Type 2 collection requires explicit Type 2 mode")
        if getattr(args, "fast_case_scroll", False) and args.mode != "type2":
            raise Pause("fast case scrolling requires explicit Type 2 mode")
        if asynchronous and args.mode != "type1":
            raise Pause("asynchronous OCR and drain-ocr require explicit Type 1 mode")
        if asynchronous and getattr(args, "ocr_queue_limit", 20) < 1:
            raise Pause("OCR queue limit must be positive")
        if args.command == "export":
            if args.mode == "auto":
                raise Pause("choose type1 or type2 for export")
            from .type2_excel import export_mode
            ledger = Ledger(args.data_root, scope, args.mode)
            try:
                for output in export_mode(ledger, args.type2_csv_type, args.cp950_review, reserve_mib=args.reserve_mib):
                    print(output)
                if args.mode == "type1":
                    from .type1_async import write_deferred_report
                    report, deferred = write_deferred_report(ledger)
                    if deferred:
                        print(f"Type 1 CSV omitted {len(deferred)} deferred OCR questions; see {report}", file=sys.stderr)
            finally:
                ledger.close()
            return 0
        if args.command == "live":
            from .unified_live import live_driver
            driver = live_driver(args, scope)
        elif args.command == "drain-ocr":
            driver = None
        else:
            from .unified_replay import Replay
            driver = Replay(args.fixture, args.data_root, scope, args.run_id, args.mode)
        options = {"reserve_mib": args.reserve_mib, "diagnostic_files": args.diagnostic_files,
                   "diagnostic_bytes": args.diagnostic_bytes}
        run_id = getattr(args, "run_id", "drain-ocr")
        if asynchronous:
            from functools import partial
            import yaml
            from .type1_async import Type1AsyncSession
            from .unified_live import Live, make_type1_recognizer
            from .type1_recovery import verify_capture_content
            settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))["collection"]["trial"]
            session = Type1AsyncSession(args.data_root, scope, args.mode, run_id, driver, **options,
                                        ocr_factory=partial(make_type1_recognizer, settings,
                                                            offline=args.command == "drain-ocr"),
                                        validate_capture=Live.validate_capture,
                                        verify_capture_content=partial(verify_capture_content, settings=settings),
                                        queue_limit=getattr(args, "ocr_queue_limit", 20))
        else:
            session = Session(args.data_root, scope, args.mode, run_id, driver, **options)
        try:
            print(encode(session.drain_only() if args.command == "drain-ocr" else session.run(args.stop_at)))
        finally:
            session.close()
        return 0
    except (Pause, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"paused: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
