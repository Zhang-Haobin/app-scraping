"""Terminal entry for the 1–424 Type 2 collection and its cumulative delivery."""

import argparse
from datetime import datetime, timezone
from functools import partial
import logging
import os
from pathlib import Path
from shutil import disk_usage
import sqlite3
from subprocess import SubprocessError

import pyautogui
import Quartz
import yaml

from .case_navigation import Detection
from .estate_scraper import find_window
from .ocr_layout import LayoutError
from .paths import PROJECT_ROOT
from .pipeline_cases import capture_evidence, confirm_reference_coverage, validate_ocr
from .pipeline_state import COMPLETE, Pause, Scope, check_space, digest, file_hash, lock, question_counts, verify_bundle
from .type2_question import SafetyPause, capture_summary
from .unified_live import Live, recognize_type2_capture
from .unified_pipeline import QuestionStructureError, Screen, Session, read_field, validate_question
from .vision_ocr import RecognitionError


LOG = logging.getLogger(__name__)
DATA_ROOT = PROJECT_ROOT / "data" / "production"
DELIVERY = PROJECT_ROOT / "delivery" / "Type2"
SCOPE = Scope("eaqe", "production", "case-practice-424")
RUN_ID = "type2-production-424"
TOTAL = 424
RESERVE_MIB = 1024
DEFERRABLE_OCR_PAUSES = frozenset({
    "ocr_fields_missing",
    "explanation_body_unconfirmed",
    "explanation_layout_unconfirmed",
    "option_geometry_disagrees",
    "missing_stem",
    "missing_stem_ink",
    "scroll_alignment_disagrees",
})


def progress(ledger, total):
    counts = question_counts(ledger.db, ledger.scope)
    LOG.info("已采集 %d/%d，已 OCR %d，待处理 %d",
             counts["captured_question_count"], total, counts["ocr_completed_question_count"],
             counts["ocr_pending_question_count"])


def capture_proof(ledger, row, screen):
    capture = ledger.root / "questions" / screen.uid / "capture"
    if Path(row["capture"]).resolve() != capture or capture.resolve() != capture:
        raise Pause("小题截图路径与账本不一致")
    verify_bundle(capture, {"uid": screen.uid})
    Live.validate_capture(capture, screen)
    before, after = capture_summary(capture, screen)
    return capture, before, after


def verified_case(ledger, screen, case, before):
    Session.validate_case_binding(ledger, screen, case)
    capture, ocr = Path(case["capture_dir"]), Path(case["ocr_dir"])
    base = ledger.root / "cases" / case["uid"]
    task = digest([case["uid"], case["capture"], "accurate-v1"])
    if (capture != base / "captures" / case["capture"] or ocr != base / "ocr" / task / case["ocr"]
            or capture != capture.resolve() or ocr != ocr.resolve()):
        raise Pause("案例版本路径与账本不一致")
    detected = Detection("type2", number=screen.case_number, name=before["case_name"],
                         card_title=before["pdf_card_title"], reference=before.get("reference_proof"))
    info = capture_evidence(capture, detected, bundle_identity={"case_uid": case["uid"], "capture": case["capture"]})
    if info[0]["return_validation"]["status"] != "verified":
        raise Pause("案例 PDF 返回原题证据待核")
    verify_bundle(ocr, {"ocr_task": task})
    return validate_ocr(ocr, capture, detected, capture_info=info)


class ProductionSession(Session):
    require_answer_intent = True

    def __init__(self, root, scope, run_id, *, total, settings, **kwargs):
        super().__init__(root, scope, "type2", run_id, None, **kwargs)
        self.total, self.settings = total, settings
        self.fresh_start = False

    def prepare(self):
        ledger = self.ledger("type2")
        with ledger.db:
            ledger.db.execute("""CREATE TABLE IF NOT EXISTS type2_ocr_deferred (
                uid TEXT PRIMARY KEY REFERENCES questions(uid),
                capture_commit TEXT NOT NULL, failure TEXT NOT NULL, attempts INTEGER NOT NULL
            )""")
        return ledger

    def observe(self):
        screen = super().observe()
        if screen.kind != "type2" or screen.total != self.total or screen.source_id is not None:
            raise Pause(f"请保持在总题数为 {self.total} 的 Type 2 固定练习序列")
        if self.fresh_start:
            if screen.number != 1 or screen.answered:
                raise Pause(f"首次采集须从未作答的 1/{self.total} 题首启动")
            self.fresh_start = False
        return screen

    def question(self, ledger, screen):
        LOG.info("正在处理 %d/%d，案例 %s", screen.number, self.total, screen.case_number)
        super().question(ledger, screen)
        progress(ledger, self.total)

    @staticmethod
    def deferred(ledger, uid):
        return ledger.db.execute("SELECT * FROM type2_ocr_deferred WHERE uid=?", (uid,)).fetchone()

    def verified_deferred(self, ledger, screen):
        row = ledger.question(screen.uid)
        deferred = self.deferred(ledger, screen.uid)
        if row["state"] != "ocr_pending" or deferred is None:
            return False
        capture, before, _ = capture_proof(ledger, row, screen)
        if file_hash(capture / "commit.json") != deferred["capture_commit"]:
            raise Pause("待处理小题与原截图包不一致")
        verified_case(ledger, screen, read_field(row, "case_ref"), before)
        return True

    def finish_question(self, ledger, screen, state):
        if state in COMPLETE:
            return super().finish_question(ledger, screen, state)
        if self.verified_deferred(ledger, screen):
            return
        if state == "capture_saved":
            ledger.advance(screen.uid, "ocr_pending")
        self.process_ocr(ledger, screen, offline=False)

    def process_ocr(self, ledger, screen, *, offline):
        check_space(ledger.root, self.reserve_mib)
        row = ledger.question(screen.uid)
        capture, before, _ = capture_proof(ledger, row, screen)
        if self.deferred(ledger, screen.uid) is not None:
            self.verified_deferred(ledger, screen)
        recognize = partial(recognize_type2_capture, settings=self.settings, offline=offline)
        try:
            self.finish_ocr(ledger, screen, recognize, Live.validate_capture)
        except (RecognitionError, LayoutError, QuestionStructureError, SafetyPause) as error:
            if (ledger.question(screen.uid)["state"] != "ocr_pending"
                    or isinstance(error, SafetyPause) and error.code not in DEFERRABLE_OCR_PAUSES):
                raise
            verified_case(ledger, screen, read_field(row, "case_ref"), before)
            commit = file_hash(capture / "commit.json")
            with ledger.db:
                ledger.db.execute("""INSERT INTO type2_ocr_deferred VALUES (?, ?, ?, 1)
                    ON CONFLICT(uid) DO UPDATE SET failure=excluded.failure, attempts=attempts+1""",
                    (screen.uid, commit, str(error)))
            LOG.warning("第 %d 题保留完整截图，待离线 OCR。%s", screen.number, error)

    def can_turn(self, ledger, screen):
        return super().can_turn(ledger, screen) or self.verified_deferred(ledger, screen)

    def advance(self, ledger, old, current):
        # Restore hidden navigation before journaling a possible Next click.
        if (hasattr(self.driver, "prepare_next") and old.same_question(current) and current.answered
                and ledger.operation(old.uid, "next") is None and self.can_turn(ledger, old)):
            self.ui("prepare_next", old)
        return super().advance(ledger, old, current)

    def verify_terminal(self, ledger, cursor):
        if cursor.get("status") != "stopped" or cursor.get("stop_at") != self.total:
            raise Pause(f"账本未记录停在第 {self.total} 题")
        screen = Screen.decode(cursor["screen"]).validate(self.scope)
        row = ledger.question(screen.uid)
        answer = ledger.operation(screen.uid, "answer")
        if ((screen.kind, screen.number, screen.total, screen.answered) != ("type2", self.total, self.total, True)
                or row is None or not screen.same_question(Screen.decode(read_field(row, "evidence")))
                or answer is None or not answer["resolved"] or ledger.operation(screen.uid, "next")):
            raise Pause(f"第 {self.total} 题终点证据待核")
        answered = Screen.decode(read_field(answer, "resolved")).validate(self.scope)
        if not screen.same_question(answered) or not answered.answered:
            raise Pause("终点作答证据待核")
        if not self.verified_deferred(ledger, screen):
            self.verify_result(ledger, screen)
        return screen

    def drain(self, ledger):
        rows = ledger.db.execute("""SELECT * FROM questions WHERE state IN ('capture_saved','ocr_pending','ocr_complete')
                                    ORDER BY json_extract(evidence,'$.number')""").fetchall()
        for row in rows:
            screen = Screen.decode(read_field(row, "evidence")).validate(self.scope)
            LOG.info("离线 OCR %d/%d，案例 %s", screen.number, self.total, screen.case_number)
            if row["state"] == "capture_saved":
                ledger.advance(screen.uid, "ocr_pending")
            self.process_ocr(ledger, screen, offline=True)
            progress(ledger, self.total)


def preflight(config):
    if not Quartz.CGPreflightScreenCaptureAccess():
        raise Pause("请给启动脚本的 Terminal 开启「屏幕与系统音频录制」权限，然后重新打开 Terminal")
    if not Quartz.CGPreflightPostEventAccess():
        raise Pause("请给启动脚本的 Terminal 开启「辅助功能」权限，然后重新打开 Terminal")
    window = find_window(config["app"])
    LOG.info("录屏和辅助功能权限可用，练习窗口 %g×%g 逻辑点", window.width, window.height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "resume", "export"))
    parser.add_argument("--confirm-reference-pdf", metavar="CASE", type=int,
                        help="Record a completed comparison of the saved PDF with its inline reference, without App input")
    parser.add_argument("--through", metavar="QUESTION", type=int,
                        help="Pause after validating this question, retaining the original 424-question run")
    args = parser.parse_args()
    command = args.command
    if args.confirm_reference_pdf is not None and (command != "resume" or args.confirm_reference_pdf < 1):
        parser.error("--confirm-reference-pdf requires resume and a positive case number")
    if args.through is not None and (command != "resume" or not 1 <= args.through < TOTAL
                                    or args.confirm_reference_pdf is not None):
        parser.error("--through requires resume and a question from 1 to 423")
    ledger_root = DATA_ROOT / SCOPE.bank_id / SCOPE.edition / "type2"
    try:
        log_dir = ledger_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        log_path = log_dir / f"{command}-{stamp}-{os.getpid()}.log"
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(log_path, mode="x", encoding="utf-8")])
        LOG.info("日志 %s", log_path)
        with lock(DATA_ROOT / ".ui.lock"):
            check_space(ledger_root, RESERVE_MIB)
            LOG.info("可用磁盘 %.1f GiB，运行保留 %d MiB", disk_usage(ledger_root).free / 1024**3, RESERVE_MIB)
            config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
            session = ProductionSession(DATA_ROOT, SCOPE, RUN_ID, total=TOTAL, reserve_mib=RESERVE_MIB,
                                        settings=config["collection"]["trial"],
                                        diagnostic_files=80, diagnostic_bytes=16 * 1024**2)
            try:
                ledger = session.prepare()
                cursor = ledger.cursor(RUN_ID)
                LOG.info("正式账本 %s", ledger.root / "state.sqlite3")
                progress(ledger, TOTAL)
                if args.confirm_reference_pdf is not None:
                    case = str(args.confirm_reference_pdf)
                    if cursor is None or Screen.decode(cursor["screen"]).case_number != case:
                        raise Pause("參考資料核对必须对应当前正式断点的案例")
                    path = confirm_reference_coverage(ledger, case)
                    LOG.info("已记录案例 %s 的 PDF 内容核对 %s", case, path)
                    return 0
                if command == "export":
                    from .type2_delivery import export_delivery

                    export_delivery(session, ledger, cursor, DELIVERY)
                    return 0
                if cursor and command == "run":
                    raise Pause("正式账本已有断点，请运行 ./scripts/resume_type2.sh")
                if cursor and cursor.get("status") == "stopped":
                    session.verify_terminal(ledger, cursor)
                    LOG.info("已在 %d/%d 完成采集，运行 ./scripts/export_type2.sh 处理并导出", TOTAL, TOTAL)
                    return 0
                if args.through is not None and cursor:
                    previous = Screen.decode(cursor["screen"])
                    pending_turn = ledger.operation(previous.uid, "next") is not None
                    if args.through < previous.number + pending_turn:
                        raise Pause("试跑终点早于正式断点或已记录的翻题目标")
                preflight(config)
                from .type2_production_live import ProductionLive

                session.fresh_start = cursor is None
                session.driver = ProductionLive(SCOPE, config, ledger.root / "runs" / RUN_ID / "scratch",
                                                1, cursor, total=TOTAL)
                if cursor:
                    old = Screen.decode(cursor["screen"]).validate(SCOPE)
                    LOG.info("账本断点 %d/%d，案例 %s", old.number, old.total, old.case_number)
                    session.driver.restore_case_version(ledger, old, verified_case)
                    session.driver.recover_pdf(ledger, old)
                    session.driver.recover_capture(ledger, old)
                result = session.run_locked(TOTAL, checkpoint=args.through)
                if result["status"] == "checkpoint":
                    LOG.info("已在 %d/%d 核验停留，正式采集上限仍为 %d", args.through, TOTAL, TOTAL)
                    return 0
                LOG.info("已在 %d/%d 停止，运行 ./scripts/export_type2.sh 处理并导出", TOTAL, TOTAL)
            finally:
                session.close()
        return 0
    except KeyboardInterrupt:
        LOG.warning("已中断。保持当前题目，续跑使用 ./scripts/resume_type2.sh")
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error, SubprocessError,
            pyautogui.FailSafeException) as error:
        LOG.error("已暂停。%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
