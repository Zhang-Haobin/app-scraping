"""Read a quiescent production ledger without instantiating the collection Ledger."""

from contextlib import ExitStack, closing, contextmanager
import fcntl
import json
from pathlib import Path
import sqlite3

from ..pipeline_state import Pause, Scope, file_hash, read_json


PRODUCTION_SCOPES = {
    "type1": (Scope("eaqe", "production", "standard-practice-970"), "type1-production-970", 970),
    "type2": (Scope("eaqe", "production", "case-practice-424"), "type2-production-424", 424),
}


def source_path(root, path):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve(strict=True)
    if resolved != path or not resolved.is_relative_to(root):
        raise Pause(f"source path escapes the frozen root or uses an alias: {path}")
    return resolved


def sealed_bundle(directory, identity=None):
    """Verify the declared evidence, ignoring undeclared Finder metadata only."""
    marker = read_json(source_path(directory, "commit.json"))
    if identity is not None and marker["identity"] != identity:
        raise Pause(f"sealed source identity differs: {directory}")
    declared = marker["files"]
    if not declared:
        raise Pause(f"empty source manifest: {directory}")
    files = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise Pause(f"linked source artifact: {path}")
        if path.is_file() and path != directory / "commit.json":
            name = path.relative_to(directory).as_posix()
            if name in declared or path.name != ".DS_Store":
                files.add(name)
    if files != declared.keys():
        raise Pause(f"sealed source file inventory differs: {directory}")
    for name, expected in declared.items():
        if file_hash(source_path(directory, name)) != expected:
            raise Pause(f"sealed source hash differs: {directory / name}")
    return marker


def _wal_empty(path):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and (wal.is_symlink() or wal.stat().st_size):
        raise Pause(f"source ledger has a live WAL: {wal}")


@contextmanager
def frozen_ledger(data_root, kind):
    root = Path(data_root).resolve(strict=True)
    scope, run_id, total = PRODUCTION_SCOPES[kind]
    directory = source_path(root, Path(scope.bank_id) / scope.edition / kind)
    database = source_path(directory, "state.sqlite3")
    lock_paths = [root / ".ui.lock"]
    if kind == "type1":
        lock_paths.append(directory / ".export.lock")
    with ExitStack() as stack:
        for lock_path in lock_paths:
            stream = stack.enter_context(source_path(root, lock_path).open("rb"))
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise Pause(f"production operation holds {lock_path}") from error
        _wal_empty(database)
        database_sha = file_hash(database)
        db = stack.enter_context(closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)))
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise Pause(f"source ledger integrity check failed: {database}")
        runs = db.execute("SELECT id, scope FROM runs").fetchall()
        if (len(runs) != 1 or runs[0]["id"] != run_id
                or Scope(**json.loads(runs[0]["scope"])) != scope):
            raise Pause(f"unexpected sealed production scope: {database}")
        questions = db.execute("SELECT * FROM questions ORDER BY json_extract(evidence, '$.number')").fetchall()
        if len(questions) != total:
            raise Pause(f"{kind} expected {total} sealed questions")
        for number, question in enumerate(questions, 1):
            evidence = json.loads(question["evidence"])
            if (question["state"] != "exported" or evidence["kind"] != kind or evidence["number"] != number
                    or evidence["total"] != total
                    or Scope(**evidence["scope"]) != scope
                    or scope.question_uid(kind, number, evidence["source_id"]) != question["uid"]):
                raise Pause(f"invalid sealed {kind} question {number}")
        yield directory, db, questions, database_sha
        _wal_empty(database)
        if file_hash(database) != database_sha:
            raise Pause(f"source ledger changed while reading: {database}")


def question_evidence(base, row, kind, number):
    uid = row["uid"]
    question = base / "questions" / uid
    capture = source_path(base, row["capture"])
    result = source_path(base, row["result"])
    if capture != question / "capture" or result != question / "result":
        raise Pause(f"unexpected source paths for {uid}")
    capture_marker = sealed_bundle(capture, {"uid": uid})
    capture_sha = file_hash(capture / "commit.json")
    result_marker = sealed_bundle(result, {"uid": uid, "capture_commit": capture_sha})
    metadata = read_json(capture / "capture.json")
    if not metadata["capture_complete"] or not metadata["screenshots"]:
        raise Pause(f"incomplete screenshots for {uid}")
    recognized = read_json(result / "question.json")
    if ((recognized["uid"], recognized["kind"], recognized["number"]) != (uid, kind, number)
            or not recognized["checked_answer"] or not recognized["checked_explanation"]):
        raise Pause(f"result identity differs for {uid}")
    references = {
        "uid": uid,
        "number": number,
        "capture_commit_sha256": capture_sha,
        "result_commit_sha256": file_hash(result / "commit.json"),
        "raw_ocr": {"path": str(result / "question.json"), "sha256": result_marker["files"]["question.json"]},
        "capture_manifest": str(capture / "commit.json"),
        "screenshots": [{"path": str(capture / name), "sha256": capture_marker["files"][name]}
                        for name in metadata["screenshots"]],
    }
    return recognized, references
