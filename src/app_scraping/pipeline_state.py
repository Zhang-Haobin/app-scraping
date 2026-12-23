"""Durable checkpoints and immutable artifact publication for the unified entry."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import re
import sqlite3
from shutil import copy2, disk_usage, rmtree
from uuid import uuid4

from .atomic_files import atomic_json


class Pause(RuntimeError):
    """Insufficient evidence or resources to proceed."""


KINDS = ("type1", "type2")
STATES = ("identified", "case_bound", "before_saved", "answer_intent", "answered",
          "capture_saved", "ocr_pending", "ocr_complete", "export_pending", "exported")
COMPLETE = STATES[-3:]


def question_counts(db, scope):
    states = dict(db.execute(
        "SELECT state, COUNT(*) FROM questions WHERE json_extract(evidence,'$.scope.sequence_id')=? GROUP BY state",
        (scope.sequence_id,)))
    captured = sum(states.get(state, 0) for state in STATES[STATES.index("capture_saved"):])
    ocr_complete = sum(states.get(state, 0) for state in COMPLETE)
    exported = states.get("exported", 0)
    return {"captured_question_count": captured, "ocr_completed_question_count": ocr_complete,
            "ocr_pending_question_count": captured - ocr_complete,
            "export_pending_question_count": ocr_complete - exported, "exported_question_count": exported}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise Pause(f"invalid scope or run component: {value!r}")
    return value


@dataclass(frozen=True)
class Scope:
    bank_id: str
    edition: str
    sequence_id: str

    def __post_init__(self):
        for value in asdict(self).values():
            component(value)

    def question_uid(self, kind, number, source_id=None):
        if kind not in KINDS:
            raise Pause(f"unknown question type: {kind}")
        key = ("source", source_id) if source_id else ("sequence", self.sequence_id, number)
        return "q-" + digest([self.bank_id, self.edition, kind, key])

    def case_uid(self, number):
        return "case-" + digest([self.bank_id, self.edition, component(number)])


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Pause(f"another process holds {path}") from error
        yield


def check_space(path, reserve_mib):
    if disk_usage(path).free < reserve_mib * 1024**2:
        raise Pause(f"insufficient free space under {path}")


def fsync_dir(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def hashes(directory):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise Pause(f"symbolic links are not valid evidence: {path}")
        name = path.relative_to(directory).as_posix()
        if path.is_file() and name != "commit.json":
            files[name] = file_hash(path)
    return files


def verify_bundle(directory, identity):
    try:
        marker = read_json(directory / "commit.json")
        if marker["identity"] == identity and marker["files"] and marker["files"] == hashes(directory):
            return marker
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise Pause(f"artifact failed its commit verification: {directory}")


def no_fault(_point):
    pass


def publish(directory, identity, build, fault=no_fault, phase="artifact"):
    """Recover an existing verified publish, or create a complete sibling bundle."""
    def cleanup():
        for staging in directory.parent.glob(f".{directory.name}.stage-*"):
            if staging.is_dir() and not staging.is_symlink():
                rmtree(staging)

    if directory.exists():
        verified = verify_bundle(directory, identity)
        cleanup()
        return verified
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.parent / f".{directory.name}.stage-{uuid4().hex}"
    staging.mkdir()
    build(staging)
    inventory = hashes(staging)
    if not inventory:
        raise Pause(f"empty {phase} bundle")
    for name in inventory:
        with (staging / name).open("rb") as stream:
            os.fsync(stream.fileno())
    atomic_json(staging / "commit.json", {"identity": identity, "files": inventory})
    for child in sorted((p for p in staging.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        fsync_dir(child)
    fsync_dir(staging)
    fault(f"before_{phase}_publish")
    staging.rename(directory)
    fsync_dir(directory.parent)
    fault(f"after_{phase}_publish")
    verified = verify_bundle(directory, identity)
    cleanup()
    return verified


class Ledger:
    def __init__(self, root, scope, kind):
        if kind not in (*KINDS, "route"):
            raise Pause("invalid ledger type")
        self.kind = kind
        self.scope = scope
        self.root = root.resolve() / scope.bank_id / scope.edition / kind
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "state.sqlite3")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        if kind == "route":
            self.db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, scope TEXT NOT NULL, cursor TEXT)")
        else:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, cursor TEXT
                );
                CREATE TABLE IF NOT EXISTS questions (
                    uid TEXT PRIMARY KEY, evidence TEXT NOT NULL, state TEXT NOT NULL,
                    case_ref TEXT, capture TEXT, result TEXT
                );
                CREATE TABLE IF NOT EXISTS intents (
                    uid TEXT NOT NULL REFERENCES questions(uid),
                    action TEXT NOT NULL, evidence TEXT NOT NULL, resolved TEXT,
                    PRIMARY KEY (uid, action)
                );
                CREATE TABLE IF NOT EXISTS exports (
                    id TEXT PRIMARY KEY, path TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS motions (
                    id INTEGER PRIMARY KEY, uid TEXT NOT NULL REFERENCES questions(uid),
                    evidence TEXT NOT NULL, distance INTEGER NOT NULL, method TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS exported (
                    channel TEXT NOT NULL, uid TEXT NOT NULL REFERENCES questions(uid),
                    batch TEXT NOT NULL REFERENCES exports(id), PRIMARY KEY (channel, uid)
                );
            """)
            if kind == "type1":
                self.db.execute("""CREATE TABLE IF NOT EXISTS type1_ocr_deferred (
                    uid TEXT PRIMARY KEY REFERENCES questions(uid),
                    capture_commit TEXT NOT NULL,
                    failure TEXT NOT NULL,
                    attempts INTEGER NOT NULL
                )""")

    def close(self):
        self.db.close()

    def cursor(self, run_id, evidence=None):
        table = "sessions" if self.kind == "route" else "runs"
        scope = json.dumps(asdict(self.scope), sort_keys=True)
        with self.db:
            self.db.execute(f"INSERT OR IGNORE INTO {table}(id, scope) VALUES (?, ?)", (component(run_id), scope))
            record = self.db.execute(f"SELECT scope, cursor FROM {table} WHERE id = ?", (run_id,)).fetchone()
            if record["scope"] != scope:
                raise Pause("run scope changed")
            if evidence is not None:
                self.db.execute(f"UPDATE {table} SET cursor = ? WHERE id = ?", (json.dumps(evidence), run_id))
                return evidence
        return json.loads(record["cursor"]) if record["cursor"] else None

    def question(self, uid):
        return self.db.execute("SELECT * FROM questions WHERE uid = ?", (uid,)).fetchone()

    def identify(self, uid, evidence):
        if evidence["kind"] != self.kind:
            raise Pause("question routed to the wrong ledger")
        encoded = json.dumps(evidence, ensure_ascii=False, sort_keys=True)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO questions(uid, evidence, state) VALUES (?, ?, 'identified')",
                            (uid, encoded))
        return self.question(uid)

    def advance(self, uid, state, **fields):
        record = self.question(uid)
        if record is None or state not in STATES:
            raise Pause("invalid question transition")
        prior, target = STATES.index(record["state"]), STATES.index(state)
        expected = prior + 1
        if record["state"] == "identified" and self.kind == "type1":
            expected += 1
        if target not in (prior, expected) or fields.keys() - {"capture", "case_ref", "result"}:
            raise Pause(f"invalid state transition: {record['state']} to {state}")
        with self.db:
            self.db.execute("UPDATE questions SET state = ?, case_ref = ?, capture = ?, result = ? WHERE uid = ?",
                            (state, fields.get("case_ref", record["case_ref"]),
                             fields.get("capture", record["capture"]), fields.get("result", record["result"]), uid))

    def intent(self, uid, action, evidence, fault=no_fault):
        if action not in ("answer", "next", "case_navigation"):
            raise Pause("unknown operation")
        fault(f"before_{action}_intent")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO intents(uid, action, evidence) VALUES (?, ?, ?)",
                            (uid, action, json.dumps(evidence, ensure_ascii=False, sort_keys=True)))
        fault(f"after_{action}_intent")

    def operation(self, uid, action):
        return self.db.execute("SELECT * FROM intents WHERE uid = ? AND action = ?", (uid, action)).fetchone()

    def resolve(self, uid, action, evidence):
        with self.db:
            self.db.execute("UPDATE intents SET resolved = ? WHERE uid = ? AND action = ? AND resolved IS NULL",
                            (json.dumps(evidence, ensure_ascii=False, sort_keys=True), uid, action))

    def scroll_intent(self, uid, evidence, distance, method):
        with self.db:
            row = self.db.execute("INSERT INTO motions(uid, evidence, distance, method) VALUES (?, ?, ?, ?)",
                                  (uid, json.dumps(evidence, ensure_ascii=False, sort_keys=True), distance, method))
            return row.lastrowid

    def scroll_sent(self, motion):
        with self.db:
            self.db.execute("UPDATE motions SET sent=1 WHERE id=?", (motion,))

    def ready(self, channel=None):
        query = "SELECT q.* FROM questions q WHERE q.state IN ('ocr_complete','export_pending','exported')"
        if channel is None:
            return self.db.execute(query + " ORDER BY q.uid").fetchall()
        return self.db.execute(query + " AND NOT EXISTS (SELECT 1 FROM exported e WHERE e.uid=q.uid "
                               "AND e.channel=?) ORDER BY q.uid", (channel,)).fetchall()

    def begin_export(self, batch, path, channel, uids):
        # Reserve each UID before writing so a crash cannot enroll the same UID in a new batch.
        with self.db:
            self.db.execute("INSERT INTO exports VALUES (?, ?)", (batch, str(path)))
            self.db.executemany("INSERT INTO exported VALUES (?, ?, ?)", ((channel, uid, batch) for uid in uids))

    def export_batches(self, channel):
        return self.db.execute("SELECT e.id, e.path, x.uid FROM exports e JOIN exported x ON x.batch=e.id "
                               "WHERE x.channel=? ORDER BY e.id, x.uid", (channel,)).fetchall()

    def finish_export(self, uids):
        with self.db:
            self.db.executemany("UPDATE questions SET state='exported' WHERE uid=? AND state='export_pending'",
                                ((uid,) for uid in uids))


def keep_diagnostic(root, label, evidence, max_files, max_bytes, screenshot=None):
    directory = root / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    occupied = [path for path in directory.iterdir() if path.is_file()]
    payload = json.dumps(evidence, ensure_ascii=False, allow_nan=False).encode("utf-8")
    used = sum(path.stat().st_size for path in occupied) + len(payload) + 512
    if len(occupied) >= max_files or used > max_bytes:
        return False
    stem = f"{component(label)}-{uuid4().hex}"
    if screenshot and screenshot.is_file() and len(occupied) + 1 < max_files:
        if used + screenshot.stat().st_size <= max_bytes:
            name = f"{stem}.png"
            copy2(screenshot, directory / name)
            evidence = {**evidence, "window_png": name}
    atomic_json(directory / f"{stem}.json", evidence)
    return True
