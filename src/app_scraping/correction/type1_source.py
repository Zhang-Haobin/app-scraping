"""Bind the pre-reviewed Type 1 snapshot to sealed production question UIDs."""

from dataclasses import dataclass
import json
from pathlib import Path

from ..pipeline_state import Pause, digest, file_hash, read_json
from .formats import byte_hash, type1_rows
from .source_ledger import frozen_ledger, question_evidence, sealed_bundle, source_path


PRE_REVIEWED_SHA256 = "e13dcc7a5e1b374329eaceacb301ba340f673d8a39706122794d8a444c6c0ef5"
REVIEW_REPORT_SHA256 = "5e76901b57427ffd6c795db5b5655d444ced8c50eb0c288eb1d304b55fe4ccbe"


@dataclass(frozen=True)
class Type1Snapshot:
    identity: dict
    rows: list[dict[str, str]]
    bindings: list[dict]


def _csv_row(record):
    return {key: "" if value is None else str(value) for key, value in record.items()}


def bind_reviewed_rows(raw_rows, reviewed_rows, evidence, reviews):
    """Only the accepted screenshot-backed reference transcriptions may differ."""
    if not (len(raw_rows) == len(reviewed_rows) == len(evidence)):
        raise Pause("Type 1 reviewed/source row counts disagree")
    amendments = {entry["number"]: entry for entry in reviews}
    if len(amendments) != len(reviews) or len({ref["uid"] for ref in evidence}) != len(evidence):
        raise Pause("duplicate Type 1 review or UID")
    seen = set()
    bindings = []
    for number, (raw, reviewed, ref) in enumerate(zip(raw_rows, reviewed_rows, evidence, strict=True), 1):
        if ref["number"] != number:
            raise Pause(f"Type 1 UID order differs at row {number}")
        changes = {key for key in raw if raw[key] != reviewed[key]}
        if changes:
            review = amendments.get(number)
            links = {(item["path"], item["sha256"]) for item in ref["screenshots"]}
            if (changes != {"test_content"} or not review
                    or (review["source"], review["source_sha256"]) not in links
                    or review["reviewed_transcription"] not in reviewed["test_content"]):
                raise Pause(f"unexpected pre-reviewed text for UID {ref['uid']}")
            seen.add(number)
        bindings.append({**ref, "raw_row_sha256": digest(raw), "input_row_sha256": digest(reviewed),
                         "reference_review": amendments.get(number)})
    if seen != amendments.keys():
        raise Pause("unused Type 1 reference review evidence")
    return bindings


def read_type1_source(data_root, reviewed_path, review_report):
    data = Path(reviewed_path).read_bytes()
    report_bytes = Path(review_report).read_bytes()
    report_hash = byte_hash(report_bytes)
    reviewed_hash = byte_hash(data)
    if reviewed_hash != PRE_REVIEWED_SHA256 or report_hash != REVIEW_REPORT_SHA256:
        raise Pause("expected the frozen Type 1 pre_reviewed_snapshot")
    review = json.loads(report_bytes)
    if review["csv_sha256"] != reviewed_hash:
        raise Pause("pre-review report does not identify the supplied CSV")
    reviewed_rows = type1_rows(data)
    with frozen_ledger(data_root, "type1") as (base, db, questions, ledger_sha):
        batches = db.execute("SELECT * FROM exports").fetchall()
        uids = [row["uid"] for row in questions]
        if len(batches) != 1:
            raise Pause("expected one sealed Type 1 export")
        batch = batches[0]
        export = source_path(base, batch["path"])
        if export != base / "exports" / batch["id"]:
            raise Pause("unexpected Type 1 export path")
        marker = sealed_bundle(export, {"batch": batch["id"], "channel": "type1-csv", "uids": sorted(uids)})
        exported = db.execute("SELECT uid FROM exported WHERE channel=? AND batch=? ORDER BY uid",
                              ("type1-csv", batch["id"])).fetchall()
        if sorted(uids) != [row["uid"] for row in exported] or read_json(export / "metadata.json")["questions"] != uids:
            raise Pause("Type 1 ledger and export UID order disagree")
        raw_path = export / "questions.utf8.csv"
        raw = raw_path.read_bytes()
        raw_hash = byte_hash(raw)
        if (raw_hash != marker["files"][raw_path.name] or raw_hash != review["raw_ocr_csv_sha256"]
                or Path(review["raw_ocr_csv"]) != raw_path):
            raise Pause("Type 1 raw CSV differs from the pre-review evidence")
        raw_rows = type1_rows(raw)
        aggregated = read_json(export / "questions.json")
        references = []
        for number, (question, record, aggregated_row) in enumerate(zip(questions, raw_rows, aggregated, strict=True), 1):
            recognized, ref = question_evidence(base, question, "type1", number)
            exported_row = read_json(export / "questions" / f"{ref['uid']}.json")
            if exported_row != aggregated_row or _csv_row(exported_row) != record or _csv_row(recognized["legacy_record"]) != record:
                raise Pause(f"raw export content differs for {ref['uid']}")
            references.append(ref)
        if {r["number"] for r in review["reference_reviews"]} != set(range(960, 971)):
            raise Pause("unexpected Type 1 reference review coverage")
        bindings = bind_reviewed_rows(raw_rows, reviewed_rows, references, review["reference_reviews"])
        identity = {
            "kind": "type1",
            "source_kind": "pre_reviewed_snapshot",
            "input": str(Path(reviewed_path).resolve()),
            "input_sha256": reviewed_hash,
            "review_report": str(Path(review_report).resolve()),
            "review_report_sha256": report_hash,
            "ledger": str(base / "state.sqlite3"),
            "ledger_sha256": ledger_sha,
            "raw_export": str(raw_path),
            "raw_export_sha256": raw_hash,
            "uid_manifest_sha256": digest(bindings),
            "questions": len(bindings),
        }
    return Type1Snapshot(identity, reviewed_rows, bindings)
