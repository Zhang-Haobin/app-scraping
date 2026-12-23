"""Atomic, immutable stage checkpoints in a separate correction directory."""

import json
from pathlib import Path

from ..pipeline_state import Pause, component, digest, file_hash, lock, publish, verify_bundle
from .baseline import EVIDENCE, PROFILE, STAGES, read_baseline
from .engine import changed_fields, postpatch_stage, qwen_stage, rule_stage
from .formats import byte_hash, type1_bytes, type1_rows
from .validation import check_work_outputs


def safe_output(path):
    """Require real local output paths, including when a parent already exists."""
    if path != path.resolve():
        raise Pause(f"output uses a path alias: {path}")
    return path


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _jsonl(path, entries):
    with path.open("w", encoding="utf-8") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")


def _source_identity(snapshot):
    base = Path(__file__).parent
    files = ("baseline", "engine", "formats", "qwen", "rules", "validation", "type1_rules",
             "type1_patches", "type1_profile", "type1_qwen", "source_ledger", "type1_source", "store")
    code = digest({name: file_hash(base / f"{name}.py") for name in files})
    return {"profile": PROFILE, "version_sha256": code, "snapshot": snapshot.identity}


def _stage_identity(name, input_commit):
    return {"profile": PROFILE, "stage": name, "input_commit_sha256": file_hash(input_commit)}


_STAGE_FILES = {
    "rules": ("rules_csv", "rules_diff"),
    "qwen-replay": ("qwen_csv", "qwen_diff"),
    "postpatch": ("final_csv", "final_diff"),
}


def _stage_csv(directory, name, identity):
    verify_bundle(directory, identity)
    data = (directory / "questions.utf8.csv").read_bytes()
    csv_key, diff_key = _STAGE_FILES[name]
    if byte_hash(data) != EVIDENCE[csv_key][1] or file_hash(directory / "diff.csv") != EVIDENCE[diff_key][1]:
        raise Pause(f"{name} checkpoint differs from the accepted benchmark")
    return data


def _compute(name, rows, bindings, evidence):
    if name == "rules":
        return rule_stage(rows, bindings)
    if name == "qwen-replay":
        return qwen_stage(rows, bindings, evidence)
    return postpatch_stage(rows, bindings)


def run_type1(root, run_id, snapshot, evidence_dir, through):
    path = safe_output(root / component(run_id))
    check_work_outputs(path)
    stages = STAGES if through == "all" else STAGES[:STAGES.index(through) + 1]
    evidence = read_baseline(evidence_dir, stages)
    source = safe_output(path / "source")
    identity = _source_identity(snapshot)
    statuses = {}
    with lock(safe_output(path / ".run.lock")):
        def write_source(out):
            _json(out / "snapshot.json", snapshot.identity)
            _json(out / "bindings.json", snapshot.bindings)
        publish(source, identity, write_source, phase="correction_source")

        prior = source
        rows = snapshot.rows
        for name in stages:
            destination = safe_output(path / name)
            stage_id = _stage_identity(name, prior / "commit.json")
            if destination.exists():
                statuses[name] = "reused"
            else:
                computed = _compute(name, rows, snapshot.bindings, evidence)
                payload = type1_bytes(computed.rows)
                csv_key, diff_key = _STAGE_FILES[name]
                if payload != evidence[csv_key] or computed.diff != evidence[diff_key]:
                    raise Pause(f"{name} output or change log differs from the historical benchmark")

                def write_stage(out):
                    (out / "questions.utf8.csv").write_bytes(payload)
                    (out / "diff.csv").write_bytes(computed.diff)
                    _jsonl(out / "decisions.jsonl", computed.events)
                    _jsonl(out / "changes.jsonl", changed_fields(rows, computed.rows, snapshot.bindings))
                    _json(out / "summary.json", computed.summary)
                publish(destination, stage_id, write_stage, phase=f"correction_{name}")
                statuses[name] = "verified"
            rows = type1_rows(_stage_csv(destination, name, stage_id))
            prior = destination
    return {"run": run_id, "directory": str(path), "stages": statuses}


def verified_final(root, run_id, snapshot):
    """Read a complete version, verifying each predecessor and final acceptance digest."""
    path = safe_output(root / component(run_id))
    prior = safe_output(path / "source")
    verify_bundle(prior, _source_identity(snapshot))
    for name in STAGES:
        directory = safe_output(path / name)
        data = _stage_csv(directory, name, _stage_identity(name, prior / "commit.json"))
        prior = directory
    return data, file_hash(prior / "commit.json")
