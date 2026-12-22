"""Versioned Type 2 cache selection. UI repair is an injected operation."""

from dataclasses import dataclass
from pathlib import Path
from shutil import copy2, copytree
from uuid import uuid4

from atomic_files import atomic_json
from case_navigation import compatible_identity
import case_ocr
from pipeline_state import Pause, component, digest, file_hash, lock, publish, read_json, verify_bundle


@dataclass(frozen=True)
class CaseVersion:
    uid: str
    number: str
    capture: str
    ocr: str
    capture_dir: str
    ocr_dir: str


def capture_evidence(path, detected):
    try:
        manifest, sources, hashes = case_ocr.load_cache(path)
        if not compatible_identity(manifest["identity"], detected) or manifest["case_key"] != detected.case_key:
            raise Pause("case identity conflict")
        formal = {"manifest.json": hashes["manifest.json"]}
        for page in manifest["pages"]:
            for name in page["files_sha256"]:
                relative = f"{page['path']}/{name}"
                formal[relative] = hashes[relative]
        return manifest, sources, formal
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Pause(f"invalid case capture: {error}") from error


def validate_ocr(path, capture, detected):
    manifest, sources, formal = capture_evidence(capture, detected)
    data = read_json(path / "ocr.json")
    if (data["case_key"] != detected.case_key or not compatible_identity(data["identity"], detected)
            or data["input"]["expected_pages"] != len(sources)
            or any(data["input"]["files_sha256"].get(name) != value for name, value in formal.items())
            or [page["page"] for page in data["pages"]] != [number for number, _, _ in sources]
            or not (path / "ocr.md").read_text(encoding="utf-8").strip()):
        raise Pause("case OCR provenance does not match captured pages")
    for item, (_, source, _) in zip(data["pages"], sources):
        name = source.relative_to(capture).as_posix()
        if item["source"]["image"] != name or item["source"]["sha256"] != formal[name]:
            raise Pause(f"wrong case OCR page source: {name}")
    return data


class Cases:
    def __init__(self, ledger, policy="accurate-v1", recognize=case_ocr.run_case):
        if ledger.kind != "type2":
            raise Pause("cases belong to Type 2")
        self.ledger = ledger
        self.policy = component(policy)
        self.recognize = recognize

    def resolve(self, detected, prepare_capture, supplied_ocr=None):
        uid = self.ledger.scope.case_uid(detected.number)
        root = self.ledger.root / "cases" / uid
        with lock(root / ".lock"):
            captures = root / "captures"
            index_path = root / "current.json"
            index = read_json(index_path) if index_path.exists() else {}
            prior = captures / component(index["capture"]) if index.get("capture") else None
            candidates = [prior] if prior else []
            if captures.is_dir():
                candidates += [entry for entry in sorted(captures.iterdir()) if entry.is_dir() and not entry.name.startswith(".")
                               and entry not in candidates]
            selected = None
            for entry in candidates:
                try:
                    # Check identity even if another file in this generation is damaged.
                    saved = read_json(entry / "manifest.json")
                    if saved.get("identity") and not compatible_identity(saved["identity"], detected):
                        raise Pause("case identity conflict with existing version")
                    info = capture_evidence(entry, detected)
                    verify_bundle(entry, {"case_uid": uid, "capture": entry.name})
                    selected = entry
                    break
                except Pause as error:
                    if "identity conflict" in str(error):
                        raise
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            if selected is None:
                workspace = root / "work"
                recovered = sorted(workspace.glob(f"*/cache/{detected.case_key}")) if workspace.is_dir() else []
                source = None
                for candidate in recovered:
                    try:
                        capture_evidence(candidate, detected)
                    except Pause as error:
                        if "identity conflict" in str(error):
                            raise
                    else:
                        source = candidate
                        break
                if source is None:
                    work = workspace / uuid4().hex
                    work.mkdir(parents=True)
                    source = prepare_capture(work, prior)
                _, _, formal = capture_evidence(source, detected)
                version = digest(formal)
                selected = captures / version
                if selected.exists():
                    # A corrupt generation remains available for inspection.
                    selected = captures / f"{version}-{uuid4().hex[:12]}"
                def install(stage):
                    for relative in formal:
                        target = stage / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        copy2(source / relative, target)
                    capture_evidence(stage, detected)
                publish(selected, {"case_uid": uid, "capture": selected.name}, install)
                info = capture_evidence(selected, detected)
            atomic_json(index_path, {"capture": selected.name})
            task = digest([uid, selected.name, self.policy])
            outputs = root / "ocr" / task
            choices = sorted(outputs.iterdir()) if outputs.is_dir() else ()
            for entry in choices:
                if entry.is_dir() and not entry.name.startswith("."):
                    try:
                        verify_bundle(entry, {"ocr_task": task})
                        validate_ocr(entry, selected, detected)
                        return CaseVersion(uid, detected.number, selected.name, entry.name, str(selected), str(entry))
                    except (Pause, OSError, ValueError, KeyError, TypeError):
                        continue

            def generate(stage):
                if supplied_ocr is not None:
                    validate_ocr(supplied_ocr, selected, detected)
                    for name in ("ocr.json", "ocr.md"):
                        copy2(supplied_ocr / name, stage / name)
                else:
                    result = self.recognize(selected)
                    atomic_json(stage / "ocr.json", result)
                    case_ocr.atomic_text(stage / "ocr.md", case_ocr.markdown(result))
                validate_ocr(stage, selected, detected)
            output = outputs / (task if not (outputs / task).exists() else f"{task}-{uuid4().hex[:12]}")
            publish(output, {"ocr_task": task}, generate, phase="case_ocr")
            return CaseVersion(uid, detected.number, selected.name, output.name, str(selected), str(output))
