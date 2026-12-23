"""Versioned Type 2 cache selection. UI repair is an injected operation."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree
from stat import S_ISLNK
from uuid import uuid4

from .atomic_files import atomic_json
from .case_navigation import Detection, VerifiedCache, compatible_identity
from . import case_ocr
from .pipeline_state import Pause, component, digest, file_hash, lock, publish, read_json, verify_bundle
from .reference_layout import PDF_SOURCE


@dataclass(frozen=True)
class CaseVersion:
    uid: str
    number: str
    capture: str
    ocr: str
    capture_dir: str
    ocr_dir: str


class ReferenceCoveragePending(Pause):
    pass


REFERENCE_SECTIONS = ("case_background", "all_documents", "all_table_columns_and_rows", "all_appendices")


def reference_review(manifest):
    return {"source": PDF_SOURCE, "case_number": manifest["identity"]["number"],
            "print_control": manifest["identity"]["reference_control"], "sections": list(REFERENCE_SECTIONS),
            "page_sha256": [page["files_sha256"]["page.png"] for page in manifest["pages"]]}


def confirm_reference_coverage(ledger, number):
    """Record an operator's comparison of this exact PDF against the inline reference."""
    root = ledger.root / "cases" / ledger.scope.case_uid(number)
    with lock(root / ".lock"):
        candidates = []
        for path in sorted(root.glob(f"work/*/cache/case-{number}")):
            try:
                manifest, _, _ = case_ocr.load_cache(path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            identity = manifest["identity"]
            if (identity.get("source") == PDF_SOURCE and identity["number"] == number
                    and manifest.get("return_validation", {}).get("status") == "verified"
                    and compatible_identity(identity, Detection("type2", number=number, name=identity["name"],
                                                                card_title=identity["card_title"]))):
                candidates.append((path, manifest))
        if len(candidates) != 1:
            raise Pause("没有唯一、已拍齐且已核验返回原题的參考資料 PDF")
        path, manifest = candidates[0]
        manifest["reference_coverage"] = reference_review(manifest)
        atomic_json(path / "manifest.json", manifest)
        return path


def capture_evidence(path, detected, *, bundle_identity=None):
    try:
        manifest, sources, hashes = case_ocr.load_cache(path)
        if not compatible_identity(manifest["identity"], detected) or manifest["case_key"] != detected.case_key:
            raise Pause("case identity conflict")
        source = manifest["identity"].get("source")
        if detected.reference and source != PDF_SOURCE:
            raise Pause("案例旧版本没有參考資料 PDF 入口证据")
        if source == PDF_SOURCE and manifest.get("reference_coverage") != reference_review(manifest):
            case = manifest["identity"]["number"]
            raise ReferenceCoveragePending(
                f"案例 {case} PDF 已拍齐，待核对案例背景、全部文件、表格行列和附录。页面目录 {path / 'pages'}。"
                f"确认完整后执行 ./scripts/resume_type2.sh --confirm-reference-pdf {case}")
        if bundle_identity is not None:
            payload = (path / "commit.json").read_bytes()
            marker = json.loads(payload)
            inventory = {name: value for name, value in hashes.items() if name != "commit.json"}
            if (hashes.get("commit.json") != sha256(payload).hexdigest()
                    or marker["identity"] != bundle_identity or marker["files"] != inventory):
                raise Pause(f"artifact failed its commit verification: {path}")
        formal = {"manifest.json": hashes["manifest.json"]}
        for page in manifest["pages"]:
            for name in page["files_sha256"]:
                relative = f"{page['path']}/{name}"
                formal[relative] = hashes[relative]
        return manifest, sources, formal
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Pause(f"invalid case capture: {error}") from error


def validate_ocr(path, capture, detected, *, capture_info=None):
    _, sources, formal = capture_info if capture_info is not None else capture_evidence(capture, detected)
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


def capture_file_stamps(directory):
    stamps = {}
    for path in (directory, *sorted(directory.rglob("*"))):
        stat = path.lstat()
        if S_ISLNK(stat.st_mode):
            raise Pause(f"unexpected symbolic link in capture cache: {path}")
        stamps[path] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return stamps


class Cases:
    def __init__(self, ledger, policy="accurate-v1", recognize=case_ocr.run_case):
        if ledger.kind != "type2":
            raise Pause("cases belong to Type 2")
        self.ledger = ledger
        self.policy = component(policy)
        self.recognize = recognize

    def resolve(self, detected, prepare_capture, supplied_ocr=None, *, reuse_capture_evidence=False):
        uid = self.ledger.scope.case_uid(detected.number)
        root = self.ledger.root / "cases" / uid
        with lock(root / ".lock"):
            captures = root / "captures"
            index_path = root / "current.json"
            index = read_json(index_path) if index_path.exists() else {}
            prior = captures / component(index["capture"]) if index.get("capture") else None
            if detected.reference and prior and (prior / "manifest.json").is_file():
                identity = read_json(prior / "manifest.json").get("identity") or {}
                if identity.get("source") != PDF_SOURCE:
                    prior = None
            candidates = [prior] if prior else []
            if captures.is_dir():
                candidates += [entry for entry in sorted(captures.iterdir()) if entry.is_dir() and not entry.name.startswith(".")
                               and entry not in candidates]
            selected = None
            verified_stamps = None
            for entry in candidates:
                try:
                    # Check identity even if another file in this generation is damaged.
                    saved = read_json(entry / "manifest.json")
                    if saved.get("identity") and not compatible_identity(saved["identity"], detected):
                        raise Pause("case identity conflict with existing version")
                    bundle_identity = {"case_uid": uid, "capture": entry.name}
                    if reuse_capture_evidence:
                        stamps = capture_file_stamps(entry)
                        info = capture_evidence(entry, detected, bundle_identity=bundle_identity)
                        if stamps != capture_file_stamps(entry):
                            raise Pause(f"case capture changed during verification: {entry}")
                        verified_stamps = stamps
                    else:
                        info = capture_evidence(entry, detected)
                        verify_bundle(entry, bundle_identity)
                    selected = entry
                    break
                except ReferenceCoveragePending:
                    raise
                except Pause as error:
                    if "identity conflict" in str(error):
                        raise
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            if selected is None:
                workspace = root / "work"
                recovered = sorted(workspace.glob(f"*/cache/{detected.case_key}")) if workspace.is_dir() else []
                source = None
                resumable = None
                saved_pages = 0
                for candidate in recovered:
                    try:
                        capture_evidence(candidate, detected)
                    except ReferenceCoveragePending:
                        raise
                    except Pause as error:
                        if "identity conflict" in str(error):
                            raise
                        if not (candidate / "manifest.json").is_file() or not (candidate / "pages").is_dir():
                            continue
                        try:
                            partial = VerifiedCache(candidate, detected)
                        except (OSError, ValueError, KeyError, TypeError):
                            continue
                        if detected.reference and (partial.identity or {}).get("source") != PDF_SOURCE:
                            continue
                        if len(partial.pages) > saved_pages:
                            resumable, saved_pages = candidate, len(partial.pages)
                    else:
                        source = candidate
                        break
                if source is None:
                    if resumable is not None:
                        source = prepare_capture(resumable.parent.parent, resumable)
                    else:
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
            if not reuse_capture_evidence or index != {"capture": selected.name}:
                atomic_json(index_path, {"capture": selected.name})
            task = digest([uid, selected.name, self.policy])
            outputs = root / "ocr" / task
            choices = sorted(outputs.iterdir()) if outputs.is_dir() else ()
            for entry in choices:
                if entry.is_dir() and not entry.name.startswith("."):
                    try:
                        verify_bundle(entry, {"ocr_task": task})
                        validate_ocr(entry, selected, detected,
                                     capture_info=info if verified_stamps is not None else None)
                    except (Pause, OSError, ValueError, KeyError, TypeError):
                        continue
                    if verified_stamps is not None and verified_stamps != capture_file_stamps(selected):
                        raise Pause(f"case capture changed during verification: {selected}")
                    return CaseVersion(uid, detected.number, selected.name, entry.name, str(selected), str(entry))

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
