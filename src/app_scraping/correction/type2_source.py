"""Inspect sealed Type 2 questions and shared case pages without correcting them."""

from dataclasses import dataclass
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from ..pipeline_state import Pause, file_hash, read_json
from .source_ledger import frozen_ledger, question_evidence, sealed_bundle, source_path


@dataclass(frozen=True)
class Type2Source:
    questions: list[dict]
    cases: dict[tuple[str, str, str], list[dict]]
    ledger_sha256: str
    delivery_files: int

    def summary(self):
        return {
            "kind": "type2", "mode": "read_only_structure",
            "questions": len(self.questions), "cases": len(self.cases),
            "case_pages": sum(map(len, self.cases.values())),
            "ledger_sha256": self.ledger_sha256, "delivery_files": self.delivery_files,
        }


def _case_pages(base, ref):
    uid, capture_version, ocr_version = ref["uid"], ref["capture"], ref["ocr"]
    case = base / "cases" / uid
    capture, ocr = source_path(base, ref["capture_dir"]), source_path(base, ref["ocr_dir"])
    task = ocr.parent.name
    if capture != case / "captures" / capture_version or ocr != case / "ocr" / task / ocr_version:
        raise Pause(f"unexpected Type 2 case paths for {uid}")
    captured = sealed_bundle(capture, {"case_uid": uid, "capture": capture_version})
    ocr_marker = sealed_bundle(ocr, {"ocr_task": task})
    manifest, recognized = read_json(capture / "manifest.json"), read_json(ocr / "ocr.json")
    images, pages = manifest["pages"], recognized["pages"]
    expected = manifest["expected_pages"]
    if (len(images) != expected or len(pages) != expected or manifest["actual_pages"] != expected
            or manifest["identity"] != recognized["identity"] or recognized["input"]["expected_pages"] != expected
            or recognized["input"]["files_sha256"]["manifest.json"] != captured["files"]["manifest.json"]):
        raise Pause(f"case page count or evidence differs for {uid}")
    result = []
    for number, (image, page) in enumerate(zip(images, pages, strict=True), 1):
        relative = (Path(image["path"]) / "page.png").as_posix()
        sha = captured["files"][relative]
        if (image["page"] != number or page["page"] != number or page["source"]["image"] != relative
                or page["source"]["sha256"] != sha or image["files_sha256"]["page.png"] != sha):
            raise Pause(f"invalid page source for {uid}/{number}")
        result.append({
            "page": number, "image": {"path": str(capture / relative), "sha256": sha},
            "ocr": {"path": str(ocr / "ocr.json"), "sha256": ocr_marker["files"]["ocr.json"]},
            "blocks": page["blocks"], "tables": page["tables"], "reading_order": page["reading_order"],
        })
    return result


def _workbook_counts(workbook):
    xml = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(workbook) as archive:
        if archive.testzip() is not None:
            raise Pause("corrupt Type 2 workbook")
        book = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        return {sheet.attrib["name"]: sum(1 for _ in ElementTree.fromstring(
                    archive.read(f"xl/worksheets/sheet{index}.xml")).iter(f"{xml}row")) - 1
                for index, sheet in enumerate(book.iter(f"{xml}sheet"), 1)}


def read_type2_source(data_root, delivery):
    delivery = Path(delivery).resolve(strict=True)
    inspected, cases, case_paths, links = [], {}, {}, []
    with frozen_ledger(data_root, "type2") as (base, _, rows, ledger_hash):
        for number, row in enumerate(rows, 1):
            recognized, ref = question_evidence(base, row, "type2", number)
            case = json.loads(row["case_ref"])
            key = (case["uid"], case["capture"], case["ocr"])
            previous = case_paths.setdefault(case["uid"], case)
            if previous != case or recognized["case"] != case:
                raise Pause(f"Type 2 question case reference differs for {ref['uid']}")
            if key not in cases:
                cases[key] = _case_pages(base, case)
            inspected.append({**ref, "case": key, "fields": {
                "stem": recognized["stem"], "options": recognized["options"], "explanation": recognized["explanation"],
            }, "answer": recognized["answer"]})
            links.append([ref["uid"], ref["capture_commit_sha256"], ref["result_commit_sha256"]])
        marker = sealed_bundle(delivery, {"scope": "case-practice-424", "run": "type2-production-424", "questions": links})
        counts = {"Questions": len(rows), "Cases": len(cases), "Case_Pages": sum(map(len, cases.values()))}
        if counts != {"Questions": 424, "Cases": 31, "Case_Pages": 121} or _workbook_counts(delivery / "Type2.xlsx") != counts:
            raise Pause("Type 2 workbook dimensions differ from the sealed source")
        if any(read_json(delivery / "missing.json").values()):
            raise Pause("Type 2 production delivery lists missing items")
    return Type2Source(inspected, cases, ledger_hash, len(marker["files"]))
