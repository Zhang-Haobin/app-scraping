"""Independent case-question delivery and idempotent export publication."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
import os
import re
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from .atomic_files import atomic_json
from .case_ocr import markdown
from .pipeline_state import Pause, check_space, digest, file_hash, lock, no_fault, publish, read_json, verify_bundle


SHEETS = {
    "Questions": ("question_uid", "source_number", "case_uid", "case_version", "case_name", "question",
                  "option_a", "option_b", "option_c", "option_d", "option_e", "answer", "explanation",
                  "review_count", "audit_ref"),
    "Cases": ("case_uid", "case_number", "case_name", "case_version", "total_pages", "source",
              "identity_status", "ocr_status", "review_count", "ocr_json", "ocr_markdown", "pages_dir"),
    "Case_Pages": ("case_uid", "case_version", "page", "body_markdown", "page_png",
                   "review_count", "audit_ref", "page_markdown", "body_status"),
}
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
TYPE2_WORKBOOK_CHANNEL = "type2-xlsx-portable-v2"


def cell_text(text, out, filename, limit=32767):
    if len(text.encode("utf-16-le")) // 2 > limit or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text):
        (out / filename).parent.mkdir(parents=True, exist_ok=True)
        (out / filename).write_text(text, encoding="utf-8")
        return f"完整內容見 {filename}", "external"
    return text, "inline"


def version_key(case):
    return f"{case['capture']}:{case['ocr']}"


def case_rows(out, case, *, include_evidence=False):
    uid, version = case["uid"], version_key(case)
    destination = Path("cases") / uid / case["capture"] / case["ocr"]
    capture, ocr = Path(case["capture_dir"]), Path(case["ocr_dir"])
    verify_bundle(capture, {"case_uid": uid, "capture": case["capture"]})
    captured = read_json(capture / "manifest.json")
    data = read_json(ocr / "ocr.json")
    verify_bundle(ocr, read_json(ocr / "commit.json")["identity"])
    if (data["identity"] != captured["identity"] or data["input"]["expected_pages"] != captured["expected_pages"]
            or data["input"]["files_sha256"]["manifest.json"] != file_hash(capture / "manifest.json")
            or [page["page"] for page in data["pages"]] != list(range(1, captured["expected_pages"] + 1))):
        raise Pause("case version no longer matches its OCR")
    bundle = out / destination
    bundle.mkdir(parents=True)
    for name in ("ocr.json", "ocr.md"):
        copyfile(ocr / name, bundle / name)
    copyfile(capture / "manifest.json", bundle / "manifest.json")
    if include_evidence:
        for entry in captured["pages"]:
            directory = Path(entry["path"])
            for name, expected_hash in entry["files_sha256"].items():
                if name == "page.png":
                    continue
                source = (capture / directory / name).resolve(strict=True)
                if not source.is_relative_to(capture.resolve()) or file_hash(source) != expected_hash:
                    raise Pause(f"referenced case evidence changed: {source}")
                target = bundle / directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(source, target)
    cases = [uid, case["number"], data["case_label"], version, len(data["pages"]), (destination / "manifest.json").as_posix(),
             data["identity"]["status"], "complete", sum(len(p["needs_review"]) for p in data["pages"]),
             (destination / "ocr.json").as_posix(), (destination / "ocr.md").as_posix(), (destination / "pages").as_posix()]
    pages = []
    for page in data["pages"]:
        image_path = Path(page["source"]["image"])
        png = (capture / image_path).resolve()
        if not png.is_relative_to(capture.resolve()) or file_hash(png) != page["source"]["sha256"]:
            raise Pause(f"referenced case page changed: {image_path}")
        full_page = markdown({**data, "pages": [page]})
        relative_png = destination / image_path
        relative_md = relative_png.with_suffix(".md")
        target = out / relative_png
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(png, target)
        (out / relative_md).write_text(full_page, encoding="utf-8")
        body, status = cell_text(full_page, out, relative_md.as_posix())
        pages.append([uid, version, page["page"], body, relative_png.as_posix(), len(page["needs_review"]),
                      (destination / "ocr.json").as_posix() + f"#page={page['page']}", relative_md.as_posix(), status])
    return cases, pages


def historical_source(path, base=None):
    ref = {"scope": "external_historical", "path": path}
    if base is not None and not Path(path).is_absolute():
        ref["base"] = str(base)
    return ref


def portable_question(result, case_row, historical_question=None):
    """Keep paths relative to the delivery root and label excluded evidence."""
    exported = deepcopy(result)
    case = exported["case"]
    case["historical_source"] = {
        field: historical_source(case.pop(field)) for field in ("capture_dir", "ocr_dir")
    }
    case["package_files"] = {
        "scope": "package_relative", "manifest": case_row[5], "ocr_json": case_row[9],
        "ocr_markdown": case_row[10], "cropped_pages_dir": case_row[11],
    }
    # The source manifest and OCR are byte-for-byte copies. Their embedded
    # references describe the original cache, including undelivered window
    # screenshots and page metadata, and are not delivery paths.
    case["source_document_paths"] = "historical_provenance"
    for field in ("source_ocr", "source_window_ocr"):
        if exported.get(field):
            exported[field] = historical_source(exported[field], historical_question)
    if original := exported.get("original"):
        if ref := original.pop("case_reference", None):
            for field in ("cache_dir", "ocr_json", "ocr_markdown"):
                if ref.get(field):
                    ref[field] = historical_source(ref[field])
            original["historical_case_reference"] = ref
        for doc in original.get("ocr_documents", ()):
            if doc.get("source"):
                doc["source"] = historical_source(doc["source"], historical_question)
    return exported


def workbook_data(out, records, question_origins=None, *, include_case_evidence=False):
    tables = {sheet: [list(columns)] for sheet, columns in SHEETS.items()}
    seen = {}
    case_index = {}
    for result in records:
        if result["kind"] != "type2" or not result["case"]:
            raise Pause("only verified Type 2 records can enter Type2.xlsx")
        case = result["case"]
        key = case["uid"], version_key(case)
        if key not in seen:
            seen[key] = case
            values, pages = case_rows(out, case, include_evidence=include_case_evidence)
            case_index[key] = values
            tables["Cases"].append(values)
            tables["Case_Pages"].extend(pages)
        elif seen[key] != case:
            raise Pause("conflicting files for case version")
        uid = result["uid"]
        ref = f"questions/{uid}.json"
        case_row = case_index[key]
        origin = (question_origins or {}).get(uid)
        atomic_json(out / ref, portable_question(result, case_row, origin))
        def overflow(field, value):
            return cell_text(value, out, f"overflow/{uid}/{field}.txt")[0]
        tables["Questions"].append([uid, result["number"], *key, case_row[2],
            overflow("question", result["stem"]),
            *(overflow(f"option_{letter}", result["options"].get(letter, "")) for letter in "ABCDE"),
            result["answer"], overflow("explanation", result["explanation"]), len(result["needs_review"]), ref])
    return tables


def spreadsheet_runtime():
    runtime = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
    node = Path(os.getenv("ESTATE_NODE", str(runtime / "bin/node")))
    packages = Path(os.getenv("ESTATE_NODE_MODULES", str(runtime / "node_modules")))
    if not node.is_file() or not packages.is_dir():
        raise Pause("set ESTATE_NODE and ESTATE_NODE_MODULES to the configured spreadsheet runtime")
    return node.resolve(), packages.resolve()


def write_xlsx(out, data):
    node, packages = spreadsheet_runtime()
    with TemporaryDirectory(dir=out, prefix=".builder-") as temp:
        temp = Path(temp)
        (temp / "node_modules").symlink_to(packages, target_is_directory=True)
        copyfile(Path(__file__).with_suffix(".mjs"), temp / "export.mjs")
        atomic_json(temp / "rows.json", data)
        workbook = temp / "Type2.xlsx"
        proc = subprocess.run([str(node), str(temp / "export.mjs"), str(temp / "rows.json"), str(workbook)],
                              capture_output=True, text=True, timeout=150)
        if proc.returncode:
            raise Pause(f"Excel generation failed: {proc.stderr.strip()}")
        verify_xlsx(workbook, data)
        copyfile(workbook, out / workbook.name)


def verify_xlsx(path, data):
    with ZipFile(path) as zip_file:
        if zip_file.testzip() is not None:
            raise Pause("workbook archive is damaged")
        workbook = ElementTree.fromstring(zip_file.read("xl/workbook.xml"))
        if [node.attrib["name"] for node in workbook.iter(f"{XML}sheet")] != list(data):
            raise Pause("workbook tabs changed")
        strings = []
        if "xl/sharedStrings.xml" in zip_file.namelist():
            tree = ElementTree.fromstring(zip_file.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in item.iter(f"{XML}t")) for item in tree]
        for index, rows in enumerate(data.values(), 1):
            tree = ElementTree.fromstring(zip_file.read(f"xl/worksheets/sheet{index}.xml"))
            if list(tree.iter(f"{XML}f")):
                raise Pause("unexpected formula in OCR workbook")
            actual = []
            for row in tree.iter(f"{XML}row"):
                values = []
                for cell in row.findall(f"{XML}c"):
                    kind, value = cell.attrib.get("t"), cell.findtext(f"{XML}v")
                    if kind == "e":
                        raise Pause("invalid cached error in workbook")
                    if kind == "s":
                        value = strings[int(value)]
                    elif kind == "inlineStr":
                        value = "".join(node.text or "" for node in cell.iter(f"{XML}t"))
                    values.append(value or "")
                actual.append(values)
            wanted = [[str(value) for value in row] for row in rows]
            if actual != wanted:
                raise Pause(f"workbook did not round-trip its values on sheet {index}")


def export_type1(out, records, review):
    from .paths import BANK_SCHEMA
    from .question_ocr import load_cp950_review, load_schema, write_outputs
    records = [(row["legacy_record"], row["legacy_metadata"]) for row in records]
    revisions = {meta.get("vision_revision") for _, meta in records}
    if len(revisions) != 1:
        raise Pause("Type 1 export cannot mix Vision revisions")
    write_outputs(out, records, load_schema(BANK_SCHEMA), revisions.pop(), load_cp950_review(review))


def compatibility_csv(out, rows, type_value, batch):
    from .question_ocr import COLUMNS, cp950_issues, empty_record, write_csv
    converted, links = [], []
    for number, item in enumerate(rows, 2):
        record = empty_record()
        record.update(test_content=item["stem"], real_answer=item["answer"],
                      real_answer_description=item["explanation"], type=type_value)
        record.update({f"test_answer_{letter.lower()}": value for letter, value in item["options"].items()})
        converted.append(record)
        links.append({"question_uid": item["uid"], "case_uid": item["case"]["uid"],
                      "case_version": version_key(item["case"]), "export_batch": batch, "csv_row": number})
    write_csv(out / "Type2.utf8.csv", converted, COLUMNS, "utf-8-sig")
    issues = cp950_issues([(record, {"question": row["uid"]}) for record, row in zip(converted, rows)])
    atomic_json(out / "encoding-audit.json", {"cp950_unresolved": issues})
    if not issues:
        write_csv(out / "Type2.csv", converted, COLUMNS, "cp950")
    atomic_json(out / "case-links.json", links)


def export_mode(ledger, csv_type=None, review=None, *, reserve_mib=512, fault=no_fault):
    if csv_type is not None and (ledger.kind != "type2" or not csv_type.strip() or csv_type.strip() == "1"):
        raise Pause("Type 2 CSV requires an explicit confirmed non-Type-1 type code")
    channels = ["type1-csv" if ledger.kind == "type1" else TYPE2_WORKBOOK_CHANNEL]
    if csv_type is not None:
        channels.append(f"type2-csv-{digest(csv_type)[:16]}")
    outputs = []
    with lock(ledger.root / ".export.lock"):
        check_space(ledger.root, reserve_mib)
        for channel in channels:
            tracked = defaultdict(list)
            for row in ledger.export_batches(channel):
                tracked[(row["id"], row["path"])].append(row["uid"])
            pending = ledger.ready(channel)
            if pending:
                uids = sorted(row["uid"] for row in pending)
                batch = digest([ledger.kind, channel, uids])
                path = ledger.root / "exports" / batch
                ledger.begin_export(batch, path, channel, uids)
                tracked[(batch, str(path))] = uids
            for (batch, path), uids in tracked.items():
                def build(out):
                    rows = []
                    question_origins = {}
                    for uid in uids:
                        row = ledger.question(uid)
                        capture, result = Path(row["capture"]), Path(row["result"])
                        verify_bundle(capture, {"uid": uid})
                        verify_bundle(result, {"uid": uid, "capture_commit": file_hash(capture / "commit.json")})
                        rows.append(read_json(result / "question.json"))
                        question_origins[uid] = capture.parent
                    rows.sort(key=lambda entry: (entry["number"], entry["uid"]))
                    if channel == "type1-csv":
                        export_type1(out, rows, review)
                    elif channel == TYPE2_WORKBOOK_CHANNEL:
                        write_xlsx(out, workbook_data(out, rows, question_origins))
                    else:
                        compatibility_csv(out, rows, csv_type, batch)
                publish(Path(path), {"batch": batch, "channel": channel, "uids": sorted(uids)}, build, fault, "export")
                if channel in ("type1-csv", TYPE2_WORKBOOK_CHANNEL):
                    ledger.finish_export(uids)
                outputs.append(Path(path))
    return outputs
