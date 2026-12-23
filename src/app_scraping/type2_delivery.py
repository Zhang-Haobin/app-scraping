"""Audit the complete Type 2 sequence and publish a portable delivery."""

import logging
from pathlib import Path

from .atomic_files import atomic_json
from .case_ocr import load_cache
from .case_navigation import case_name_matches
from .pipeline_state import COMPLETE, Pause, check_space, file_hash, publish, read_json, verify_bundle
from .type2_excel import version_key, workbook_data, write_xlsx
from .type2_production import capture_proof, progress, verified_case
from .unified_pipeline import Screen, read_field, validate_question


LOG = logging.getLogger(__name__)
AUDIT_ERRORS = (OSError, RuntimeError, KeyError, TypeError, ValueError)


def audit_questions(session, ledger, cursor):
    expected = range(1, session.total + 1)
    questions = {}
    invalid = []
    missing_capture = []
    pending = []
    records, origins, checksums = [], {}, []
    cases, case_versions = {}, {}
    review_questions = []
    for row in ledger.db.execute("SELECT * FROM questions"):
        try:
            screen = Screen.decode(read_field(row, "evidence")).validate(ledger.scope)
            if (screen.kind != "type2" or screen.total != session.total or screen.source_id is not None
                    or screen.number not in expected or row["uid"] != screen.uid or screen.number in questions):
                raise Pause("题号、UID 或练习序列冲突")
            questions[screen.number] = (row, screen)
        except AUDIT_ERRORS as error:
            invalid.append({"uid": row["uid"], "reason": str(error)})

    for number in expected:
        if number not in questions:
            missing_capture.append(number)
            continue
        row, screen = questions[number]
        if not row["capture"]:
            missing_capture.append(number)
            continue
        try:
            capture, before, after = capture_proof(ledger, row, screen)
            case = read_field(row, "case_ref")
            version = version_key(case)
            key = case["uid"], version
            if case["uid"] in case_versions and case_versions[case["uid"]] != version:
                raise Pause("同一案例关联了多个正文版本")
            if key not in cases:
                content = verified_case(ledger, screen, case, before)
                cases[key] = (case, content)
            saved_case, content = cases[key]
            if (case != saved_case or case["number"] != screen.case_number
                    or not case_name_matches(before["case_name"], content["identity"]["name"])
                    or not case_name_matches(before["pdf_card_title"], content["identity"]["card_title"])):
                raise Pause("案例关联与已核验正文不一致")
            case_versions[case["uid"]] = version
            answer = confirmed_action(ledger, screen, "answer")
            returned = confirmed_action(ledger, screen, "case_navigation")
            if not answer.answered or returned.answered or not screen.same_question(answer) or not screen.same_question(returned):
                raise Pause("作答或返回原题的账本证据不一致")
            if number == session.total and ledger.operation(screen.uid, "next") is not None:
                raise Pause("终题存在翻题动作")
            if number + 1 in questions:
                turned = confirmed_action(ledger, screen, "next")
                screen.verify_next(turned)
                if not turned.same_question(questions[number + 1][1]):
                    raise Pause("翻题目的地与下一题的账本不一致")
            if row["state"] not in COMPLETE:
                failure = session.deferred(ledger, screen.uid)
                pending.append({"number": number, "case_number": screen.case_number,
                                "reason": failure["failure"] if failure else row["state"]})
                continue
            result = capture.parent / "result"
            if Path(row["result"]).resolve() != result or result.resolve() != result:
                raise Pause("结构化结果路径与账本不一致")
            capture_commit = file_hash(capture / "commit.json")
            verify_bundle(result, {"uid": screen.uid, "capture_commit": capture_commit})
            value = read_json(result / "question.json")
            validate_question(screen, value)
            if (value["number"] != screen.number or value["total"] != session.total or value["case"] != case
                    or value["answer"] != after["correct_answer"] or sorted(value["options"]) != after["visible_options"]):
                raise Pause("结构化结果与小题原图证据不一致")
            if value["needs_review"]:
                review_questions.append({"number": number, "case_number": screen.case_number,
                                         "count": len(value["needs_review"]), "file": f"questions/{screen.uid}.json"})
            records.append(value)
            origins[screen.uid] = capture.parent
            checksums.append([screen.uid, capture_commit, file_hash(result / "commit.json")])
        except AUDIT_ERRORS as error:
            invalid.append({"number": number, "uid": screen.uid, "case_number": screen.case_number, "reason": str(error)})

    try:
        session.verify_terminal(ledger, cursor or {})
    except AUDIT_ERRORS as error:
        invalid.append({"number": session.total, "reason": f"终点未核验。{error}"})
    case_review = []
    for (uid, version), (case, content) in cases.items():
        path = Path("cases") / uid / case["capture"] / case["ocr"] / "ocr.json"
        case_review.extend({"case_number": case["number"], "version": version, "page": item["page"],
                            "count": len(item["needs_review"]), "file": path.as_posix()}
                           for item in content["pages"] if item["needs_review"])
    missing = {"unverified_capture": missing_capture, "pending_ocr": pending, "integrity_errors": invalid}
    history = [dict(row) for row in ledger.db.execute(
        """SELECT json_extract(evidence,'$.number') AS number, attempts, failure
            FROM type2_ocr_deferred JOIN questions USING (uid) ORDER BY number""")]
    audit = {"expected_questions": session.total, "verified_questions": len(records), "case_count": len(cases),
             "case_pages": sum(len(content["pages"]) for _, content in cases.values()),
             "complete": len(records) == session.total and not any(missing.values()),
             "question_reviews": review_questions, "case_page_reviews": case_review, "ocr_deferral_history": history}
    return records, origins, checksums, audit, missing


def confirmed_action(ledger, screen, action):
    entry = ledger.operation(screen.uid, action)
    if entry is None or entry["resolved"] is None:
        raise Pause(f"账本动作 {action} 尚未核验")
    original = Screen.decode(read_field(entry, "evidence")).validate(ledger.scope)
    if not screen.same_question(original) or original.answered != (action == "next"):
        raise Pause(f"账本动作 {action} 的原题证据不一致")
    return Screen.decode(read_field(entry, "resolved")).validate(ledger.scope)


def delivery_file(root, name):
    path = root / name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise Pause(f"交付文件引用失效 {name}")
    return path


def verify_delivery(root, data):
    cases = {}
    for row in data["Cases"][1:]:
        manifest = delivery_file(root, row[5])
        captured, pages, hashes = load_cache(manifest.parent)
        ocr = read_json(delivery_file(root, row[9]))
        if (len(pages) != row[4] or (root / row[11]).resolve() != manifest.parent / "pages"
                or captured["identity"] != ocr["identity"]
                or any(ocr["input"]["files_sha256"].get(name) != value for name, value in hashes.items()
                       if name == "manifest.json" or name.startswith("pages/") and not name.endswith("/page.md"))):
            raise Pause("交付目录的案例正文与页面证据不一致")
        delivery_file(root, row[10])
        cases[(row[0], row[3])] = (row, {item["page"]: item["source"] for item in ocr["pages"]})
    for item in data["Case_Pages"][1:]:
        row, pages = cases[(item[0], item[1])]
        png = delivery_file(root, item[4])
        source = pages[item[2]]
        if (png != (root / row[5]).parent / source["image"] or file_hash(png) != source["sha256"]
                or item[6] != f"{row[9]}#page={item[2]}"):
            raise Pause(f"交付目录的页面引用不一致 {item[4]}")
        delivery_file(root, item[7])
    for item in data["Questions"][1:]:
        row, _ = cases[(item[2], item[3])]
        question = read_json(delivery_file(root, item[14]))
        ref = question["case"]["package_files"]
        if ([ref[name] for name in ("manifest", "ocr_json", "ocr_markdown", "cropped_pages_dir")]
                != [row[5], row[9], row[10], row[11]] or question["uid"] != item[0] or question["number"] != item[1]):
            raise Pause(f"交付目录的小题引用不一致 {item[14]}")
        for cell in [item[5], *item[6:11], item[12]]:
            if cell.startswith(f"完整內容見 overflow/{item[0]}/"):
                delivery_file(root, cell.removeprefix("完整內容見 "))


def export_delivery(session, ledger, cursor, target):
    try:
        session.drain(ledger)
    except AUDIT_ERRORS as error:
        drain_error = str(error)
    else:
        drain_error = None
    progress(ledger, session.total)
    records, origins, checksums, audit, missing = audit_questions(session, ledger, cursor)
    if drain_error is not None:
        missing["integrity_errors"].append({"stage": "offline_ocr", "reason": drain_error})
        audit["complete"] = False
    report = ledger.root / "audit"
    atomic_json(report / "quality-audit.json", audit)
    atomic_json(report / "missing.json", missing)
    LOG.info("质量审计与缺失清单 %s", report)
    if not audit["complete"]:
        raise Pause(f"累计核验通过 {audit['verified_questions']}/{session.total} 题，详见 {report / 'missing.json'}")
    check_space(target.parent if target.parent.exists() else target.parent.parent, session.reserve_mib)

    def build(stage):
        tables = workbook_data(stage, records, origins, include_case_evidence=True)
        verify_delivery(stage, tables)
        write_xlsx(stage, tables)
        atomic_json(stage / "quality-audit.json", audit)
        atomic_json(stage / "missing.json", missing)

    identity = {"scope": ledger.scope.sequence_id, "run": session.run_id, "questions": checksums}
    publish(target, identity, build, phase="type2_delivery")
    ledger.finish_export(origins)
    LOG.info("已验证并导出 %d/%d 题，%d 个案例，%d 页 PDF。%s", len(records), session.total,
             audit["case_count"], audit["case_pages"], target / "Type2.xlsx")
