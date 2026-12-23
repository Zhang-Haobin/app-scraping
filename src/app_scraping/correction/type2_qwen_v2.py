"""Stage 2C short-ID, replayable Qwen JSON-Patch runner (`type2-full-v2`).

Improvements over frozen Stage 2B (`type2_qwen.py`):
- Per-batch short IDs (`q1..qN`, `p1:b0`, `p2:T1:r1c2`) with strict bidirectional mapping
  to canonical UIDs/coordinates and `before_sha256` (zero cross-batch ID reuse).
- Omits default `"readonly": false` on normal case items (emits `"readonly": true` only on blank/`—` cells).
- Stage 2C prompt mandates <=20-char minimal phrase patches, splitting multi-typo paragraphs,
  preserving `\\n` and quote hierarchy (`『』`/`「」`).
- Atomic checkpoint writes (`tmp` + `os.replace`) and hard budget cap (`500,000` NEW online tokens).
- Verified SHA256 reuse of Stage 2B pilot (20 Qs + 4 cases) without re-billing.

Never touches Stage 2B `type2_qwen.py`, never relaxes edit/numeric guardrails, never stores API keys.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .qwen import QuotaStopError, check_edit_magnitude, sanitize_error_text
from .rules import escape_snippet, unescape_snippet
from .type2_qwen import (
    BASE_URL,
    DEFAULT_MAX_JSON_RETRIES,
    DEFAULT_MAX_TOKENS,
    MODEL_NAME,
    _build_ssl_context,
    parse_type2_patches_json,
)
from .type2_rules import (
    PILOT_CASE_UIDS,
    PILOT_QUESTION_NUMBERS,
    QUESTION_FIELDS,
    case_version_key,
    check_type2_edit,
    text_sha256,
)
from .validation import check_work_outputs

PROMPT_VERSION_2C = "type2-full-v2"
DEFAULT_MAX_NEW_TOKENS_BUDGET = 500_000

TYPE2_SYSTEM_PROMPT_2C = """你是香港地產代理資格考試（EAQE）Type 2 個案題及共享查冊案例 PDF 的謹慎校對員。
你的唯一任務是在**盡量少改動**的前提下，輸出短語級局部替換補丁（JSON Patch）修復明顯 OCR 錯誤。
只允許修復：
1. OCR 明顯遺漏的「的」字或明顯重字（寧缺勿濫；法例簡稱與專有名詞內不要強加）。
2. 明顯的形近錯別字（如誤識的繁體/異體/簡體/日文符號），以及孤立殘留或配對錯誤的引號/括號。
3. 疑似殘損無法確定原文時不要硬猜，留空跳過。
補丁格式嚴格要求：
- **短語級最小補丁**：`old` 與 `new` 控制在 **20 字以內**（僅帶前後 2–4 字上下文確保唯一）；同一段落有多處錯字時，必須**拆成多條短補丁**，嚴禁貼上整段文字。
- **保留原有換行符 `\\n`**：切勿無故增刪或移動換行位置。
- **保留原有引號層級**：`『』` 殘缺應補回 `『』`，`「」` 補回 `「」`，嚴禁混改引號類型。
嚴格禁止：
- 禁止轉成簡體字或改用內地用語（保留香港繁體書面語如 `毋須`、`甚麼`、`釐定`、`按揭`、`物業`、`條例`）。
- 禁止改動白名單：`劏`、`枱`、`鰂`、`埗`、`羣`、`衞`、`邨`、`鈎`、`鉤`、`臨約`、`公契`、`送讓契`。
- 禁止改寫句式、語氣、法例解釋、否定詞、正確答案或含義。
- 禁止修改任何數字、百分比、金額、日期、年份、地址座數、通告編號、表格編號、文書編號或法例條號。
- 禁止填充空白單元格、修改標記為 `"readonly": true` 的單元格、增刪製表符或改變表格行列結構。
輸出必須為合法 JSON 對象（請使用輸入提供的批內短 `id`）：
- 題目批：`{"patches": [{"id": "q1", "field": "stem|option_a|...|explanation", "old": "原文短片段", "new": "修正後短片段"}]}`
- 案例批：`{"patches": [{"id": "p1:b3 或 p2:T1:r9c2", "field": "text", "old": "原文短片段", "new": "修正後短片段"}]}`
無須修改時返回 `{"patches": []}`。"""

PROMPT_SHA256_2C = sha256(TYPE2_SYSTEM_PROMPT_2C.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, value: Any) -> None:
    check_work_outputs(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _call_dashscope_2c(
    api_key: str,
    user_prompt: str,
    timeout: float = 120.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Tuple[str, int, int, int, float, str]:
    import urllib.error
    import urllib.request

    started = time.perf_counter()
    url = BASE_URL.rstrip("/") + "/chat/completions"
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": TYPE2_SYSTEM_PROMPT_2C},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "enable_thinking": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_build_ssl_context()) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = sanitize_error_text(exc.read().decode("utf-8", errors="replace")[:400])
        if exc.code == 403 or "AllocationQuota.FreeTierOnly" in err_body:
            raise QuotaStopError(f"HTTP {exc.code}: quota stop ({err_body})") from None
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from None
    except Exception as exc:
        raise RuntimeError(f"Request failed: {sanitize_error_text(str(exc))}") from None

    parsed = json.loads(raw)
    choice0 = (parsed.get("choices") or [{}])[0]
    content = (choice0.get("message") or {}).get("content") or ""
    finish_reason = str(choice0.get("finish_reason") or "")
    usage = parsed.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct_ = int(usage.get("completion_tokens", 0) or 0)
    tt = int(usage.get("total_tokens", 0) or (pt + ct_))
    return content, pt, ct_, tt, round((time.perf_counter() - started) * 1000, 1), finish_reason


def _get_q_field_val(q: Dict[str, Any], fld: str) -> str:
    if fld == "stem":
        return q["fields"]["stem"]
    if fld == "explanation":
        return q["fields"]["explanation"]
    return q["fields"]["options"][fld.split("_", 1)[1].upper()]


def _set_q_field_val(q: Dict[str, Any], fld: str, val: str) -> None:
    if fld == "stem":
        q["fields"]["stem"] = val
    elif fld == "explanation":
        q["fields"]["explanation"] = val
    else:
        q["fields"]["options"][fld.split("_", 1)[1].upper()] = val


def build_question_batch_prompt_2c(
    batch_qs: Sequence[Dict[str, Any]],
) -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Build compact short-ID prompt and strict bidirectional mapping for a question batch."""
    payload: List[Dict[str, Any]] = []
    short_to_canon: Dict[str, Dict[str, Any]] = {}
    q_by_short: Dict[str, Dict[str, Any]] = {}
    used_canon: set = set()
    for idx, q in enumerate(batch_qs, start=1):
        sid = f"q{idx}"
        uid = q["uid"]
        if uid in used_canon:
            raise ValueError(f"Duplicate question UID in batch: {uid}")
        used_canon.add(uid)
        opts = q["fields"]["options"]
        fields = {
            "stem": q["fields"]["stem"],
            "option_a": opts.get("A", ""),
            "option_b": opts.get("B", ""),
            "option_c": opts.get("C", ""),
            "option_d": opts.get("D", ""),
            "option_e": opts.get("E", ""),
            "explanation": q["fields"]["explanation"],
        }
        non_empty = {k: v for k, v in fields.items() if v}
        short_to_canon[sid] = {
            "target_id": uid,
            "number": q["number"],
            "field_sha256": {k: text_sha256(v) for k, v in non_empty.items()},
        }
        q_by_short[sid] = q
        payload.append({"id": sid, "n": q["number"], "fields": non_empty})
    prompt = "請校對以下 Type 2 題目（返回短語級 JSON Patch，<=20字，使用短 id）：\n" + json.dumps(payload, ensure_ascii=False)
    return prompt, short_to_canon, q_by_short


def build_case_batch_prompt_2c(
    case_uid: str,
    page_chunk: Sequence[Dict[str, Any]],
) -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, Tuple[Dict[str, Any], bool]]]:
    """Build compact short-ID case prompt (omits default readonly:false) with exact mapping."""
    payload: List[Dict[str, Any]] = []
    short_to_canon: Dict[str, Dict[str, Any]] = {}
    ref_by_short: Dict[str, Tuple[Dict[str, Any], bool]] = {}
    used_canon: set = set()

    for pg in page_chunk:
        pnum = pg["page"]
        items: List[Dict[str, Any]] = []
        for bi, b in enumerate(pg["blocks"]):
            sid = f"p{pnum}:b{bi}"
            cid = f"{case_uid}:p{pnum}:block:{bi}"
            if sid in short_to_canon or cid in used_canon:
                raise ValueError(f"Short/canonical ID collision in batch: {sid} / {cid}")
            used_canon.add(cid)
            txt = b.get("text", "")
            short_to_canon[sid] = {"target_id": cid, "field": "text", "is_cell": False, "before_sha256": text_sha256(txt)}
            ref_by_short[sid] = (b, False)
            items.append({"id": sid, "text": txt})  # omit default readonly:false
        for t in pg["tables"]:
            tid = t["id"]
            for cell in t["cells"]:
                sid = f"p{pnum}:{tid}:r{cell['row']}c{cell['column']}"
                cid = f"{case_uid}:p{pnum}:{tid}:r{cell['row']}c{cell['column']}"
                if sid in short_to_canon or cid in used_canon:
                    raise ValueError(f"Short/canonical ID collision in batch: {sid} / {cid}")
                used_canon.add(cid)
                txt = cell.get("text", "")
                ro = (not txt.strip()) or (txt.strip() == "—")
                short_to_canon[sid] = {"target_id": cid, "field": "text", "is_cell": True, "before_sha256": text_sha256(txt)}
                ref_by_short[sid] = (cell, True)
                entry: Dict[str, Any] = {"id": sid, "text": txt}
                if ro:
                    entry["readonly"] = True
                items.append(entry)
        payload.append({"page": pnum, "items": items})

    prompt = (
        "請校對以下共享案例頁面（readonly=true 或空單元格嚴禁修改；省略 readonly 代表可校對；"
        "返回短語級 JSON Patch，<=20字，使用短 id）：\n" + json.dumps(payload, ensure_ascii=False)
    )
    return prompt, short_to_canon, ref_by_short


def verify_and_extract_2b_pilot_reuse(
    questions: Sequence[Dict[str, Any]],
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    pilot_dir: Path,
) -> Dict[str, Any]:
    """Strictly validate Stage 2B pilot input hashes and extract reusable AI decisions."""
    pre_path = pilot_dir / "pre_qwen_input.json"
    ckpt_path = pilot_dir / "qwen_pilot" / "checkpoint.json"
    if not pre_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Stage 2B pilot artifacts missing under {pilot_dir}")

    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    if ckpt.get("stopped_reason") is not None or len(ckpt.get("completed_batches", [])) != 11:
        raise ValueError(f"Stage 2B pilot checkpoint is incomplete: {ckpt.get('completed_batches')} stopped={ckpt.get('stopped_reason')}")

    # Verify all 20 pilot questions match pre_qwen_input field-by-field SHA256.
    cur_q_by_uid = {q["uid"]: q for q in questions}
    pilot_q_uids: set = set()
    for pq in pre["questions"]:
        uid = pq["uid"]
        if uid not in cur_q_by_uid:
            raise ValueError(f"Pilot question UID missing from Stage 2C source: {uid}")
        cq = cur_q_by_uid[uid]
        for fld in QUESTION_FIELDS:
            if text_sha256(_get_q_field_val(pq, fld)) != text_sha256(_get_q_field_val(cq, fld)):
                raise ValueError(f"Pilot reuse hash mismatch on Q{pq['number']} ({uid}) field={fld}")
        pilot_q_uids.add(uid)

    # Verify all 4 pilot cases (18 pages) match pre_qwen_input block/cell SHA256.
    pilot_case_uids: set = set()
    for key_str, ppages in pre["cases"].items():
        uid, cap, ocr = key_str.split("|")
        ck = (uid, cap, ocr)
        if ck not in cases:
            raise ValueError(f"Pilot case version missing from Stage 2C source: {ck}")
        cpages = cases[ck]
        if len(ppages) != len(cpages):
            raise ValueError(f"Pilot case page count mismatch: {uid}")
        for ppg, cpg in zip(ppages, cpages):
            if ppg["page"] != cpg["page"]:
                raise ValueError(f"Pilot case page order mismatch: {uid}")
            if [text_sha256(b.get("text", "")) for b in ppg["blocks"]] != [text_sha256(b.get("text", "")) for b in cpg["blocks"]]:
                raise ValueError(f"Pilot reuse block hash mismatch on {uid} p{ppg['page']}")
            pt_sig = [(t["id"], t["row_count"], t["column_count"], [(c["row"], c["column"], text_sha256(c.get("text", ""))) for c in t["cells"]]) for t in ppg["tables"]]
            ct_sig = [(t["id"], t["row_count"], t["column_count"], [(c["row"], c["column"], text_sha256(c.get("text", ""))) for c in t["cells"]]) for t in cpg["tables"]]
            if pt_sig != ct_sig:
                raise ValueError(f"Pilot reuse table hash mismatch on {uid} p{ppg['page']}")
        pilot_case_uids.add(uid)

    return {
        "source_run_id": pilot_dir.name,
        "pilot_prompt_version": ckpt.get("prompt_version"),
        "pilot_system_prompt_sha256": ckpt.get("system_prompt_sha256"),
        "reused_batches": list(ckpt["completed_batches"]),
        "reused_usage": dict(ckpt["usage"]),
        "reused_decisions": list(ckpt["decisions"]),
        "pilot_q_uids": sorted(pilot_q_uids),
        "pilot_case_uids": sorted(pilot_case_uids),
        "pilot_case_pages": sum(len(v) for v in pre["cases"].values()),
    }


def _apply_question_patches_2c(
    short_to_canon: Dict[str, Dict[str, Any]],
    q_by_short: Dict[str, Dict[str, Any]],
    patches: Sequence[Any],
) -> List[Dict[str, Any]]:
    decisions: List[Dict[str, Any]] = []
    for p in patches:
        if not isinstance(p, dict):
            decisions.append({"status": "skipped_invalid_patch", "reason": "not an object", "patch": p})
            continue
        sid = p.get("id") or p.get("target_id")
        fld, old, new = p.get("field"), p.get("old"), p.get("new")
        if sid not in short_to_canon or sid not in q_by_short or fld not in QUESTION_FIELDS:
            decisions.append({"short_id": sid, "target_id": None, "field": fld, "status": "skipped_invalid_target", "old": old, "new": new, "reason": "unknown batch short_id or field"})
            continue
        canon_uid = short_to_canon[sid]["target_id"]
        q = q_by_short[sid]
        if not isinstance(old, str) or not isinstance(new, str) or not old or old == new:
            decisions.append({"short_id": sid, "target_id": canon_uid, "number": q["number"], "field": fld, "status": "skipped_noop", "old": old, "new": new, "reason": "empty or unchanged"})
            continue
        cur = _get_q_field_val(q, fld)
        if cur.count(old) != 1:
            decisions.append({"short_id": sid, "target_id": canon_uid, "number": q["number"], "field": fld, "status": "skipped_not_unique", "old": escape_snippet(old), "new": escape_snippet(new), "reason": f"match_count={cur.count(old)}"})
            continue
        mag = check_edit_magnitude(old, new)
        if mag is not None:
            decisions.append({"short_id": sid, "target_id": canon_uid, "number": q["number"], "field": fld, "status": f"rejected:{mag[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": mag[1]})
            continue
        cand = cur.replace(old, new, 1)
        inv = check_type2_edit(cur, cand, "qwen_type2_full_2c", is_table_cell=False)
        if inv is not None:
            decisions.append({"short_id": sid, "target_id": canon_uid, "number": q["number"], "field": fld, "status": f"rejected:{inv[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": inv[1]})
            continue
        _set_q_field_val(q, fld, cand)
        decisions.append({
            "short_id": sid, "target_id": canon_uid, "number": q["number"], "field": fld,
            "status": "applied", "old": escape_snippet(old), "new": escape_snippet(new),
            "reason": "", "before_sha256": text_sha256(cur), "after_sha256": text_sha256(cand),
        })
    return decisions


def _apply_case_patches_2c(
    short_to_canon: Dict[str, Dict[str, Any]],
    ref_by_short: Dict[str, Tuple[Dict[str, Any], bool]],
    patches: Sequence[Any],
) -> List[Dict[str, Any]]:
    decisions: List[Dict[str, Any]] = []
    for p in patches:
        if not isinstance(p, dict):
            decisions.append({"status": "skipped_invalid_patch", "reason": "not an object", "patch": p})
            continue
        sid = p.get("id") or p.get("target_id")
        old, new = p.get("old"), p.get("new")
        if sid not in short_to_canon or sid not in ref_by_short:
            decisions.append({"short_id": sid, "target_id": None, "field": "text", "status": "skipped_invalid_target", "old": old, "new": new, "reason": "unknown batch short_id"})
            continue
        canon_id = short_to_canon[sid]["target_id"]
        obj, is_cell = ref_by_short[sid]
        cur = obj.get("text", "")
        if not isinstance(old, str) or not isinstance(new, str) or not old or old == new:
            decisions.append({"short_id": sid, "target_id": canon_id, "field": "text", "status": "skipped_noop", "old": old, "new": new, "reason": "empty or unchanged"})
            continue
        if is_cell and (not cur.strip() or cur.strip() == "—"):
            decisions.append({"short_id": sid, "target_id": canon_id, "field": "text", "status": "rejected:readonly_cell", "old": escape_snippet(old), "new": escape_snippet(new), "reason": "blank or dash cell forbidden"})
            continue
        if cur.count(old) != 1:
            decisions.append({"short_id": sid, "target_id": canon_id, "field": "text", "status": "skipped_not_unique", "old": escape_snippet(old), "new": escape_snippet(new), "reason": f"match_count={cur.count(old)}"})
            continue
        mag = check_edit_magnitude(old, new)
        if mag is not None:
            decisions.append({"short_id": sid, "target_id": canon_id, "field": "text", "status": f"rejected:{mag[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": mag[1]})
            continue
        cand = cur.replace(old, new, 1)
        inv = check_type2_edit(cur, cand, "qwen_type2_full_2c", is_table_cell=is_cell)
        if inv is not None:
            decisions.append({"short_id": sid, "target_id": canon_id, "field": "text", "status": f"rejected:{inv[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": inv[1]})
            continue
        obj["text"] = cand
        decisions.append({
            "short_id": sid, "target_id": canon_id, "field": "text",
            "status": "applied", "old": escape_snippet(old), "new": escape_snippet(new),
            "reason": "", "before_sha256": text_sha256(cur), "after_sha256": text_sha256(cand),
        })
    return decisions


def reapply_canonical_decisions(
    qs_out: Sequence[Dict[str, Any]],
    cs_out: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    decisions: Sequence[Dict[str, Any]],
) -> None:
    """Re-apply canonical `applied` decisions idempotently (works for both 2B reused and 2C saved)."""
    q_by_uid = {q["uid"]: q for q in qs_out}
    c_refs: Dict[str, Dict[str, Any]] = {}
    for ck, pages in cs_out.items():
        for pg in pages:
            pnum = pg["page"]
            for bi, b in enumerate(pg["blocks"]):
                c_refs[f"{ck[0]}:p{pnum}:block:{bi}"] = b
            for t in pg["tables"]:
                for cell in t["cells"]:
                    c_refs[f"{ck[0]}:p{pnum}:{t['id']}:r{cell['row']}c{cell['column']}"] = cell

    for d in decisions:
        if d.get("status") != "applied":
            continue
        old_val = unescape_snippet(str(d.get("old", "")))
        new_val = unescape_snippet(str(d.get("new", "")))
        tid = d.get("target_id")
        if d.get("kind") == "question" and tid in q_by_uid:
            q = q_by_uid[tid]
            fld = d["field"]
            cur = _get_q_field_val(q, fld)
            if d.get("after_sha256") and text_sha256(cur) == d["after_sha256"]:
                continue
            if cur.count(old_val) == 1:
                _set_q_field_val(q, fld, cur.replace(old_val, new_val, 1))
        elif d.get("kind") == "case" and tid in c_refs:
            obj = c_refs[tid]
            cur = obj.get("text", "")
            if d.get("after_sha256") and text_sha256(cur) == d["after_sha256"]:
                continue
            if cur.count(old_val) == 1:
                obj["text"] = cur.replace(old_val, new_val, 1)


def build_stage2c_schedule(
    questions: Sequence[Dict[str, Any]],
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    *,
    exclude_q_uids: Sequence[str] = (),
    exclude_case_uids: Sequence[str] = (),
    batch_size_q: int = 5,
    pages_per_batch_c: int = 3,
) -> List[Tuple[str, str, Any]]:
    ex_q = set(exclude_q_uids)
    ex_c = set(exclude_case_uids)
    rem_qs = [q for q in questions if q["uid"] not in ex_q]
    rem_cs = {ck: pages for ck, pages in cases.items() if ck[0] not in ex_c}

    schedule: List[Tuple[str, str, Any]] = []
    for i in range(0, len(rem_qs), batch_size_q):
        schedule.append((f"q2c-{i // batch_size_q + 1:03d}", "question", rem_qs[i : i + batch_size_q]))
    c_idx = 0
    for ck, pages in rem_cs.items():
        for i in range(0, len(pages), pages_per_batch_c):
            c_idx += 1
            schedule.append((f"c2c-{c_idx:03d}", "case", (ck, pages[i : i + pages_per_batch_c])))
    return schedule


def run_stage2c_qwen(
    questions: Sequence[Dict[str, Any]],
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    out_dir: Path,
    *,
    reused_pilot: Dict[str, Any],
    batch_size_q: int = 5,
    pages_per_batch_c: int = 3,
    sleep_seconds: float = 0.8,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_json_retries: int = DEFAULT_MAX_JSON_RETRIES,
    max_new_total_tokens: int = DEFAULT_MAX_NEW_TOKENS_BUDGET,
    replay_dir: Optional[Path] = None,
    caller: Optional[Callable[[str], Tuple[Any, ...]]] = None,
) -> Dict[str, Any]:
    """Run (live/injected) or 100% offline replay the Stage 2C new batches (404 Qs + 27 cases)."""
    check_work_outputs(out_dir / "checkpoint.json")
    batches_dir = out_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"

    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    done_ids = set(ckpt.get("completed_batches", []))
    new_usage = dict(ckpt.get("new_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}))
    new_decisions: List[Dict[str, Any]] = list(ckpt.get("new_decisions", []))

    qs_out = [json.loads(json.dumps(q, ensure_ascii=False)) for q in questions]
    for orig, copied in zip(questions, qs_out):
        if isinstance(orig.get("case"), tuple):
            copied["case"] = tuple(orig["case"])
    cs_out = {ck: json.loads(json.dumps(pages, ensure_ascii=False)) for ck, pages in cases.items()}

    # Apply verified Stage 2B pilot decisions first, then any already-completed Stage 2C decisions.
    reapply_canonical_decisions(qs_out, cs_out, reused_pilot["reused_decisions"])
    if new_decisions:
        reapply_canonical_decisions(qs_out, cs_out, new_decisions)

    schedule = build_stage2c_schedule(
        qs_out, cs_out,
        exclude_q_uids=reused_pilot["pilot_q_uids"],
        exclude_case_uids=reused_pilot["pilot_case_uids"],
        batch_size_q=batch_size_q,
        pages_per_batch_c=pages_per_batch_c,
    )

    live_caller = caller
    if replay_dir is None and live_caller is None:
        api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set in the current environment.")
        live_caller = lambda prompt: _call_dashscope_2c(api_key, prompt, max_tokens=max_tokens)

    stopped_reason: Optional[str] = None
    for idx, (bid, kind, payload) in enumerate(schedule):
        if bid in done_ids:
            continue
        if new_usage["total_tokens"] >= max_new_total_tokens:
            stopped_reason = "token_budget_exceeded"
            break

        if kind == "question":
            user_prompt, short_map, q_by_short = build_question_batch_prompt_2c(payload)
            target_meta: Any = [q["uid"] for q in payload]
        else:
            ck, page_chunk = payload
            user_prompt, short_map, ref_by_short = build_case_batch_prompt_2c(ck[0], page_chunk)
            target_meta = {"case_uid": ck[0], "case_version": case_version_key(ck), "pages": [p["page"] for p in page_chunk]}

        req_params: Dict[str, Any] = {
            "model": MODEL_NAME,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "prompt_version": PROMPT_VERSION_2C,
            "system_prompt_sha256": PROMPT_SHA256_2C,
            "short_id_mode": True,
            "omit_readonly_false": True,
        }

        failed_attempts: List[Dict[str, Any]] = []
        patches: Optional[List[Dict[str, Any]]] = None
        raw_content = ""
        finish_reason = ""
        pt = ct_ = tt = 0
        elapsed_ms = 0.0

        if replay_dir is not None:
            saved = json.loads((replay_dir / "batches" / f"{bid}.json").read_text(encoding="utf-8"))
            if isinstance(saved.get("request_params"), dict):
                req_params = saved["request_params"]
            # Sanity check short_id_map matches so replay cannot drift across batches
            if saved.get("short_id_map") and saved["short_id_map"] != short_map:
                raise ValueError(f"short_id_map mismatch on replay batch {bid}")
            raw_content = saved["raw_response_content"]
            finish_reason = str(saved.get("finish_reason", ""))
            pt = int(saved["usage"]["prompt_tokens"])
            ct_ = int(saved["usage"]["completion_tokens"])
            tt = int(saved["usage"]["total_tokens"])
            elapsed_ms = float(saved.get("elapsed_ms", 0.0))
            try:
                patches = parse_type2_patches_json(raw_content)
            except Exception as exc:
                failed_attempts.append({
                    "attempt": 1, "finish_reason": finish_reason,
                    "raw_response_content": raw_content,
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct_, "total_tokens": tt},
                    "parse_error": str(exc),
                })
        else:
            attempts_allowed = max(1, max_json_retries + 1)
            for attempt in range(1, attempts_allowed + 1):
                try:
                    res_tup = live_caller(user_prompt)  # type: ignore[misc]
                    if len(res_tup) == 6:
                        raw_content, pt, ct_, tt, elapsed_ms, finish_reason = res_tup
                    else:
                        raw_content, pt, ct_, tt, elapsed_ms = res_tup
                        finish_reason = "unknown"
                except QuotaStopError as exc:
                    stopped_reason = "quota_403"
                    print(f"STOPPING ({bid}): {sanitize_error_text(str(exc))}")
                    break
                except Exception as exc:
                    stopped_reason = f"api_error:{bid}"
                    print(f"STOPPING ({bid}): {sanitize_error_text(str(exc))}")
                    break

                new_usage["prompt_tokens"] += pt
                new_usage["completion_tokens"] += ct_
                new_usage["total_tokens"] += tt
                try:
                    patches = parse_type2_patches_json(raw_content)
                    break
                except Exception as exc:
                    failed_attempts.append({
                        "attempt": attempt, "finish_reason": finish_reason,
                        "raw_response_content": raw_content,
                        "usage": {"prompt_tokens": pt, "completion_tokens": ct_, "total_tokens": tt},
                        "parse_error": str(exc),
                    })
                    if new_usage["total_tokens"] >= max_new_total_tokens:
                        stopped_reason = "token_budget_exceeded"
                        break
                    if attempt < attempts_allowed and sleep_seconds > 0:
                        time.sleep(min(2.0 ** (attempt - 1), 4.0))

            if stopped_reason is not None:
                _atomic_write_json(batches_dir / f"{bid}.json", {
                    "batch_id": bid, "kind": kind, "targets": target_meta,
                    "request_params": req_params, "short_id_map": short_map,
                    "user_prompt": user_prompt, "raw_response_content": raw_content,
                    "finish_reason": finish_reason,
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct_, "total_tokens": tt},
                    "failed_attempts": failed_attempts, "stopped_reason": stopped_reason,
                })
                break

        if patches is None:
            stopped_reason = f"invalid_json:{bid}"
            _atomic_write_json(batches_dir / f"{bid}.json", {
                "batch_id": bid, "kind": kind, "targets": target_meta,
                "request_params": req_params, "short_id_map": short_map,
                "user_prompt": user_prompt, "raw_response_content": raw_content,
                "finish_reason": finish_reason,
                "usage": {"prompt_tokens": pt, "completion_tokens": ct_, "total_tokens": tt},
                "failed_attempts": failed_attempts,
                "parse_error": failed_attempts[-1]["parse_error"] if failed_attempts else "unknown",
            })
            break

        if kind == "question":
            decs = _apply_question_patches_2c(short_map, q_by_short, patches)
        else:
            decs = _apply_case_patches_2c(short_map, ref_by_short, patches)
        for d in decs:
            d["batch_id"] = bid
            d["kind"] = kind

        if replay_dir is not None:
            new_usage["prompt_tokens"] += pt
            new_usage["completion_tokens"] += ct_
            new_usage["total_tokens"] += tt
        done_ids.add(bid)
        new_decisions.extend(decs)

        batch_record: Dict[str, Any] = {
            "batch_id": bid, "kind": kind, "targets": target_meta,
            "request_params": req_params, "short_id_map": short_map,
            "user_prompt": user_prompt, "raw_response_content": raw_content,
            "finish_reason": finish_reason,
            "usage": {"prompt_tokens": pt, "completion_tokens": ct_, "total_tokens": tt},
            "elapsed_ms": elapsed_ms, "candidate_patches": patches, "decisions": decs,
        }
        if failed_attempts:
            batch_record["failed_attempts"] = failed_attempts
        _atomic_write_json(batches_dir / f"{bid}.json", batch_record)

        _atomic_write_json(ckpt_path, {
            "model": MODEL_NAME,
            "prompt_version": PROMPT_VERSION_2C,
            "system_prompt_sha256": PROMPT_SHA256_2C,
            "max_new_total_tokens": max_new_total_tokens,
            "reused_2b_run_id": reused_pilot["source_run_id"],
            "reused_2b_batches": reused_pilot["reused_batches"],
            "reused_2b_usage": reused_pilot["reused_usage"],
            "completed_batches": sorted(done_ids),
            "total_new_batches": len(schedule),
            "new_usage": new_usage,
            "new_decisions": new_decisions,
            "stopped_reason": None,
        })
        print(
            f"[{bid} {len(done_ids)}/{len(schedule)}] kind={kind} finish={finish_reason} "
            f"patches={len(patches)} applied={sum(1 for d in decs if d['status']=='applied')} "
            f"tokens(p={pt},c={ct_},t={tt}) new_cum={new_usage['total_tokens']}/{max_new_total_tokens}"
        )
        if replay_dir is None and idx < len(schedule) - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if stopped_reason is not None:
        _atomic_write_json(ckpt_path, {
            "model": MODEL_NAME,
            "prompt_version": PROMPT_VERSION_2C,
            "system_prompt_sha256": PROMPT_SHA256_2C,
            "max_new_total_tokens": max_new_total_tokens,
            "reused_2b_run_id": reused_pilot["source_run_id"],
            "reused_2b_batches": reused_pilot["reused_batches"],
            "reused_2b_usage": reused_pilot["reused_usage"],
            "completed_batches": sorted(done_ids),
            "total_new_batches": len(schedule),
            "new_usage": new_usage,
            "new_decisions": new_decisions,
            "stopped_reason": stopped_reason,
        })

    combined_usage = {
        "prompt_tokens": reused_pilot["reused_usage"]["prompt_tokens"] + new_usage["prompt_tokens"],
        "completion_tokens": reused_pilot["reused_usage"]["completion_tokens"] + new_usage["completion_tokens"],
        "total_tokens": reused_pilot["reused_usage"]["total_tokens"] + new_usage["total_tokens"],
    }
    return {
        "questions": qs_out,
        "cases": cs_out,
        "completed_batches": sorted(done_ids),
        "total_new_batches": len(schedule),
        "reused_2b_usage": reused_pilot["reused_usage"],
        "new_usage": new_usage,
        "combined_usage": combined_usage,
        "reused_decisions": reused_pilot["reused_decisions"],
        "new_decisions": new_decisions,
        "stopped_reason": stopped_reason,
        "mode": "replay" if replay_dir is not None else "live_or_injected",
    }
