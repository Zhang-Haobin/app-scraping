"""Fully replayable Qwen JSON-Patch proofreader for Type 2 pilot (11 batches).

Saves EVERY batch's request parameters (credential-free), prompt hash, raw model response,
token usage, candidate patches, and accept/reject reasons under `data/corrections/<run-id>/qwen_pilot/`
so future runs can replay 100% offline.

Never stores or prints `DASHSCOPE_API_KEY`.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from .qwen import (
    QuotaStopError,
    check_edit_magnitude,
    sanitize_error_text,
    strip_code_fences,
)
from .rules import escape_snippet
from .type2_rules import (
    QUESTION_FIELDS,
    case_version_key,
    check_type2_edit,
    text_sha256,
)
from .validation import check_work_outputs

BASE_URL = "https://ws-025pzrbvsqm9eg4h.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen3.8-27b"
PROMPT_VERSION = "type2-pilot-v1"

TYPE2_SYSTEM_PROMPT = """你是香港地產代理資格考試（EAQE）Type 2 個案題及共享查冊案例 PDF 的謹慎校對員。
你的唯一任務是在**盡量少改動**的前提下，輸出局部替換補丁（JSON Patch）修復明顯 OCR 錯誤。
只允許修復：
1. OCR 明顯遺漏的「的」字或明顯重字（寧缺勿濫；法例簡稱與專有名詞內不要強加）。
2. 明顯的形近錯別字（如誤識的繁體/異體/日文假名符號），以及孤立殘留或配對錯誤的引號/括號（如 `“`/`”`、`『`/`』`、`「`/`」`）。
3. 疑似殘損無法確定原文時不要硬猜，留空跳過。
嚴格禁止：
- 禁止轉成簡體字或改用內地用語（保留香港繁體書面語如 `毋須`、`甚麼`、`釐定`、`按揭`、`物業`、`條例`）。
- 禁止改動白名單：`劏`、`枱`、`鰂`、`埗`、`羣`、`衞`、`邨`、`鈎`、`鉤`、`臨約`、`公契`、`送讓契`。
- 禁止改寫句式、語氣、法例解釋或答案含義。
- 禁止修改任何數字、百分比、金額、日期、年份、通告編號、表格編號、文書類編號或法例條號。
- 禁止填充空白單元格、修改標記為 `readonly: true` 的單元格、增刪製表符或改變表格行列結構。
輸出必須為合法 JSON 對象：
- 題目批：`{"patches": [{"target_id": "question_uid", "field": "stem|option_a|...|explanation", "old": "原文短片段", "new": "修正後短片段"}]}`
- 案例批：`{"patches": [{"target_id": "case_uid:p页码:block:序号 或 case_uid:p页码:T表号:r行c列", "field": "text", "old": "原文短片段", "new": "修正後短片段"}]}`
無須修改時返回 `{"patches": []}`。"""

PROMPT_SHA256 = sha256(TYPE2_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
DEFAULT_MAX_TOKENS = 2048
DEFAULT_MAX_JSON_RETRIES = 2
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_type2_patches_json(raw_text: str) -> List[Dict[str, Any]]:
    """Tolerantly parse Type 2 JSON patches from object, bare array, or fenced/wrapped text."""
    text = THINK_TAG_RE.sub("", raw_text or "").strip()
    cleaned = strip_code_fences(text)

    def _extract(value: Any) -> List[Dict[str, Any]]:
        if isinstance(value, dict) and isinstance(value.get("patches"), list):
            return value["patches"]
        if isinstance(value, list):
            return value
        raise ValueError("Model JSON output must be {'patches': [...]} or a JSON array.")

    try:
        return _extract(json.loads(cleaned))
    except json.JSONDecodeError:
        pass

    # Fallback: decode the first valid JSON object/array embedded after/before prose.
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                value, _end = decoder.raw_decode(cleaned[idx:])
                return _extract(value)
            except (json.JSONDecodeError, ValueError):
                continue
    raise ValueError("No valid JSON patches payload found in model response.")


def _reapply_saved_decisions(
    qs_out: Sequence[Dict[str, Any]],
    cs_out: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    decisions: Sequence[Dict[str, Any]],
) -> None:
    """Re-apply previously saved `applied` decisions so resumed outputs match uninterrupted runs."""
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

    from .rules import unescape_snippet

    for d in decisions:
        if d.get("status") != "applied":
            continue
        old_val = unescape_snippet(str(d.get("old", "")))
        new_val = unescape_snippet(str(d.get("new", "")))
        if d.get("kind") == "question" and d.get("target_id") in q_by_uid:
            q = q_by_uid[d["target_id"]]
            fld = d["field"]
            cur = (
                q["fields"]["stem"] if fld == "stem"
                else q["fields"]["explanation"] if fld == "explanation"
                else q["fields"]["options"][fld.split("_", 1)[1].upper()]
            )
            if d.get("after_sha256") and text_sha256(cur) == d["after_sha256"]:
                continue
            if cur.count(old_val) == 1:
                cand = cur.replace(old_val, new_val, 1)
                if fld == "stem":
                    q["fields"]["stem"] = cand
                elif fld == "explanation":
                    q["fields"]["explanation"] = cand
                else:
                    q["fields"]["options"][fld.split("_", 1)[1].upper()] = cand
        elif d.get("kind") == "case" and d.get("target_id") in c_refs:
            obj = c_refs[d["target_id"]]
            cur = obj.get("text", "")
            if d.get("after_sha256") and text_sha256(cur) == d["after_sha256"]:
                continue
            if cur.count(old_val) == 1:
                obj["text"] = cur.replace(old_val, new_val, 1)


def _build_ssl_context() -> ssl.SSLContext:
    paths = ssl.get_default_verify_paths()
    if paths.cafile or paths.capath:
        return ssl.create_default_context()
    try:
        import certifi  # type: ignore[import-not-found]
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    if Path("/etc/ssl/cert.pem").exists():
        return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return ssl.create_default_context()


def _call_dashscope(
    api_key: str,
    user_prompt: str,
    timeout: float = 120.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Tuple[str, int, int, int, float, str]:
    started = time.perf_counter()
    url = BASE_URL.rstrip("/") + "/chat/completions"
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": TYPE2_SYSTEM_PROMPT},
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


def _question_user_prompt(batch_qs: Sequence[Dict[str, Any]]) -> str:
    payload = []
    for q in batch_qs:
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
        payload.append({"target_id": q["uid"], "number": q["number"], "fields": {k: v for k, v in fields.items() if v}})
    return "請校對以下 Type 2 題目並僅返回 JSON Patch：\n" + json.dumps(payload, ensure_ascii=False)


def _case_user_prompt(case_uid: str, pages: Sequence[Dict[str, Any]]) -> str:
    payload = []
    for pg in pages:
        pnum = pg["page"]
        items = []
        for bi, b in enumerate(pg["blocks"]):
            items.append({"target_id": f"{case_uid}:p{pnum}:block:{bi}", "readonly": False, "text": b.get("text", "")})
        for t in pg["tables"]:
            tid = t["id"]
            for cell in t["cells"]:
                txt = cell.get("text", "")
                ro = (not txt.strip()) or (txt.strip() == "—")
                items.append({
                    "target_id": f"{case_uid}:p{pnum}:{tid}:r{cell['row']}c{cell['column']}",
                    "readonly": ro,
                    "text": txt,
                })
        payload.append({"page": pnum, "items": items})
    return "請校對以下共享案例頁面（readonly=true 或空單元格嚴禁修改），僅返回 JSON Patch：\n" + json.dumps(payload, ensure_ascii=False)


def _apply_question_llm_patches(
    batch_map: Dict[str, Dict[str, Any]],
    patches: Sequence[Any],
) -> List[Dict[str, Any]]:
    decisions: List[Dict[str, Any]] = []
    for p in patches:
        if not isinstance(p, dict):
            decisions.append({"status": "skipped_invalid_patch", "reason": "not an object", "patch": p})
            continue
        tid, fld, old, new = p.get("target_id"), p.get("field"), p.get("old"), p.get("new")
        if tid not in batch_map or fld not in QUESTION_FIELDS:
            decisions.append({"target_id": tid, "field": fld, "status": "skipped_invalid_target", "old": old, "new": new, "reason": "unknown target_id or field"})
            continue
        if not isinstance(old, str) or not isinstance(new, str) or not old or old == new:
            decisions.append({"target_id": tid, "field": fld, "status": "skipped_noop", "old": old, "new": new, "reason": "empty or unchanged"})
            continue
        q = batch_map[tid]
        cur = q["fields"]["stem"] if fld == "stem" else q["fields"]["explanation"] if fld == "explanation" else q["fields"]["options"][fld.split("_", 1)[1].upper()]
        if cur.count(old) != 1:
            decisions.append({"target_id": tid, "field": fld, "status": "skipped_not_unique", "old": escape_snippet(old), "new": escape_snippet(new), "reason": f"match_count={cur.count(old)}"})
            continue
        mag = check_edit_magnitude(old, new)
        if mag is not None:
            decisions.append({"target_id": tid, "field": fld, "status": f"rejected:{mag[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": mag[1]})
            continue
        cand = cur.replace(old, new, 1)
        inv = check_type2_edit(cur, cand, "qwen_type2_pilot", is_table_cell=False)
        if inv is not None:
            decisions.append({"target_id": tid, "field": fld, "status": f"rejected:{inv[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": inv[1]})
            continue
        if fld == "stem":
            q["fields"]["stem"] = cand
        elif fld == "explanation":
            q["fields"]["explanation"] = cand
        else:
            q["fields"]["options"][fld.split("_", 1)[1].upper()] = cand
        decisions.append({"target_id": tid, "number": q["number"], "field": fld, "status": "applied", "old": escape_snippet(old), "new": escape_snippet(new), "reason": "", "before_sha256": text_sha256(cur), "after_sha256": text_sha256(cand)})
    return decisions


def _apply_case_llm_patches(
    item_refs: Dict[str, Tuple[Dict[str, Any], bool]],
    patches: Sequence[Any],
) -> List[Dict[str, Any]]:
    decisions: List[Dict[str, Any]] = []
    for p in patches:
        if not isinstance(p, dict):
            decisions.append({"status": "skipped_invalid_patch", "reason": "not an object", "patch": p})
            continue
        tid, old, new = p.get("target_id"), p.get("old"), p.get("new")
        if tid not in item_refs:
            decisions.append({"target_id": tid, "field": "text", "status": "skipped_invalid_target", "old": old, "new": new, "reason": "unknown case item target_id"})
            continue
        obj, is_cell = item_refs[tid]
        cur = obj.get("text", "")
        if not isinstance(old, str) or not isinstance(new, str) or not old or old == new:
            decisions.append({"target_id": tid, "field": "text", "status": "skipped_noop", "old": old, "new": new, "reason": "empty or unchanged"})
            continue
        if is_cell and (not cur.strip() or cur.strip() == "—"):
            decisions.append({"target_id": tid, "field": "text", "status": "rejected:readonly_cell", "old": escape_snippet(old), "new": escape_snippet(new), "reason": "blank or dash cell forbidden"})
            continue
        if cur.count(old) != 1:
            decisions.append({"target_id": tid, "field": "text", "status": "skipped_not_unique", "old": escape_snippet(old), "new": escape_snippet(new), "reason": f"match_count={cur.count(old)}"})
            continue
        mag = check_edit_magnitude(old, new)
        if mag is not None:
            decisions.append({"target_id": tid, "field": "text", "status": f"rejected:{mag[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": mag[1]})
            continue
        cand = cur.replace(old, new, 1)
        inv = check_type2_edit(cur, cand, "qwen_type2_pilot", is_table_cell=is_cell)
        if inv is not None:
            decisions.append({"target_id": tid, "field": "text", "status": f"rejected:{inv[0]}", "old": escape_snippet(old), "new": escape_snippet(new), "reason": inv[1]})
            continue
        obj["text"] = cand
        decisions.append({"target_id": tid, "field": "text", "status": "applied", "old": escape_snippet(old), "new": escape_snippet(new), "reason": "", "before_sha256": text_sha256(cur), "after_sha256": text_sha256(cand)})
    return decisions


def run_pilot_qwen(
    questions: Sequence[Dict[str, Any]],
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    out_dir: Path,
    *,
    batch_size_q: int = 5,
    pages_per_batch_c: int = 3,
    sleep_seconds: float = 1.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_json_retries: int = DEFAULT_MAX_JSON_RETRIES,
    max_total_tokens: int = 120000,
    replay_dir: Optional[Path] = None,
    caller: Optional[Callable[[str], Tuple[Any, ...]]] = None,
) -> Dict[str, Any]:
    """Run (live or injected) or replay the 11-batch Type 2 pilot Qwen proofread."""
    check_work_outputs(out_dir / "checkpoint.json")
    batches_dir = out_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"

    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    done_ids = set(ckpt.get("completed_batches", []))
    usage = ckpt.get("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    all_decisions: List[Dict[str, Any]] = list(ckpt.get("decisions", []))

    qs_out = [json.loads(json.dumps(q, ensure_ascii=False)) for q in questions]
    for orig, copied in zip(questions, qs_out):
        if isinstance(orig.get("case"), tuple):
            copied["case"] = tuple(orig["case"])
    cs_out = {ck: json.loads(json.dumps(pages, ensure_ascii=False)) for ck, pages in cases.items()}
    # Ensure resumed runs carry forward all previously applied checkpoint edits.
    if all_decisions:
        _reapply_saved_decisions(qs_out, cs_out, all_decisions)

    # Build exact 11-batch schedule.
    schedule: List[Tuple[str, str, Any]] = []
    for i in range(0, len(qs_out), batch_size_q):
        schedule.append((f"q-{i // batch_size_q + 1:02d}", "question", qs_out[i : i + batch_size_q]))
    c_idx = 0
    for ck, pages in cs_out.items():
        for i in range(0, len(pages), pages_per_batch_c):
            c_idx += 1
            schedule.append((f"c-{c_idx:02d}", "case", (ck, pages[i : i + pages_per_batch_c])))

    live_caller = caller
    if replay_dir is None and live_caller is None:
        api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set in the current environment.")
        live_caller = lambda prompt: _call_dashscope(api_key, prompt, max_tokens=max_tokens)

    stopped_reason: Optional[str] = None
    for idx, (bid, kind, payload) in enumerate(schedule):
        if bid in done_ids:
            continue
        if usage["total_tokens"] >= max_total_tokens:
            stopped_reason = "token_budget_exceeded"
            break

        if kind == "question":
            user_prompt = _question_user_prompt(payload)
            target_meta = [q["uid"] for q in payload]
        else:
            ck, page_chunk = payload
            user_prompt = _case_user_prompt(ck[0], page_chunk)
            target_meta = {"case_uid": ck[0], "case_version": case_version_key(ck), "pages": [p["page"] for p in page_chunk]}

        req_params = {
            "model": MODEL_NAME,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "prompt_version": PROMPT_VERSION,
            "system_prompt_sha256": PROMPT_SHA256,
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
                    print(f"STOPPING ({bid}): {sanitize_error_text(str(exc))}", file=sys.stderr)
                    break
                except Exception as exc:
                    stopped_reason = f"api_error:{bid}"
                    print(f"STOPPING ({bid}): {sanitize_error_text(str(exc))}", file=sys.stderr)
                    break

                # Charge every billed attempt into cumulative usage.
                usage["prompt_tokens"] += pt
                usage["completion_tokens"] += ct_
                usage["total_tokens"] += tt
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
                    print(
                        f"  [{bid}] JSON parse failed attempt {attempt}/{attempts_allowed} "
                        f"(finish_reason={finish_reason!r}): {exc}",
                        file=sys.stderr,
                    )
                    if attempt < attempts_allowed and sleep_seconds > 0:
                        time.sleep(min(2.0 ** (attempt - 1), 4.0))

            if stopped_reason is not None:
                break

        if patches is None:
            stopped_reason = f"invalid_json:{bid}"
            (batches_dir / f"{bid}.json").write_text(json.dumps({
                "batch_id": bid, "kind": kind, "targets": target_meta, "request_params": req_params,
                "user_prompt": user_prompt, "raw_response_content": raw_content,
                "finish_reason": finish_reason,
                "usage": {"prompt_tokens": pt, "completion_tokens": ct_, "total_tokens": tt},
                "failed_attempts": failed_attempts,
                "parse_error": failed_attempts[-1]["parse_error"] if failed_attempts else "unknown",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            break

        if kind == "question":
            bmap = {q["uid"]: q for q in payload}
            decs = _apply_question_llm_patches(bmap, patches)
        else:
            ck, page_chunk = payload
            refs: Dict[str, Tuple[Dict[str, Any], bool]] = {}
            for pg in page_chunk:
                pnum = pg["page"]
                for bi, b in enumerate(pg["blocks"]):
                    refs[f"{ck[0]}:p{pnum}:block:{bi}"] = (b, False)
                for t in pg["tables"]:
                    for cell in t["cells"]:
                        refs[f"{ck[0]}:p{pnum}:{t['id']}:r{cell['row']}c{cell['column']}"] = (cell, True)
            decs = _apply_case_llm_patches(refs, patches)

        for d in decs:
            d["batch_id"] = bid
            d["kind"] = kind

        if replay_dir is not None:
            usage["prompt_tokens"] += pt
            usage["completion_tokens"] += ct_
            usage["total_tokens"] += tt
        done_ids.add(bid)
        all_decisions.extend(decs)

        batch_record: Dict[str, Any] = {
            "batch_id": bid, "kind": kind, "targets": target_meta, "request_params": req_params,
            "user_prompt": user_prompt, "raw_response_content": raw_content,
            "finish_reason": finish_reason,
            "usage": {"prompt_tokens": pt, "completion_tokens": ct_, "total_tokens": tt},
            "elapsed_ms": elapsed_ms, "candidate_patches": patches, "decisions": decs,
        }
        if failed_attempts:
            batch_record["failed_attempts"] = failed_attempts
        (batches_dir / f"{bid}.json").write_text(json.dumps(batch_record, ensure_ascii=False, indent=2), encoding="utf-8")

        ckpt_path.write_text(json.dumps({
            "model": MODEL_NAME, "prompt_version": PROMPT_VERSION,
            "system_prompt_sha256": PROMPT_SHA256,
            "completed_batches": sorted(done_ids),
            "usage": usage, "decisions": all_decisions, "stopped_reason": None,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[{bid}] kind={kind} finish={finish_reason} patches={len(patches)} applied={sum(1 for d in decs if d['status']=='applied')} tokens(p={pt},c={ct_},t={tt}) cum={usage['total_tokens']}")
        if replay_dir is None and idx < len(schedule) - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if stopped_reason is not None:
        ckpt_path.write_text(json.dumps({
            "model": MODEL_NAME, "prompt_version": PROMPT_VERSION,
            "system_prompt_sha256": PROMPT_SHA256,
            "completed_batches": sorted(done_ids),
            "usage": usage, "decisions": all_decisions, "stopped_reason": stopped_reason,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "questions": qs_out,
        "cases": cs_out,
        "completed_batches": sorted(done_ids),
        "total_batches": len(schedule),
        "usage": usage,
        "decisions": all_decisions,
        "stopped_reason": stopped_reason,
        "mode": "replay" if replay_dir is not None else "live_or_injected",
    }
