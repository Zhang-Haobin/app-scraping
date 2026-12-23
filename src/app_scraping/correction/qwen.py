"""Offline-safe Qwen response parsing, edit limits and injected transport retries."""

from __future__ import annotations

import difflib
import json
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


MAX_OLD_LEN = 30
MAX_NEW_LEN = 35
MAX_CORE_OLD_LEN = 8
MAX_CORE_NEW_LEN = 10
MAX_CHANGED_PER_SIDE = 6
MAX_LEN_DELTA = 6
MIN_SIMILARITY = 0.65
MAX_RETRIES = 3

KEY_SCRUB_RE = re.compile(r"sk-[A-Za-z0-9._\-]+")
CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class QuotaStopError(RuntimeError):
    """Raised immediately on HTTP 403 or AllocationQuota.FreeTierOnly."""


def sanitize_error_text(text: str) -> str:
    """Scrub API-key-like tokens from any log or exception message."""
    return KEY_SCRUB_RE.sub("[REDACTED]", text or "")


def strip_code_fences(raw_text: str) -> str:
    """Strip leading/trailing markdown code fences if the model wrapped its JSON."""
    text = raw_text.strip()
    match = CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_patches_json(raw_text: str) -> List[Dict[str, Any]]:
    """Parse JSON object containing a `patches` list."""
    cleaned = strip_code_fences(raw_text)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Model JSON output must be an object.")
    patches = data.get("patches", None)
    if not isinstance(patches, list):
        raise ValueError("Model JSON object must contain a list field 'patches'.")
    return patches


def check_edit_magnitude(old: str, new: str) -> Optional[Tuple[str, str]]:
    """Block sentence rewrites while allowing small local OCR/missing-character fixes."""
    if len(old) > MAX_OLD_LEN:
        return ("edit_len_limit", f"len(old)={len(old)} > {MAX_OLD_LEN}")
    if len(new) > MAX_NEW_LEN:
        return ("edit_len_limit", f"len(new)={len(new)} > {MAX_NEW_LEN}")
    if abs(len(new) - len(old)) > MAX_LEN_DELTA:
        return ("edit_magnitude", f"len_delta={abs(len(new) - len(old))} > {MAX_LEN_DELTA}")

    # Common prefix/suffix trimming captures tight local edits.
    prefix = 0
    limit = min(len(old), len(new))
    while prefix < limit and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < limit - prefix
        and old[len(old) - 1 - suffix] == new[len(new) - 1 - suffix]
    ):
        suffix += 1
    core_old = old[prefix : len(old) - suffix]
    core_new = new[prefix : len(new) - suffix]
    if len(core_old) <= MAX_CORE_OLD_LEN and len(core_new) <= MAX_CORE_NEW_LEN:
        # Also reject near-complete rewrites of short strings when similarity is very low.
        if len(old) >= 6 and (len(core_old) / max(len(old), 1)) > 0.7:
            ratio = difflib.SequenceMatcher(None, old, new).ratio()
            if ratio < MIN_SIMILARITY:
                return ("edit_magnitude", f"rewrite_detected ratio={ratio:.2f}")
        return None

    # Allow 2+ tiny separated edits (e.g., two missing '的' insertions) inside one snippet.
    matcher = difflib.SequenceMatcher(None, old, new)
    changed_old = 0
    changed_new = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            changed_old += i2 - i1
            changed_new += j2 - j1
    ratio = matcher.ratio()
    if (
        changed_old <= MAX_CHANGED_PER_SIDE
        and changed_new <= MAX_CHANGED_PER_SIDE
        and ratio >= MIN_SIMILARITY
    ):
        return None

    return (
        "edit_magnitude",
        f"core=({len(core_old)}->{len(core_new)}) changed=({changed_old}->{changed_new}) ratio={ratio:.2f}",
    )


def _call_batch_with_retry(
    caller: Callable[[str], Tuple[str, int, int, int]],
    user_prompt: str,
    *,
    max_retries: int = MAX_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            raw_content, prompt_t, comp_t, total_t = caller(user_prompt)
            patches = parse_patches_json(raw_content)
            return patches, prompt_t, comp_t, total_t
        except QuotaStopError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            backoff = min(2.0 ** attempt, 16.0)
            print(
                f"  Retry {attempt + 1}/{max_retries} in {backoff:.1f}s after error: "
                f"{sanitize_error_text(str(exc))}",
                file=sys.stderr,
            )
            sleep_fn(backoff)
    raise RuntimeError(
        f"Batch failed after {max_retries + 1} attempts: {sanitize_error_text(str(last_exc))}"
    )
