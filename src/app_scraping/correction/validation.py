"""Structural text invariants configured by the caller’s correction policy."""

import re
from pathlib import Path
from tempfile import gettempdir
from typing import List, Optional, Sequence, Tuple

from ..paths import PROJECT_ROOT
from ..pipeline_state import Pause


CORRECTION_ROOT = PROJECT_ROOT / "data" / "corrections"
CORRECTION_DELIVERY = PROJECT_ROOT / "delivery" / "Type1" / "corrected"
TYPE2_CORRECTION_DELIVERY = PROJECT_ROOT / "delivery" / "Type2-corrected"


def check_work_outputs(*paths, source=None, delivery=False):
    """Reject writes outside separate correction, release, or temporary work roots."""
    roots = [CORRECTION_ROOT, Path(gettempdir()).resolve()]
    if delivery:
        roots.extend((CORRECTION_DELIVERY, TYPE2_CORRECTION_DELIVERY))
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved) or (source is not None and source.resolve() in resolved):
        raise Pause("correction outputs must be distinct from their input and from each other")
    for path in resolved:
        if not any(path.is_relative_to(root) for root in roots):
            raise Pause(f"correction output outside a permitted directory: {path}")
        if path.is_file() and path.stat().st_nlink != 1:
            raise Pause(f"correction output is hard-linked: {path}")


NUM_SEQ_RE = re.compile(r"\d+(?:[.,:/-]\d+)*%?")
ROMAN_ITEM_RE = re.compile(r"（(?:i|ii|iii|iv|v)）", re.IGNORECASE)


def extract_numeric_sequences(text: str) -> List[str]:
    return NUM_SEQ_RE.findall(text)


def check_field_invariants(
    before: str,
    after: str,
    rule_name: str,
    *,
    protected_phrases: Sequence[str],
    whitelist_terms: Sequence[str],
    division_normalizer: re.Pattern[str],
    exempt_numeric: bool = False,
    allow_whitelist_gain: bool = False,
    allow_division_hyphen_split: bool = False,
) -> Optional[Tuple[str, str]]:
    """Return (reason, message) if a hard invariant fails, else None."""
    if not exempt_numeric:
        cmp_before = (
            division_normalizer.sub("÷", before)
            if allow_division_hyphen_split
            else before
        )
        cmp_after = (
            division_normalizer.sub("÷", after)
            if allow_division_hyphen_split
            else after
        )
        nums_before = extract_numeric_sequences(cmp_before)
        nums_after = extract_numeric_sequences(cmp_after)
        if nums_before != nums_after:
            return (
                "numeric_invariant",
                f"rule={rule_name} altered numeric sequences: {nums_before!r} -> {nums_after!r}",
            )

    for phrase in protected_phrases:
        if before.count(phrase) != after.count(phrase):
            return (
                "protected_phrase",
                f"rule={rule_name} altered protected phrase {phrase!r}",
            )

    for term in whitelist_terms:
        b_cnt = before.count(term)
        a_cnt = after.count(term)
        if (a_cnt < b_cnt) if allow_whitelist_gain else (a_cnt != b_cnt):
            return (
                "whitelist_term",
                f"rule={rule_name} altered whitelist term {term!r}",
            )

    if before.count("\t") != after.count("\t"):
        return (
            "tab_structure",
            f"rule={rule_name} altered tab count: {before.count(chr(9))} -> {after.count(chr(9))}",
        )

    roman_before = len(ROMAN_ITEM_RE.findall(before))
    roman_after = len(ROMAN_ITEM_RE.findall(after))
    if roman_after < roman_before:
        return (
            "roman_item_structure",
            f"rule={rule_name} reduced roman sub-items: {roman_before} -> {roman_after}",
        )

    return None
