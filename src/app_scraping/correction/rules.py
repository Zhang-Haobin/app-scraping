"""Rule execution and audit records shared by correction policies."""

from dataclasses import dataclass, field
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple


CONTEXT_CHARS = 10


@dataclass
class DiffRecord:
    row_num: int
    field: str
    rule_name: str
    old_snippet: str
    new_snippet: str


@dataclass
class InvariantBlock:
    row_num: int
    field: str
    rule_name: str
    reason: str
    message: str


@dataclass
class CleaningStats:
    total_rows: int = 0
    modified_rows: int = 0
    modified_fields: int = 0
    rule_hits: Dict[str, int] = field(default_factory=dict)
    invariant_blocks_by_rule: Dict[str, int] = field(default_factory=dict)
    invariant_blocks_by_reason: Dict[str, int] = field(default_factory=dict)
    invariant_blocks: List[InvariantBlock] = field(default_factory=list)
    diffs: List[DiffRecord] = field(default_factory=list)
    whitelist_before: Dict[str, int] = field(default_factory=dict)
    whitelist_after: Dict[str, int] = field(default_factory=dict)
    protected_before: Dict[str, int] = field(default_factory=dict)
    protected_after: Dict[str, int] = field(default_factory=dict)

    def ensure_rule_keys(self, rule_names: Sequence[str]) -> None:
        for name in rule_names:
            self.rule_hits.setdefault(name, 0)
            self.invariant_blocks_by_rule.setdefault(name, 0)

    def record_block(
        self, row_num: int, field_name: str, rule_name: str, reason: str, message: str
    ) -> None:
        self.invariant_blocks_by_rule[rule_name] = (
            self.invariant_blocks_by_rule.get(rule_name, 0) + 1
        )
        self.invariant_blocks_by_reason[reason] = (
            self.invariant_blocks_by_reason.get(reason, 0) + 1
        )
        self.invariant_blocks.append(
            InvariantBlock(
                row_num=row_num,
                field=field_name,
                rule_name=rule_name,
                reason=reason,
                message=message,
            )
        )


def escape_snippet(text: str) -> str:
    """Escape control whitespace so each CSV diff snippet stays single-line."""
    return (
        text.replace("\\", "\\\\")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def unescape_snippet(text: str) -> str:
    escapes = {"\\": "\\", "r": "\r", "n": "\n", "t": "\t"}
    return re.sub(r"\\([\\rnt])", lambda match: escapes[match[1]], text)


def make_snippet_pair(text: str, start: int, end: int, replacement: str) -> Tuple[str, str]:
    left = text[max(0, start - CONTEXT_CHARS) : start]
    right = text[end : min(len(text), end + CONTEXT_CHARS)]
    return escape_snippet(left + text[start:end] + right), escape_snippet(
        left + replacement + right
    )


def apply_pattern_rule(
    text: str,
    row_num: int,
    field_name: str,
    rule_name: str,
    pattern: re.Pattern[str],
    replacement_fn: Callable[[re.Match[str]], str],
    stats: CleaningStats,
    predicate: Optional[Callable[[str, re.Match[str]], bool]] = None,
    *,
    check_invariants: Callable[..., Optional[Tuple[str, str]]],
    exempt_numeric: bool = False,
    allow_division_hyphen_split: bool = False,
) -> str:
    matches = list(pattern.finditer(text))
    if not matches:
        return text

    parts: List[str] = []
    pending_diffs: List[DiffRecord] = []
    cursor = 0
    for match in matches:
        if predicate is not None and not predicate(text, match):
            continue
        start, end = match.span()
        repl = replacement_fn(match)
        if repl == text[start:end]:
            continue
        parts.append(text[cursor:start])
        parts.append(repl)
        cursor = end
        old_snip, new_snip = make_snippet_pair(text, start, end, repl)
        pending_diffs.append(
            DiffRecord(
                row_num=row_num,
                field=field_name,
                rule_name=rule_name,
                old_snippet=old_snip,
                new_snippet=new_snip,
            )
        )

    if not pending_diffs:
        return text

    parts.append(text[cursor:])
    candidate = "".join(parts)

    violation = check_invariants(
        text,
        candidate,
        rule_name,
        exempt_numeric=exempt_numeric,
        allow_division_hyphen_split=allow_division_hyphen_split,
    )
    if violation is not None:
        reason, msg = violation
        stats.record_block(row_num, field_name, rule_name, reason, msg)
        return text

    stats.rule_hits[rule_name] = stats.rule_hits.get(rule_name, 0) + len(pending_diffs)
    stats.diffs.extend(pending_diffs)
    return candidate
