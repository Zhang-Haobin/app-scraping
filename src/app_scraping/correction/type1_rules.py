"""Offline deterministic rule-based cleaner for HK EAQE Type 1 OCR CSV exports.

Only depends on Python's standard library so it can be moved directly into
`src/app_scraping/` without introducing extra runtime dependencies.
"""

from __future__ import annotations

import csv
import re
from functools import partial
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .rules import CleaningStats, DiffRecord, apply_pattern_rule, escape_snippet, make_snippet_pair
from .validation import check_field_invariants as validate_field
from .validation import check_work_outputs, extract_numeric_sequences

EXPECTED_COLUMNS: Tuple[str, ...] = (
    "test_property_id",
    "test_content",
    "test_answer_a",
    "test_answer_b",
    "test_answer_c",
    "test_answer_d",
    "test_answer_e",
    "real_answer",
    "real_answer_description",
    "answer_wrong",
    "remark",
    "create_time",
    "update_time",
    "isDelete",
    "type",
)

TEXT_COLS: Tuple[str, ...] = (
    "test_content",
    "test_answer_a",
    "test_answer_b",
    "test_answer_c",
    "test_answer_d",
    "test_answer_e",
    "real_answer_description",
)

ANSWER_COLS: Tuple[str, ...] = (
    "test_answer_a",
    "test_answer_b",
    "test_answer_c",
    "test_answer_d",
    "test_answer_e",
)

PRESERVED_COLS: Tuple[str, ...] = tuple(
    c for c in EXPECTED_COLUMNS if c not in TEXT_COLS
)

# Rule 1: cross-option UI statistical percentage badge filtering.
RULE_STRIP_PCT = "strip_ui_percentage_badge"
PCT_MIN_OPTIONS = 3
PCT_SUM_MIN = Decimal("97.0")
PCT_SUM_MAX = Decimal("103.0")
PURE_NUM_PCT_RE = re.compile(r"^[+\-]?\d+(?:\.\d+)?\s*%$")
TRAILING_PCT_RE = re.compile(
    r"^(?P<body>.*?)(?:(?P<ws>\s+)|(?<=[^\d.,+\-\s]))(?P<num>\d{1,3}(?:\.\d+)?)\s*%\s*$",
    re.DOTALL,
)
HAS_PROSE_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbfA-Za-z]")

# Rule 2: deterministic high-frequency OCR typo fixes (order matters).
OCR_TYPO_RULES: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    ("typo_zhuan_u2836d", re.compile("\U0002836d"), "轉"),
    ("typo_zhuan_u8f4c", re.compile("\u8f4c"), "轉"),
    ("typo_zun_rang", re.compile("尊讓"), "轉讓"),
    ("typo_de_u65f3", re.compile("\u65f3"), "的"),
    # Negative lookbehind prevents altering legitimate words such as 專用金/備用金/信用金.
    (
        "typo_yong_jin",
        re.compile(r"(?<![專備信公動軍零善挪移留飲啟採])用金"),
        "佣金",
    ),
    ("typo_gou_mai", re.compile("溝買"), "購買"),
    ("typo_man_lou", re.compile("瞒樓"), "購樓"),
    ("typo_teng_ru", re.compile("腾入"), "購入"),
    ("typo_zhou_wei", re.compile("周未"), "周末"),
    ("typo_lou_ti_yang_trad", re.compile("樓様"), "樓梯"),
    ("typo_lou_ti_yang_simp", re.compile("樓样"), "樓梯"),
    ("typo_fu_zuo", re.compile("富作"), "當作"),
    ("typo_roman_ili", re.compile("（ili）"), "（iii）"),
    ("typo_class_jia", re.compile("甲纇"), "甲類"),
    ("typo_class_yi", re.compile("乙顃"), "乙類"),
    ("typo_class_bing", re.compile("丙纇"), "丙類"),
    ("typo_class_ding", re.compile("丁纇"), "丁類"),
    # Placed after 甲纇/乙顃/丙纇/丁纇 so class-specific rule names match first.
    ("typo_lei_u7e87", re.compile("\u7e87"), "類"),       # 纇 -> 類
    ("typo_lei_u9843", re.compile("\u9843"), "類"),       # 顃 -> 類
    ("typo_lei_u985f", re.compile("\u985f"), "類"),       # 顟 -> 類
    ("typo_bai_qian_yi_ri", re.compile("白前一日"), "的前一日"),
    ("typo_zhi_tong_yong_yu", re.compile("只通用於"), "只適用於"),
    ("typo_dup_ba_ba_chu_suo", re.compile("把把處所"), "把處所"),
    ("typo_pin_to_lei", re.compile(r"頻(?!繁|道|率)"), "類"),
    ("typo_huo_kuan", re.compile("貨款"), "貸款"),
    ("typo_gen_zhu_pan", re.compile("跟主盤"), "銀主盤"),
    ("typo_cheng_an_gen_hang", re.compile("承按跟行"), "承按銀行"),
    ("typo_dup_deng_ji_qi", re.compile("登記登記期"), "登記期"),
)

RULE_TYPO_XIANG_GUAN_REN_TU = "typo_xiang_guan_ren_tu"
XIANG_GUAN_REN_TU_RE = re.compile(r"相關人(\s*)土")

# Rule 3: confirmed simplified / variant drift chars -> HK Traditional Chinese.
SIMP_DRIFT_RULES: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    ("simp_drift_xia", re.compile("\u53a6"), "\u5ec8"),      # 厦 -> 廈
    ("simp_drift_nei", re.compile("\u5185"), "\u5167"),      # 内 -> 內
    ("simp_drift_dai", re.compile("\u5e26"), "\u5e36"),      # 带 -> 帶
    ("simp_drift_dao", re.compile("\u76d7"), "\u76dc"),      # 盗 -> 盜
    ("simp_drift_huang", re.compile("\u9ec4"), "\u9ec3"),    # 黄 -> 黃
    ("simp_drift_lei", re.compile("\u7c7b"), "\u985e"),      # 类 -> 類
    ("simp_drift_zhuang", re.compile("\u88c5"), "\u88dd"),   # 装 -> 裝
    ("simp_drift_mo", re.compile("\u9ebd"), "\u9ebc"),       # 麽 -> 麼
    ("simp_drift_pu", re.compile("\u8217"), "\u8216"),       # 舗 -> 舖
)

# Rule 4: punctuation, symbols, and layout noise cleanup.
RULE_DASH_MIXED_EM_YI = "dash_mixed_em_yi"
RULE_DASH_MIXED_YI_EM = "dash_mixed_yi_em"
RULE_DASH_HORIZONTAL_BAR = "dash_horizontal_bar"
RULE_DASH_MIXED_HYPHEN_EM = "dash_mixed_hyphen_em"
RULE_DASH_MIXED_EM_HYPHEN = "dash_mixed_em_hyphen"
RULE_DASH_DOUBLE_HYPHEN = "dash_double_hyphen"
RULE_DASH_YI_YI = "dash_yi_yi"
RULE_REMOVE_BOX = "remove_square_box"
RULE_STRIP_CHOICE_LABEL = "strip_ui_your_choice"
RULE_STRIP_OPTION_PREFIX = "strip_ui_option_prefix"
RULE_FIX_CR_OPEN_PAREN = "punct_fix_cr_open_paren"
RULE_FIX_DIVISION_SIGN = "fix_ocr_division_sign"
RULE_SECTION_SPACING = "fix_section_spacing"
RULE_MERGE_NEWLINES = "merge_newlines"

FIXED_PUNCT_RULES: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (RULE_DASH_MIXED_EM_YI, re.compile("\u2014\u4e00"), "\u2014\u2014"),
    (RULE_DASH_MIXED_YI_EM, re.compile("\u4e00\u2014"), "\u2014\u2014"),
    (RULE_DASH_HORIZONTAL_BAR, re.compile("\u2015\u2015"), "\u2014\u2014"),
    (RULE_DASH_MIXED_HYPHEN_EM, re.compile("-\u2014"), "\u2014\u2014"),
    (RULE_DASH_MIXED_EM_HYPHEN, re.compile("\u2014-"), "\u2014\u2014"),
    (RULE_DASH_DOUBLE_HYPHEN, re.compile("--"), "\u2014\u2014"),
    ("punct_dup_book_close", re.compile("》》"), "》"),
    ("punct_jianpu_book_bracket", re.compile("〈簡樸房條例》"), "〈簡樸房條例〉"),
    ("punct_dup_paren_sec16", re.compile("（第（（16）段）"), "（第（16）段）"),
    ("punct_dup_paren_iv", re.compile("正確。（（iv）"), "正確。（iv）"),
)

OPTION_PREFIX_RE = re.compile(r"^(?:E）|）)\s*")
CR_OPEN_PAREN_RE = re.compile(r"(\d{2}-\d{2})CR）")

YI_YI_RE = re.compile("\u4e00\u4e00")
YI_YI_LEFT_EXCLUDE = set("同唯統逐第單任一")
YI_YI_LEFT_WORD_EXCLUDE: Tuple[str, ...] = (
    "同一",
    "唯一",
    "統一",
    "逐一",
    "第一",
    "單一",
    "任一",
)
YI_YI_RIGHT_WORD_EXCLUDE: Tuple[str, ...] = (
    "一手",
    "列舉",
    "列出",
    "列明",
    "說明",
    "交代",
    "核對",
    "回應",
    "檢查",
    "檢視",
    "檢討",
    "詳述",
    "解釋",
    "解答",
    "記錄",
    "紀錄",
    "確認",
    "覆核",
    "覆檢",
    "落實",
    "對應",
    "對照",
    "配對",
    "細數",
    "細閱",
    "審視",
    "處理",
    "反駁",
    "排除",
    "拆解",
    "遵守",
    "跟進",
    "點算",
    "陳述",
    "比較",
    "分辨",
    "查證",
    "查核",
    "盤點",
    "計算",
    "驗證",
    "填寫",
    "簽署",
    "指明",
    "指出",
    "呈交",
    "舉出",
    "展示",
    "寫明",
)
YI_YI_LEFT_DASH_SIGNALS: Tuple[str, ...] = (
    "符合",
    "不符合",
    "正確",
    "不正確",
    "錯誤",
    "有誤",
    "無誤",
    "不當",
    "妥當",
    "適當",
    "合法",
    "不合法",
    "有效",
    "無效",
    "違規",
    "合規",
    "屬實",
    "不實",
    "成立",
    "不成立",
    "適用",
    "不適用",
    "需要",
    "毋須",
    "除外",
    "可以",
    "不可",
    "應該",
    "不應",
)
YI_YI_RIGHT_DASH_SIGNALS: Tuple[str, ...] = (
    "即",
    "換言之",
    "例如",
    "按",
    "根據",
    "依",
    "此",
    "該",
    "這",
    "因為",
    "因",
    "由於",
    "若",
    "如若",
    "如果",
    "即使",
    "雖然",
    "雖",
    "只要",
    "只有",
    "除非",
    "不論",
    "無論",
    "使用",
    "提供",
    "制定",
    "告知",
    "通告",
    "監管局",
    "條例",
    "規例",
    "法院",
    "客戶",
    "買方",
    "賣方",
    "業主",
    "租客",
    "從業員",
    "持牌人",
    "代理",
)

# Remove trailing line-alone □ cleanly while avoiding touching tabs or prose newlines.
SQUARE_BOX_RE = re.compile(r"(?:\n[ ]*\u25a1[ ]*(?=\Z)|[ ]*\u25a1)")
# Remove UI label residue at the end of answer options (after Rule 2 fixes 旳 -> 的).
CHOICE_LABEL_RE = re.compile(r"\n你的?送擇\s*$")
# Fix OCR division sign misread as hyphen strictly before decimal divisors 0.\d+ (e.g. 60萬元-0.05, 1-0.04, 600,000-\n0.04).
OCR_DIVISION_RE = re.compile(
    r"(?:(?<=\d)|(?<=元))[ ]*-[ ]*(?=0\.\d+)|(?:(?<=\d)|(?<=元))[ ]*-(?=\n[ ]*0\.\d+)"
)
# Matches digit-hyphen-0.decimal tokens when checking division OCR numeric invariants.
DIVISION_HYPHEN_NORM_RE = re.compile(r"(?<=\d)[ ]*-[ \n]*(?=0\.\d+)")
# Fix horizontal spaces around section numbers without collapsing newlines or tabs.
SECTION_SPACING_RE = re.compile(r"第[ \u3000]+(\d+)[ \u3000]+條")

# Rule 5: hard invariants & protected terms.
WHITELIST_TERMS: Tuple[str, ...] = (
    "劏",
    "枱",
    "鰂",
    "埗",
    "羣",
    "衞",
    "邨",
    "鈎",
    "鉤",
    "臨約",
    "公契",
    "送讓契",
)
PROTECTED_PHRASES: Tuple[str, ...] = (
    "按提名人關係",
    "專業土地界線",
    "引領訪客入場",
    "收集目的的",
    "特別是是否",
)
ROMAN_LINE_START_RE = re.compile(r"^\s*[（(](?:i|ii|iii|iv|v)[）)]", re.IGNORECASE)
OPTION_BULLET_LINE_RE = re.compile(r"^\s*[A-EＡ-Ｅ]\s*[:：、.．]")
MATH_OP_END_CHARS = set("+-*/=")
REF_CONT_END_CHARS = set("/／、，,（(")
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df]")
SENTENCE_END_CHARS = set("。！？：；!?；:")
ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

def all_rule_names(merge_newlines: bool = False) -> List[str]:
    names = [RULE_STRIP_PCT]
    names.extend(name for name, _, _ in OCR_TYPO_RULES)
    names.append(RULE_TYPO_XIANG_GUAN_REN_TU)
    names.extend(name for name, _, _ in SIMP_DRIFT_RULES)
    names.extend(name for name, _, _ in FIXED_PUNCT_RULES)
    names.extend(
        [
            RULE_FIX_CR_OPEN_PAREN,
            RULE_DASH_YI_YI,
            RULE_REMOVE_BOX,
            RULE_STRIP_CHOICE_LABEL,
            RULE_STRIP_OPTION_PREFIX,
            RULE_FIX_DIVISION_SIGN,
            RULE_SECTION_SPACING,
        ]
    )
    if merge_newlines:
        names.append(RULE_MERGE_NEWLINES)
    return names


check_field_invariants = partial(validate_field, protected_phrases=PROTECTED_PHRASES,
                                 whitelist_terms=WHITELIST_TERMS, division_normalizer=DIVISION_HYPHEN_NORM_RE)
_apply_pattern_rule = partial(apply_pattern_rule, check_invariants=check_field_invariants)


def detect_trailing_percentage(option_text: str) -> Optional[Tuple[str, Decimal, int]]:
    """Detect a standalone statistical percentage badge at the end of an option.

    Returns (cleaned_body, percentage_value, cut_index) or None.
    Pure numeric answers like '25%' or '2.25%' are explicitly excluded.
    """
    if not option_text:
        return None
    stripped = option_text.strip()
    if not stripped or PURE_NUM_PCT_RE.fullmatch(stripped):
        return None

    match = TRAILING_PCT_RE.match(option_text)
    if not match:
        return None

    body = match.group("body")
    num_str = match.group("num")
    if not body or not body.strip() or not HAS_PROSE_RE.search(body):
        return None

    value = Decimal(num_str)
    if value < Decimal("0") or value > Decimal("100"):
        return None

    cut_idx = len(body)
    return body, value, cut_idx


def apply_percentage_filter(
    row: Dict[str, str],
    row_num: int,
    stats: CleaningStats,
) -> Dict[str, str]:
    """Rule 1: strip trailing UI percentage badges across test_answer_a..e."""
    candidates: List[Tuple[str, str, str, Decimal, int]] = []
    for col in ANSWER_COLS:
        val = row.get(col, "")
        if not val or not val.strip():
            continue
        detected = detect_trailing_percentage(val)
        if detected is not None:
            body, pct_val, cut_idx = detected
            candidates.append((col, val, body, pct_val, cut_idx))

    if len(candidates) < PCT_MIN_OPTIONS:
        return {}

    total = sum((item[3] for item in candidates), Decimal("0"))
    if total < PCT_SUM_MIN or total > PCT_SUM_MAX:
        return {}

    # Validate non-numeric invariants atomically across all affected options.
    pending_updates: Dict[str, str] = {}
    pending_diffs: List[DiffRecord] = []
    for col, orig, body, _pct_val, cut_idx in candidates:
        violation = check_field_invariants(
            orig, body, RULE_STRIP_PCT, exempt_numeric=True
        )
        if violation is not None:
            reason, msg = violation
            stats.record_block(row_num, col, RULE_STRIP_PCT, reason, msg)
            return {}
        old_snip, new_snip = make_snippet_pair(orig, cut_idx, len(orig), "")
        pending_updates[col] = body
        pending_diffs.append(
            DiffRecord(
                row_num=row_num,
                field=col,
                rule_name=RULE_STRIP_PCT,
                old_snippet=old_snip,
                new_snippet=new_snip,
            )
        )

    stats.rule_hits[RULE_STRIP_PCT] = stats.rule_hits.get(RULE_STRIP_PCT, 0) + len(
        pending_diffs
    )
    stats.diffs.extend(pending_diffs)
    return pending_updates


def is_dash_yi_yi_context(text: str, start: int, end: int) -> bool:
    """Return True only when '一一' clearly serves as an em-dash connector."""
    prev_char = text[start - 1] if start > 0 else ""
    next_char = text[end] if end < len(text) else ""
    if prev_char in YI_YI_LEFT_EXCLUDE or next_char == "一":
        return False

    left_win = re.sub(r"\s+", "", text[max(0, start - 10) : start])
    right_win = re.sub(r"\s+", "", text[end : min(len(text), end + 10)])
    if not left_win or not right_win:
        return False
    if any(left_win.endswith(w) for w in YI_YI_LEFT_WORD_EXCLUDE):
        return False
    if any(right_win.startswith(w) for w in YI_YI_RIGHT_WORD_EXCLUDE):
        return False

    has_left = any(left_win.endswith(s) for s in YI_YI_LEFT_DASH_SIGNALS)
    has_right = any(right_win.startswith(s) for s in YI_YI_RIGHT_DASH_SIGNALS)
    return has_left or has_right


def _is_protected_newline_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if "\t" in line:
        return True
    if stripped.startswith("參考資料") or stripped == "參考資料":
        return True
    if ROMAN_LINE_START_RE.match(line):
        return True
    if OPTION_BULLET_LINE_RE.match(line):
        return True
    return False


def _is_unwrapped_ref_subtitle(prev_line: str, next_line: str) -> bool:
    """Keep a standalone 參考資料 subtitle separate from the question body."""
    p_strip = prev_line.rstrip()
    n_strip = next_line.lstrip()
    if not p_strip or not n_strip:
        return True
    if p_strip[-1:] in REF_CONT_END_CHARS:
        return False
    if p_strip.count("《") > p_strip.count("》"):
        return False
    return True


def apply_merge_newlines(
    text: str,
    row_num: int,
    field_name: str,
    stats: CleaningStats,
) -> str:
    """Optionally merge ordinary prose hard wraps while protecting tables and sub-items."""
    if "\n" not in text:
        return text

    lines = text.split("\n")
    if len(lines) < 2:
        return text

    # Track exact offset of each newline in the original text for snippet reporting.
    newline_positions: List[int] = []
    pos = 0
    for line in lines[:-1]:
        pos += len(line)
        newline_positions.append(pos)
        pos += 1  # '\n'

    merged_parts: List[str] = [lines[0]]
    pending_diffs: List[DiffRecord] = []
    prev_is_ref_title = lines[0].strip().startswith("參考資料")
    prev_is_ref_subtitle = False

    for idx in range(len(lines) - 1):
        prev_line = lines[idx]
        next_line = lines[idx + 1]
        p_rstrip = prev_line.rstrip()
        n_lstrip = next_line.lstrip()
        should_keep = (
            prev_is_ref_title
            or (prev_is_ref_subtitle and _is_unwrapped_ref_subtitle(prev_line, next_line))
            or _is_protected_newline_line(prev_line)
            or _is_protected_newline_line(next_line)
            or p_rstrip[-1:] in SENTENCE_END_CHARS
            or (
                bool(p_rstrip and n_lstrip)
                and p_rstrip[-1] in MATH_OP_END_CHARS
                and n_lstrip[0].isdigit()
            )
            or (
                bool(ASCII_ALNUM_RE.match(prev_line[-1:]))
                and bool(ASCII_ALNUM_RE.match(next_line[:1]))
            )
        )
        if should_keep:
            merged_parts.append("\n")
        else:
            nl_pos = newline_positions[idx]
            old_snip, new_snip = make_snippet_pair(text, nl_pos, nl_pos + 1, "")
            pending_diffs.append(
                DiffRecord(
                    row_num=row_num,
                    field=field_name,
                    rule_name=RULE_MERGE_NEWLINES,
                    old_snippet=old_snip,
                    new_snippet=new_snip,
                )
            )
        merged_parts.append(next_line)
        curr_is_ref_title = next_line.strip().startswith("參考資料")
        prev_is_ref_subtitle = prev_is_ref_title and not curr_is_ref_title
        prev_is_ref_title = curr_is_ref_title

    if not pending_diffs:
        return text

    candidate = "".join(merged_parts)
    violation = check_field_invariants(
        text, candidate, RULE_MERGE_NEWLINES, allow_whitelist_gain=True
    )
    if violation is not None:
        reason, msg = violation
        stats.record_block(row_num, field_name, RULE_MERGE_NEWLINES, reason, msg)
        return text

    stats.rule_hits[RULE_MERGE_NEWLINES] = (
        stats.rule_hits.get(RULE_MERGE_NEWLINES, 0) + len(pending_diffs)
    )
    stats.diffs.extend(pending_diffs)
    return candidate


def clean_field_text(
    text: str,
    row_num: int,
    field_name: str,
    stats: CleaningStats,
    *,
    merge_newlines: bool = False,
) -> str:
    """Apply Rules 2-4 (and optional newline merge) to a single text cell."""
    if not text:
        return text

    current = text

    # Rule 2: deterministic OCR typo mapping.
    for rule_name, pattern, repl in OCR_TYPO_RULES:
        current = _apply_pattern_rule(
            current,
            row_num,
            field_name,
            rule_name,
            pattern,
            lambda _m, r=repl: r,
            stats,
        )

    current = _apply_pattern_rule(
        current,
        row_num,
        field_name,
        RULE_TYPO_XIANG_GUAN_REN_TU,
        XIANG_GUAN_REN_TU_RE,
        lambda m: f"相關人{m.group(1)}士",
        stats,
    )

    # Rule 3: confirmed simplified / variant drift chars.
    for rule_name, pattern, repl in SIMP_DRIFT_RULES:
        current = _apply_pattern_rule(
            current,
            row_num,
            field_name,
            rule_name,
            pattern,
            lambda _m, r=repl: r,
            stats,
        )

    # Rule 4: punctuation, symbols, and layout noise cleanup.
    for rule_name, pattern, repl in FIXED_PUNCT_RULES:
        current = _apply_pattern_rule(
            current,
            row_num,
            field_name,
            rule_name,
            pattern,
            lambda _m, r=repl: r,
            stats,
        )

    current = _apply_pattern_rule(
        current,
        row_num,
        field_name,
        RULE_FIX_CR_OPEN_PAREN,
        CR_OPEN_PAREN_RE,
        lambda m: f"{m.group(1)}（CR）",
        stats,
    )

    current = _apply_pattern_rule(
        current,
        row_num,
        field_name,
        RULE_DASH_YI_YI,
        YI_YI_RE,
        lambda _m: "\u2014\u2014",
        stats,
        predicate=lambda s, m: is_dash_yi_yi_context(s, m.start(), m.end()),
    )

    current = _apply_pattern_rule(
        current,
        row_num,
        field_name,
        RULE_REMOVE_BOX,
        SQUARE_BOX_RE,
        lambda _m: "",
        stats,
    )

    if field_name in ANSWER_COLS:
        current = _apply_pattern_rule(
            current,
            row_num,
            field_name,
            RULE_STRIP_CHOICE_LABEL,
            CHOICE_LABEL_RE,
            lambda _m: "",
            stats,
        )
        current = _apply_pattern_rule(
            current,
            row_num,
            field_name,
            RULE_STRIP_OPTION_PREFIX,
            OPTION_PREFIX_RE,
            lambda _m: "",
            stats,
        )

    current = _apply_pattern_rule(
        current,
        row_num,
        field_name,
        RULE_FIX_DIVISION_SIGN,
        OCR_DIVISION_RE,
        lambda _m: "÷",
        stats,
        allow_division_hyphen_split=True,
    )

    current = _apply_pattern_rule(
        current,
        row_num,
        field_name,
        RULE_SECTION_SPACING,
        SECTION_SPACING_RE,
        lambda m: f"第{m.group(1)}條",
        stats,
    )

    if merge_newlines:
        current = apply_merge_newlines(current, row_num, field_name, stats)

    return current


def count_terms(rows: Sequence[Dict[str, str]], terms: Sequence[str]) -> Dict[str, int]:
    counts = {term: 0 for term in terms}
    for row in rows:
        for col in TEXT_COLS:
            val = row.get(col, "")
            if not val:
                continue
            for term in terms:
                if term in val:
                    counts[term] += val.count(term)
    return counts


def clean_rows(
    rows: Sequence[Dict[str, str]],
    *,
    merge_newlines: bool = False,
    expected_rows: Optional[int] = None,
) -> Tuple[List[Dict[str, str]], CleaningStats]:
    """Clean a list of CSV row dicts and return (cleaned_rows, stats)."""
    stats = CleaningStats(total_rows=len(rows))
    stats.ensure_rule_keys(all_rule_names(merge_newlines=merge_newlines))
    stats.whitelist_before = count_terms(rows, WHITELIST_TERMS)
    stats.protected_before = count_terms(rows, PROTECTED_PHRASES)

    cleaned_rows: List[Dict[str, str]] = []
    for row_num, orig_row in enumerate(rows, start=1):
        new_row = dict(orig_row)

        # Rule 1: cross-option UI statistical percentage badge filtering.
        pct_updates = apply_percentage_filter(new_row, row_num, stats)
        if pct_updates:
            new_row.update(pct_updates)

        # Rules 2-4 (plus optional newline merging) on the 7 target text columns.
        for col in TEXT_COLS:
            new_row[col] = clean_field_text(
                new_row.get(col, ""),
                row_num,
                col,
                stats,
                merge_newlines=merge_newlines,
            )

        # Hard check: preserved columns must remain byte-for-byte identical.
        for col in PRESERVED_COLS:
            if col in orig_row and new_row.get(col) != orig_row.get(col):
                raise AssertionError(
                    f"Row {row_num}: non-target column {col!r} was modified."
                )

        if any(new_row.get(col) != orig_row.get(col) for col in TEXT_COLS):
            stats.modified_rows += 1
        stats.modified_fields += sum(
            1 for col in TEXT_COLS if new_row.get(col) != orig_row.get(col)
        )
        cleaned_rows.append(new_row)

    stats.whitelist_after = count_terms(cleaned_rows, WHITELIST_TERMS)
    stats.protected_after = count_terms(cleaned_rows, PROTECTED_PHRASES)

    validate_dataset_invariants(
        orig_rows=rows,
        cleaned_rows=cleaned_rows,
        expected_rows=expected_rows,
    )
    return cleaned_rows, stats


def validate_dataset_invariants(
    orig_rows: Sequence[Dict[str, str]],
    cleaned_rows: Sequence[Dict[str, str]],
    *,
    fieldnames: Optional[Sequence[str]] = None,
    expected_rows: Optional[int] = 970,
) -> None:
    if fieldnames is not None and tuple(fieldnames) != EXPECTED_COLUMNS:
        raise AssertionError(
            f"Unexpected CSV columns: got {list(fieldnames)}, expected {list(EXPECTED_COLUMNS)}"
        )

    if expected_rows is not None and len(cleaned_rows) != expected_rows:
        raise AssertionError(
            f"Row count mismatch: got {len(cleaned_rows)}, expected {expected_rows}"
        )

    if len(cleaned_rows) != len(orig_rows):
        raise AssertionError(
            f"Row count changed during cleaning: {len(orig_rows)} -> {len(cleaned_rows)}"
        )

    for row_num, (orig, cleaned) in enumerate(zip(orig_rows, cleaned_rows), start=1):
        if not any((v or "").strip() for v in cleaned.values()):
            raise AssertionError(f"Row {row_num} is empty after cleaning.")
        for col in PRESERVED_COLS:
            if col in orig and cleaned.get(col) != orig.get(col):
                raise AssertionError(
                    f"Row {row_num} preserved column {col!r} changed."
                )


def compute_lowest_de_density(
    rows: Sequence[Dict[str, str]], top_n: int = 20
) -> List[Dict[str, object]]:
    """Rank questions by lowest '的' / CJK character ratio after cleaning."""
    records: List[Dict[str, object]] = []
    for row_num, row in enumerate(rows, start=1):
        combined = "".join(row.get(col, "") for col in TEXT_COLS)
        cjk_count = len(CJK_CHAR_RE.findall(combined))
        de_count = combined.count("的")
        density = (de_count / cjk_count) if cjk_count else 0.0
        preview = escape_snippet(row.get("test_content", "")[:60])
        records.append(
            {
                "row_num": row_num,
                "test_property_id": row.get("test_property_id", ""),
                "de_count": de_count,
                "cjk_count": cjk_count,
                "density": density,
                "preview": preview,
            }
        )
    records.sort(key=lambda r: (float(r["density"]), int(r["de_count"]), int(r["row_num"])))
    return records[:top_n]


def _md_escape(val: object) -> str:
    return str(val).replace("|", "\\|").replace("\r", "\\r").replace("\n", "\\n")


def render_summary_report(
    stats: CleaningStats,
    cleaned_rows: Sequence[Dict[str, str]],
    *,
    input_path: Path,
    output_path: Path,
    diff_path: Path,
    merge_newlines: bool,
    extra_notes: Optional[Dict[str, int]] = None,
) -> str:
    lines: List[str] = []
    lines.append("# Type 1 OCR 规则清洗审计报告")
    lines.append("")
    lines.append("## 1. 运行概况")
    lines.append("")
    lines.append(f"- 输入文件：`{input_path}`")
    lines.append(f"- 清洗输出：`{output_path}`")
    lines.append(f"- 改动明细：`{diff_path}`")
    lines.append(f"- 总行数：{stats.total_rows}（列数：{len(EXPECTED_COLUMNS)}，空行：0）")
    lines.append(f"- 受影响行数：{stats.modified_rows}；受影响字段数：{stats.modified_fields}")
    lines.append(f"- 总改动处数：{len(stats.diffs)}")
    lines.append(f"- 硬不变量拦截次数：{len(stats.invariant_blocks)}")
    lines.append(f"- `--merge-newlines`：{'开启' if merge_newlines else '关闭（默认）'}")
    lines.append("")

    lines.append("## 2. 各规则命中统计（按执行顺序）")
    lines.append("")
    lines.append("| 顺序 | rule_name | 命中次数 | 被拦截次数 |")
    lines.append("| ---: | :--- | ---: | ---: |")
    total_hits = 0
    total_blocks = 0
    for idx, rule_name in enumerate(all_rule_names(merge_newlines=merge_newlines), start=1):
        hits = stats.rule_hits.get(rule_name, 0)
        blocks = stats.invariant_blocks_by_rule.get(rule_name, 0)
        total_hits += hits
        total_blocks += blocks
        lines.append(f"| {idx} | `{rule_name}` | {hits} | {blocks} |")
    lines.append(f"| — | **合计** | **{total_hits}** | **{total_blocks}** |")
    lines.append("")

    lines.append("## 3. 硬不变量与误报防线校验")
    lines.append("")
    lines.append("- 行数严格等于预期、15 列列名与顺序完全一致、无空行：PASS")
    lines.append(f"- 8 个非文本列（`{', '.join(PRESERVED_COLS)}`）逐行原样保留：PASS")
    if stats.invariant_blocks:
        lines.append("")
        lines.append("### 被拦截修改明细")
        lines.append("")
        lines.append("| row_num | field | rule_name | reason | message |")
        lines.append("| ---: | :--- | :--- | :--- | :--- |")
        for blk in stats.invariant_blocks:
            lines.append(
                f"| {blk.row_num} | `{blk.field}` | `{blk.rule_name}` | `{blk.reason}` | {_md_escape(blk.message)} |"
            )
    else:
        lines.append("- 拦截明细：0 次触发（全部已应用改动均通过数字序列、白名单、误报词组、制表符及分项校验）。")
    lines.append("")

    lines.append("### 港式繁体/粤字白名单计数核对")
    lines.append("")
    lines.append("| 白名单用字 | 清洗前 | 清洗后 | 变化 |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for term in WHITELIST_TERMS:
        b = stats.whitelist_before.get(term, 0)
        a = stats.whitelist_after.get(term, 0)
        lines.append(f"| `{term}` | {b} | {a} | {a - b:+d} |")
    lines.append("")

    lines.append("### 误报防线词组计数核对")
    lines.append("")
    lines.append("| 保护词组 | 清洗前 | 清洗后 | 变化 |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for phrase in PROTECTED_PHRASES:
        b = stats.protected_before.get(phrase, 0)
        a = stats.protected_after.get(phrase, 0)
        lines.append(f"| `{phrase}` | {b} | {a} | {a - b:+d} |")
    lines.append("")

    yi_yi_diffs = [d for d in stats.diffs if d.rule_name == RULE_DASH_YI_YI]
    lines.append(f"## 4. `dash_yi_yi` 人工复核清单（共 {len(yi_yi_diffs)} 处）")
    lines.append("")
    if yi_yi_diffs:
        lines.append("| row_num | field | old_snippet | new_snippet |")
        lines.append("| ---: | :--- | :--- | :--- |")
        for d in yi_yi_diffs:
            lines.append(
                f"| {d.row_num} | `{d.field}` | `{_md_escape(d.old_snippet)}` | `{_md_escape(d.new_snippet)}` |"
            )
    else:
        lines.append("无命中。")
    lines.append("")

    lines.append("## 5. 清洗后「的」字低密度题目 Top 20（供下一步 `qwen-flash` 校对参考）")
    lines.append("")
    lines.append("| 排名 | row_num | test_property_id | 「的」字数 | 中文字数 | 密度 | test_content 摘要 |")
    lines.append("| ---: | ---: | :--- | ---: | ---: | ---: | :--- |")
    for rank, item in enumerate(compute_lowest_de_density(cleaned_rows, top_n=20), start=1):
        pid = item["test_property_id"] or "—"
        density_pct = float(item["density"]) * 100.0
        lines.append(
            f"| {rank} | {item['row_num']} | `{_md_escape(pid)}` | {item['de_count']} "
            f"| {item['cjk_count']} | {density_pct:.2f}% | `{_md_escape(item['preview'])}` |"
        )
    lines.append("")

    if extra_notes:
        lines.append("## 6. 附注：本次未自动修改的剩余疑似 OCR 噪点（供 v2 或 LLM 校对参考）")
        lines.append("")
        lines.append("| 候选模式 | 清洗后剩余出现次数 |")
        lines.append("| :--- | ---: |")
        for pat, cnt in extra_notes.items():
            lines.append(f"| `{pat}` | {cnt} |")
        lines.append("")

    return "\n".join(lines)


def collect_extra_observations(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    candidates = ("送讓", "送擇", "你旳", "纇", "顃", "丁顟", "-—", "—-", "一一")
    return count_terms(rows, candidates)


def write_diff_csv(diff_path: Path, diffs: Sequence[DiffRecord]) -> None:
    check_work_outputs(diff_path)
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    with diff_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        writer.writerow(["row_num", "field", "rule_name", "old_snippet", "new_snippet"])
        for d in diffs:
            writer.writerow([d.row_num, d.field, d.rule_name, d.old_snippet, d.new_snippet])


def clean_csv(
    input_path: Path,
    output_path: Path,
    diff_path: Path,
    report_path: Path,
    *,
    merge_newlines: bool = False,
    expected_rows: Optional[int] = 970,
) -> CleaningStats:
    check_work_outputs(output_path, diff_path, report_path, source=input_path)
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None or tuple(fieldnames) != EXPECTED_COLUMNS:
            raise AssertionError(
                f"Invalid CSV header: got {fieldnames}, expected {list(EXPECTED_COLUMNS)}"
            )
        rows = list(reader)

    cleaned_rows, stats = clean_rows(
        rows,
        merge_newlines=merge_newlines,
        expected_rows=expected_rows,
    )
    validate_dataset_invariants(
        orig_rows=rows,
        cleaned_rows=cleaned_rows,
        fieldnames=fieldnames,
        expected_rows=expected_rows,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(EXPECTED_COLUMNS),
            extrasaction="raise",
            lineterminator="\r\n",
        )
        writer.writeheader()
        writer.writerows(cleaned_rows)

    write_diff_csv(diff_path, stats.diffs)

    extra_notes = collect_extra_observations(cleaned_rows)
    report_md = render_summary_report(
        stats,
        cleaned_rows,
        input_path=input_path,
        output_path=output_path,
        diff_path=diff_path,
        merge_newlines=merge_newlines,
        extra_notes=extra_notes,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    return stats
