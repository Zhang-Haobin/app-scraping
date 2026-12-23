"""Type 2 OCR correction contracts, tiered rule registry, and evidence guardrails.

Strictly isolated from frozen Type 1 rules (`type1_rules.py`).
- `SAFE_SHARED_RULES`: unambiguous simplified/variant -> HK Traditional drifts only.
  Excludes unverified glyphs (電様, 電嚣), `□` deletion, heuristic `%` badge stripping,
  and broad single-char `頻`/`貨款`/`用金` replacements.
- `CANDIDATE_RULES`: pilot-verified OCR glyph fixes and narrowed phrase rules awaiting
  formal sign-off before Stage 2C promotion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .rules import escape_snippet
from .validation import check_field_invariants as validate_field
from .validation import extract_numeric_sequences


QUESTION_FIELDS: Tuple[str, ...] = (
    "stem",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "option_e",
    "explanation",
)
OPTION_FIELDS: Tuple[str, ...] = (
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "option_e",
)

PILOT_QUESTION_NUMBERS: Tuple[int, ...] = (
    1, 3, 34, 44, 89, 95, 117, 119, 124, 136,
    161, 177, 198, 290, 340, 349, 376, 383, 393, 416,
)
PILOT_CASE_UIDS: Tuple[str, ...] = (
    "case-683faf4a68bb3f2eab4ea089d115047abf53d5858382d20b818183008a73a388",  # 1p ordinary
    "case-e79d514b5e1249d15e22f2a6be4320877823e2de73dc8785002c0d652c53d0b1",  # 6p cross-page col mismatch
    "case-b996c19b369b75d83a7bde390d11515e65cbdbcaa94667a8844c5b8c22a8fe13",  # 5p blank cell + faint_ink + quote
    "case-e32dba81bcb3505b32d20f014a1625f251d9cd245782dca1e2e3ccb90f556b7b",  # 6p unassigned + ambiguous + dash cells
)

TYPE2_WHITELIST_TERMS: Tuple[str, ...] = (
    "劏", "枱", "鰂", "埗", "羣", "衞", "邨", "鈎", "鉤", "臨約", "公契", "送讓契",
)
TYPE2_PROTECTED_PHRASES: Tuple[str, ...] = (
    "按提名人關係",
    "專業土地界線",
    "引領訪客入場",
    "收集目的的",
    "特別是是否",
    "獨家選擇",
    "讓租客選擇",
    "頻繁",
    "頻道",
    "頻率",
    "頻密",
)

# Type 2 does NOT normalize '-' to '÷' unless evidence is verified.
NOOP_DIVISION_NORM_RE = re.compile(r"(?!)")

RuleSpec = Tuple[str, re.Pattern[str], str, Tuple[str, ...]]

# Tier 1: Strictly unambiguous simplified/variant -> HK Traditional drifts.
# Deliberately excludes 電様/電嚣, □ deletion, heuristic %, 旳/顃/纇/𨍭, and 頻/用金/貨款.
SAFE_SHARED_RULES: Tuple[RuleSpec, ...] = (
    ("safe_simp_xia", re.compile("\u53a6"), "\u5ec8", ("question", "case")),      # 厦 -> 廈
    ("safe_simp_nei", re.compile("\u5185"), "\u5167", ("question", "case")),      # 内 -> 內
    ("safe_simp_dai", re.compile("\u5e26"), "\u5e36", ("question", "case")),      # 带 -> 帶
    ("safe_simp_dao", re.compile("\u76d7"), "\u76dc", ("question", "case")),      # 盗 -> 盜
    ("safe_simp_huang", re.compile("\u9ec4"), "\u9ec3", ("question", "case")),    # 黄 -> 黃
    ("safe_simp_lei", re.compile("\u7c7b"), "\u985e", ("question", "case")),      # 类 -> 類
    ("safe_simp_zhuang", re.compile("\u88c5"), "\u88dd", ("question", "case")),   # 装 -> 裝
    ("safe_simp_mo", re.compile("\u9ebd"), "\u9ebc", ("question", "case")),       # 麽 -> 麼
    ("safe_simp_pu", re.compile("\u8217"), "\u8216", ("question", "case")),       # 舗 -> 舖
    ("safe_simp_mei", re.compile("\u6ca1"), "\u6c92", ("question", "case")),      # 没 -> 沒
    ("safe_simp_xu", re.compile("\u865a"), "\u865b", ("question", "case")),       # 虚 -> 虛
    ("safe_simp_xiang", re.compile("\u9879"), "\u9805", ("question", "case")),    # 项 -> 項
    ("safe_simp_zhu", re.compile("\u5631"), "\u56d1", ("question", "case")),      # 嘱 -> 囑
    ("safe_simp_yi", re.compile("\u9057"), "\u907a", ("question", "case")),       # 遗 -> 遺
    ("safe_simp_bian", re.compile("\u7f16"), "\u7de8", ("question", "case")),     # 编 -> 編
    ("safe_var_chan", re.compile("\u7523"), "\u7522", ("question", "case")),      # 産 -> 產
    ("safe_var_cha", re.compile("\u67fb"), "\u67e5", ("question", "case")),       # 査 -> 查
    ("safe_var_chi", re.compile("\u9045"), "\u9072", ("question", "case")),       # 遅 -> 遲
    ("safe_simp_ti", re.compile("\u9898"), "\u984c", ("question", "case")),       # 题 -> 題
    ("safe_simp_chuang", re.compile("\u521b"), "\u5275", ("question", "case")),   # 创 -> 創
    ("safe_simp_ya", re.compile("\u9e2d"), "\u9d28", ("question", "case")),       # 鸭 -> 鴨
)

# Tier 1B: Image-verified Type 2 rules formally promoted after Stage 2B pilot check.
# Strictly excludes 電様/電嚣 (bound as single-UID image patches), 日文長音符 ー, □ deletion,
# heuristic %, and blanket single-character 頻/用金/貨款 replacements.
PROMOTED_TYPE2_RULES: Tuple[RuleSpec, ...] = (
    ("promo_zhuan_u2836d", re.compile("\U0002836d"), "轉", ("question", "case")),
    ("promo_de_u65f3", re.compile("\u65f3"), "的", ("question", "case")),
    ("promo_lei_u7e87", re.compile("\u7e87"), "類", ("question", "case")),      # 纇 -> 類
    ("promo_lei_u9843", re.compile("\u9843"), "類", ("question", "case")),      # 顃 -> 類
    ("promo_katakana_kou_tou", re.compile("\u30ed頭"), "口頭", ("question", "case")),  # ロ頭 -> 口頭
    ("promo_ui_small_choice", re.compile(r"\n小[的旳]選擇\s*$"), "", ("option",)),
    ("promo_qing_ge_to_jiao_ge", re.compile("輕轕"), "轇轕", ("question", "case")),
    # Exact verified fixed phrases ONLY (zero blanket replacement).
    ("promo_pin_ben_ti_mu", re.compile("本頻題目"), "本類題目", ("question", "case")),
    ("promo_pin_tong_shi_jian", re.compile("同頻事件"), "同類事件", ("question", "case")),
    ("promo_pin_liang_dan_wei", re.compile("兩頻單位"), "兩類單位", ("question", "case")),
    ("promo_pin_tong_wen_ti", re.compile("同頻問題"), "同類問題", ("question", "case")),
    ("promo_pin_cha_ce_zhong", re.compile("查冊種頻"), "查冊種類", ("question", "case")),
    ("promo_pin_dai_li_bie", re.compile("代理頻別"), "代理類別", ("question", "case")),
    ("promo_pin_bu_fen_fen", re.compile("部分分頻"), "部分分類", ("question", "case")),
    ("promo_pin_ji_hua_bie", re.compile("計劃頻別"), "計劃類別", ("question", "case")),
    ("promo_pin_tong_zuo_tong", re.compile("同座同頻單位"), "同座同類單位", ("question", "case")),
    ("promo_yong_jin_xian_yi", re.compile("先議定用金"), "先議定佣金", ("question",)),
    ("promo_yong_jin_wei_yi", re.compile("未議定用金"), "未議定佣金", ("question",)),
    ("promo_yong_jin_wei_ren", re.compile("委任的用金條款"), "委任的佣金條款", ("question",)),
    ("promo_yong_jin_shou_qu", re.compile("收取的用金"), "收取的佣金", ("question",)),
    ("promo_yong_jin_fa_ding", re.compile("法定用金率"), "法定佣金率", ("question",)),
    ("promo_yong_jin_biao_ming", re.compile("表明用金金額"), "表明佣金金額", ("question",)),
    ("promo_yong_jin_jie_shi", re.compile("解釋用金"), "解釋佣金", ("question",)),
    ("promo_huo_kuan_chu_li", re.compile("處理貨款餘額"), "處理貸款餘額", ("question", "case")),
)

# Tier 2: Remaining unpromoted candidates awaiting full verification before Stage 2C.
CANDIDATE_RULES: Tuple[RuleSpec, ...] = (
    ("cand_zhuan_u8f4c", re.compile("\u8f4c"), "轉", ("question", "case")),
    ("cand_zun_rang", re.compile("尊讓"), "轉讓", ("question", "case")),
    ("cand_lei_u985f", re.compile("\u985f"), "類", ("question", "case")),         # 顟 -> 類
    ("cand_gou_mai", re.compile("溝買"), "購買", ("question", "case")),
    ("cand_man_lou", re.compile("瞒樓"), "購樓", ("question", "case")),
    ("cand_teng_ru", re.compile("腾入"), "購入", ("question", "case")),
    ("cand_cheng_gou_teng", re.compile("承腾"), "承購", ("case",)),
)

# Explicitly disabled historical / deferred rules recorded for provenance.
DISABLED_TYPE1_RULES: Tuple[str, ...] = (
    "strip_ui_percentage_badge",
    "remove_square_box",
    "typo_pin_to_lei_blanket",
    "typo_yong_jin_blanket",
    "typo_huo_kuan_blanket",
    "cand_dian_yang_ti_global",
    "cand_dian_xiao_qi_global",
    "cand_kata_long_dash_auto",
    "safe_simp_ju_to_ju",
    "safe_var_za_to_za",
    "merge_newlines",
)


def text_sha256(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def case_version_key(case_tuple: Tuple[str, str, str]) -> str:
    return f"{case_tuple[1]}:{case_tuple[2]}"


def has_valid_image_evidence(evidence: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(evidence, dict):
        return False
    if evidence.get("kind") not in ("image_verified", "crop_reocr"):
        return False
    sha = evidence.get("image_sha256")
    bbox = evidence.get("bbox_px")
    reviewer = evidence.get("reviewer")
    return (
        isinstance(sha, str) and len(sha) == 64
        and isinstance(bbox, (list, tuple)) and len(bbox) == 4
        and isinstance(reviewer, str) and bool(reviewer.strip())
    )


def check_type2_edit(
    before: str,
    after: str,
    rule_name: str,
    *,
    is_table_cell: bool = False,
    evidence: Optional[Dict[str, Any]] = None,
    allow_structural_fill: bool = False,
) -> Optional[Tuple[str, str]]:
    """Layered evidence guardrails for Type 2 questions and case blocks/cells."""
    if is_table_cell and not before.strip() and after.strip() and not allow_structural_fill:
        return ("empty_cell_autofill_forbidden", "empty cell requires original image verification")

    nums_changed = extract_numeric_sequences(before) != extract_numeric_sequences(after)
    if nums_changed and not has_valid_image_evidence(evidence):
        return (
            "numeric_requires_image_evidence",
            f"rule={rule_name} would alter numeric/date/amount/ID sequence without image evidence",
        )

    violation = validate_field(
        before,
        after,
        rule_name,
        protected_phrases=TYPE2_PROTECTED_PHRASES,
        whitelist_terms=TYPE2_WHITELIST_TERMS,
        division_normalizer=NOOP_DIVISION_NORM_RE,
        exempt_numeric=nums_changed and has_valid_image_evidence(evidence),
        allow_whitelist_gain=False,
        allow_division_hyphen_split=False,
    )
    if violation is not None:
        return violation
    return None


@dataclass(frozen=True)
class QuestionPatch:
    question_uid: str
    number: int
    field: str
    original_sha256: str
    old_text: str
    new_text: str
    rule_name: str
    tier: str
    status: str
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CasePatch:
    case_uid: str
    capture_version: str
    ocr_version: str
    page: int
    target_type: str  # "block" | "table_cell"
    target_id: str    # block index/id or table_id
    row: Optional[int]
    column: Optional[int]
    rowspan: Optional[int]
    colspan: Optional[int]
    line_ids: Tuple[str, ...]
    bbox_px: Tuple[float, ...]
    original_sha256: str
    old_text: str
    new_text: str
    rule_name: str
    tier: str
    status: str
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _apply_rule_set(
    text: str,
    rules: Sequence[RuleSpec],
    scope_tags: Sequence[str],
    *,
    is_table_cell: bool = False,
) -> Tuple[str, List[Dict[str, str]]]:
    current = text
    events: List[Dict[str, str]] = []
    tags = set(scope_tags)
    for rule_name, pattern, repl, allowed_scopes in rules:
        if not (tags & set(allowed_scopes)):
            continue
        if not pattern.search(current):
            continue
        candidate = pattern.sub(repl, current)
        if candidate == current:
            continue
        violation = check_type2_edit(
            current, candidate, rule_name, is_table_cell=is_table_cell
        )
        if violation is not None:
            reason, msg = violation
            events.append({
                "rule_name": rule_name,
                "status": f"rejected:{reason}",
                "reason": msg,
                "old_snippet": escape_snippet(current[:80]),
                "new_snippet": escape_snippet(candidate[:80]),
            })
            continue
        events.append({
            "rule_name": rule_name,
            "status": "applied",
            "reason": "",
            "old_snippet": escape_snippet(current),
            "new_snippet": escape_snippet(candidate),
        })
        current = candidate
    return current, events


def apply_question_rules(
    question: Dict[str, Any],
    *,
    include_promoted: bool = True,
    include_candidates: bool = False,
) -> Tuple[Dict[str, Any], List[QuestionPatch]]:
    """Return a copied question record and all per-field rule patch events."""
    result = json.loads(json.dumps(question, ensure_ascii=False))
    if isinstance(question.get("case"), tuple):
        result["case"] = tuple(question["case"])
    patches: List[QuestionPatch] = []
    tiers: List[Tuple[str, Sequence[RuleSpec]]] = [("safe_shared", SAFE_SHARED_RULES)]
    if include_promoted:
        tiers.append(("promoted_type2", PROMOTED_TYPE2_RULES))
    if include_candidates:
        tiers.append(("candidate_verified", CANDIDATE_RULES))

    def process_field(field_name: str, orig: str, scope_tags: Sequence[str]) -> str:
        cur = orig
        for tier_name, rule_set in tiers:
            before_tier = cur
            cur, events = _apply_rule_set(cur, rule_set, scope_tags, is_table_cell=False)
            for ev in events:
                patches.append(QuestionPatch(
                    question_uid=question["uid"],
                    number=question["number"],
                    field=field_name,
                    original_sha256=text_sha256(orig),
                    old_text=before_tier if ev["status"] == "applied" else ev["old_snippet"],
                    new_text=cur if ev["status"] == "applied" else ev["new_snippet"],
                    rule_name=ev["rule_name"],
                    tier=tier_name,
                    status=ev["status"],
                    reason=ev["reason"],
                    evidence={"scope": "rule_offline", "screenshots": question.get("screenshots", [])[:1]},
                ))
        return cur

    result["fields"]["stem"] = process_field("stem", question["fields"]["stem"], ("question",))
    for letter in "ABCDE":
        orig_opt = question["fields"]["options"].get(letter, "")
        result["fields"]["options"][letter] = process_field(
            f"option_{letter.lower()}", orig_opt, ("question", "option")
        )
    result["fields"]["explanation"] = process_field(
        "explanation", question["fields"]["explanation"], ("question",)
    )
    return result, patches


def apply_case_rules(
    case_key: Tuple[str, str, str],
    pages: Sequence[Dict[str, Any]],
    *,
    include_promoted: bool = True,
    include_candidates: bool = False,
) -> Tuple[List[Dict[str, Any]], List[CasePatch]]:
    """Apply rules to a deduplicated case version without altering table geometry."""
    case_uid, capture_ver, ocr_ver = case_key
    updated_pages = json.loads(json.dumps(list(pages), ensure_ascii=False))
    patches: List[CasePatch] = []
    tiers: List[Tuple[str, Sequence[RuleSpec]]] = [("safe_shared", SAFE_SHARED_RULES)]
    if include_promoted:
        tiers.append(("promoted_type2", PROMOTED_TYPE2_RULES))
    if include_candidates:
        tiers.append(("candidate_verified", CANDIDATE_RULES))

    for page in updated_pages:
        pnum = page["page"]
        img_meta = page["image"]

        for bi, block in enumerate(page["blocks"]):
            orig = block.get("text", "")
            line_ids = tuple(ln.get("line_id", "") for ln in block.get("lines") or ())
            bbox = tuple(float(x) for x in (block.get("bbox_px") or ()))
            cur = orig
            for tier_name, rule_set in tiers:
                before_tier = cur
                cur, events = _apply_rule_set(cur, rule_set, ("case",), is_table_cell=False)
                for ev in events:
                    patches.append(CasePatch(
                        case_uid=case_uid,
                        capture_version=capture_ver,
                        ocr_version=ocr_ver,
                        page=pnum,
                        target_type="block",
                        target_id=f"block:{bi}",
                        row=None, column=None, rowspan=None, colspan=None,
                        line_ids=line_ids,
                        bbox_px=bbox,
                        original_sha256=text_sha256(orig),
                        old_text=before_tier if ev["status"] == "applied" else ev["old_snippet"],
                        new_text=cur if ev["status"] == "applied" else ev["new_snippet"],
                        rule_name=ev["rule_name"],
                        tier=tier_name,
                        status=ev["status"],
                        reason=ev["reason"],
                        evidence={"scope": "rule_offline", "image_path": img_meta["path"], "image_sha256": img_meta["sha256"]},
                    ))
            block["text"] = cur

        for table in page["tables"]:
            tid = table.get("id", "?")
            for cell in table.get("cells") or ():
                orig = cell.get("text", "")
                line_ids = tuple(ln.get("line_id", "") for ln in cell.get("lines") or ())
                bbox = tuple(float(x) for x in (cell.get("bbox_px") or ()))
                cur = orig
                for tier_name, rule_set in tiers:
                    before_tier = cur
                    cur, events = _apply_rule_set(cur, rule_set, ("case",), is_table_cell=True)
                    for ev in events:
                        patches.append(CasePatch(
                            case_uid=case_uid,
                            capture_version=capture_ver,
                            ocr_version=ocr_ver,
                            page=pnum,
                            target_type="table_cell",
                            target_id=tid,
                            row=cell.get("row"),
                            column=cell.get("column"),
                            rowspan=cell.get("rowspan"),
                            colspan=cell.get("colspan"),
                            line_ids=line_ids,
                            bbox_px=bbox,
                            original_sha256=text_sha256(orig),
                            old_text=before_tier if ev["status"] == "applied" else ev["old_snippet"],
                            new_text=cur if ev["status"] == "applied" else ev["new_snippet"],
                            rule_name=ev["rule_name"],
                            tier=tier_name,
                            status=ev["status"],
                            reason=ev["reason"],
                            evidence={"scope": "rule_offline", "image_path": img_meta["path"], "image_sha256": img_meta["sha256"]},
                        ))
                cell["text"] = cur

    return updated_pages, patches


def classify_cross_page_table_pair(prev_table: Dict[str, Any], curr_table: Dict[str, Any]) -> str:
    """Classify two consecutive-page `kind=='table'` tables."""
    if prev_table.get("kind") != "table" or curr_table.get("kind") != "table":
        return "not_data_table"

    def header_text(tbl: Dict[str, Any]) -> str:
        return " ".join(
            (c.get("text") or "").strip().lower()
            for c in sorted(tbl.get("cells") or (), key=lambda x: x.get("column", 0))
            if c.get("row") == 1
        )

    p_hdr = header_text(prev_table)
    c_hdr = header_text(curr_table)
    p_cols = prev_table.get("column_count", 0)
    c_cols = curr_table.get("column_count", 0)

    # Known shared Land Register table headers indicate a logical continuation / same family.
    land_reg_tokens = ("memorial", "註冊", "文書", "nature", "consideration", "remarks", "備註")
    p_is_lr = sum(1 for tok in land_reg_tokens if tok in p_hdr) >= 2
    c_is_lr = sum(1 for tok in land_reg_tokens if tok in c_hdr) >= 2

    if p_cols == c_cols:
        return "same_table_continuation" if (p_is_lr and c_is_lr) or (p_hdr == c_hdr) else "same_column_count_other"
    if p_is_lr and c_is_lr:
        return "column_count_mismatch"
    return "different_table"


def rule_policy_summary() -> Dict[str, Any]:
    return {
        "safe_shared_rules": [name for name, _, _, _ in SAFE_SHARED_RULES],
        "promoted_type2_rules": [name for name, _, _, _ in PROMOTED_TYPE2_RULES],
        "candidate_rules": [name for name, _, _, _ in CANDIDATE_RULES],
        "disabled_type1_rules": list(DISABLED_TYPE1_RULES),
        "whitelist_terms": list(TYPE2_WHITELIST_TERMS),
        "protected_phrases": list(TYPE2_PROTECTED_PHRASES),
    }
