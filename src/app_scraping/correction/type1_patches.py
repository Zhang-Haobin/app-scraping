"""Frozen Type 1 terminal patches and the existing final dataset audit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence, Tuple

from ..pipeline_state import Pause
from . import type1_rules as ct
from .formats import byte_hash


DIFF_COLUMNS: Tuple[str, ...] = (
    "row_num",
    "field",
    "category",
    "old",
    "new",
)

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df]")

BRACKET_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("（", "）"),
    ("(", ")"),
    ("「", "」"),
    ("『", "』"),
    ("《", "》"),
    ("〈", "〉"),
    ("“", "”"),
    ("【", "】"),
    ("[", "]"),
    ("〔", "〕"),
)


@dataclass(frozen=True)
class PatchSpec:
    row_num: int
    field: str
    category: str
    old: str
    new: str


PATCHES: Tuple[PatchSpec, ...] = (
    # 1. Revert / fix 5 LLM over-edits (6 replacements).
    PatchSpec(881, "test_content", "llm_revert", "與其後有值真誠買家的的已登記文書衝突", "與其後有值真誠買家的已登記文書衝突"),
    PatchSpec(577, "test_content", "llm_revert", "述明其並無處理位於香港的物業", "述明其並無處理位於香港物業的牌照"),
    PatchSpec(258, "test_content", "llm_revert", "保管疏忽遺失本", "保管疏忽遺失副本"),
    PatchSpec(258, "real_answer_description", "llm_revert", "未能妥善保管而遺失正本", "未能妥善保管而遺失副本"),
    PatchSpec(20, "test_content", "llm_revert", "入獄3 個月以示警戒", "入獄3 個月以示懲戒"),
    PatchSpec(13, "test_content", "llm_revert", "說明公司所代表的身分", "說明公司行事的身分"),
    # 2. Apply 5 real OCR fixes previously blocked by guardrails (9 replacements).
    PatchSpec(
        142,
        "test_answer_b",
        "guard_blocked_ocr_fix",
        "與有意膳買的人商議，並把所有有關該物業要約交予黃先3%生",
        "與有意購買的人商議，並把所有有關該物業要約交予黃先生",
    ),
    PatchSpec(483, "test_answer_e", "guard_blocked_ocr_fix", "委任管5A%理人", "委任管理人"),
    PatchSpec(147, "real_answer_description", "guard_blocked_ocr_fix", "土地查冊本（（ii）正確）", "土地查冊副本（（ii）正確）"),
    PatchSpec(147, "real_answer_description", "guard_blocked_ocr_fix", "正本或本，惟買方", "正本或副本，惟買方"),
    PatchSpec(306, "test_content", "guard_blocked_ocr_fix", "隨表格附上有關物業的土地查冊本", "隨表格附上有關物業的土地查冊副本"),
    PatchSpec(306, "real_answer_description", "guard_blocked_ocr_fix", "土地查冊到本；", "土地查冊副本；"),
    PatchSpec(306, "real_answer_description", "guard_blocked_ocr_fix", "表格1正本或本，", "表格1正本或副本，"),
    PatchSpec(306, "real_answer_description", "guard_blocked_ocr_fix", "附上土地查冊本；", "附上土地查冊副本；"),
    PatchSpec(321, "real_answer_description", "guard_blocked_ocr_fix", "相反，囀讓契、按揭", "相反，轉讓契、按揭"),
    # 3. Clean up 18 residual OCR defects found on full-table rescan.
    PatchSpec(911, "test_content", "residual_ocr_fix", "具關鍵性虚假資料", "具關鍵性虛假資料"),
    PatchSpec(594, "real_answer_description", "residual_ocr_fix", "抵銷倗金", "抵銷佣金"),
    PatchSpec(794, "test_answer_a", "residual_ocr_fix", "永久母須再作申報", "永久毋須再作申報"),
    PatchSpec(577, "real_answer_description", "residual_ocr_fix", "D含ili漏i", "D含iii漏i"),
    PatchSpec(729, "test_content", "residual_ocr_fix", "變得不通合原本租賃的目的", "變得不適合原本租賃的目的"),
    PatchSpec(374, "test_answer_b", "residual_ocr_fix", "在查冊本註明己清繳", "在查冊副本註明已清繳"),
    PatchSpec(116, "test_answer_a", "residual_ocr_fix", "向買方提及白資料", "向買方提及的資料"),
    PatchSpec(654, "test_answer_b", "residual_ocr_fix", "通用且有效白證明", "通用且有效的證明"),
    PatchSpec(848, "test_content", "residual_ocr_fix", "沒有該地點白營業詳情說明書", "沒有該地點的營業詳情說明書"),
    PatchSpec(111, "test_content", "residual_ocr_fix", "轉讓契的到本", "轉讓契的副本"),
    PatchSpec(159, "real_answer_description", "residual_ocr_fix", "「佔用許可證」到本費用", "「佔用許可證」副本費用"),
    PatchSpec(111, "real_answer_description", "residual_ocr_fix", "最近一份讓契本", "最近一份轉讓契副本"),
    PatchSpec(127, "test_content", "residual_ocr_fix", "正式買賣合約及讓契", "正式買賣合約及轉讓契"),
    PatchSpec(234, "test_content", "residual_ocr_fix", "同一物業有兩份讓契", "同一物業有兩份轉讓契"),
    PatchSpec(315, "real_answer_description", "residual_ocr_fix", "由律師查閱讓契、", "由律師查閱轉讓契、"),
    PatchSpec(452, "test_content", "residual_ocr_fix", "送讓契／無償讓契的存在", "送讓契／無償轉讓契的存在"),
    PatchSpec(468, "test_content", "residual_ocr_fix", "正式買賣合約及讓契", "正式買賣合約及轉讓契"),
    PatchSpec(859, "real_answer_description", "residual_ocr_fix", "權益有關的讓契、", "權益有關的轉讓契、"),
)


@dataclass(frozen=True)
class BoundPatch:
    patch_id: str
    uid: str
    spec: PatchSpec
    before_sha256: str
    after_sha256: str


def _replace_once(cell, spec, patch_id):
    count = cell.count(spec.old)
    if not spec.old or count != 1:
        raise Pause(f"{patch_id} expected one old fragment in {spec.field}, found {count}")
    return cell.replace(spec.old, spec.new, 1)


def _rows_by_uid(rows, uids):
    indexed = {uid: dict(row) for uid, row in zip(uids, rows, strict=True)}
    if len(indexed) != len(rows):
        raise Pause("duplicate question UID in patch input")
    return indexed


def bind_patches(frozen_rows, uids, patches=PATCHES):
    """Translate legacy positions once, against the exact frozen Qwen output."""
    working = _rows_by_uid(frozen_rows, uids)
    bound = []
    for index, spec in enumerate(patches, 1):
        patch_id = f"type1-legacy-postpatch-{index:03}"
        if not 1 <= spec.row_num <= len(uids) or spec.field not in ct.TEXT_COLS:
            raise Pause(f"{patch_id} has an invalid frozen position or field")
        uid = uids[spec.row_num - 1]
        prior = working[uid][spec.field]
        revised = _replace_once(prior, spec, patch_id)
        bound.append(BoundPatch(patch_id, uid, spec, byte_hash(prior.encode()), byte_hash(revised.encode())))
        working[uid][spec.field] = revised
    return bound


def apply_bound_patches(rows, uids, patches):
    working = _rows_by_uid(rows, uids)
    for patch in patches:
        field = patch.spec.field
        if patch.uid not in working or field not in ct.TEXT_COLS:
            raise Pause(f"{patch.patch_id} targets an unknown UID or protected field")
        prior = working[patch.uid][field]
        if byte_hash(prior.encode()) != patch.before_sha256:
            raise Pause(f"{patch.patch_id} input hash conflict for {patch.uid}/{field}")
        revised = _replace_once(prior, patch.spec, patch.patch_id)
        if byte_hash(revised.encode()) != patch.after_sha256:
            raise Pause(f"{patch.patch_id} output hash conflict for {patch.uid}/{field}")
        working[patch.uid][field] = revised
    return [working[uid] for uid in uids]


def audit_dataset(
    orig_rows: Sequence[dict[str, str]],
    final_rows: Sequence[dict[str, str]],
    fieldnames: Sequence[str],
) -> dict:
    """Run final structural, balance, tab-table, and Big5-HKSCS encoding checks."""
    ct.validate_dataset_invariants(
        orig_rows=orig_rows,
        cleaned_rows=final_rows,
        fieldnames=fieldnames,
        expected_rows=970,
    )
    # Bracket / quote balance across the entire table (text columns).
    imbalanced_global = []
    imbalanced_cells = []
    for open_ch, close_ch in BRACKET_PAIRS:
        o_tot = sum(r[c].count(open_ch) for r in final_rows for c in ct.TEXT_COLS)
        c_tot = sum(r[c].count(close_ch) for r in final_rows for c in ct.TEXT_COLS)
        if o_tot != c_tot:
            imbalanced_global.append((open_ch + close_ch, o_tot, c_tot))
        for rn, r in enumerate(final_rows, start=1):
            for c in ct.TEXT_COLS:
                o_c = r[c].count(open_ch)
                c_c = r[c].count(close_ch)
                if o_c != c_c:
                    imbalanced_cells.append((rn, c, open_ch + close_ch, o_c, c_c))

    # Tab-bearing tables.
    tab_rows = [
        rn for rn, r in enumerate(final_rows, start=1)
        if any("\t" in r[c] for c in ct.TEXT_COLS)
    ]
    total_tabs = sum(r[c].count("\t") for r in final_rows for c in ct.TEXT_COLS)
    # Big5-HKSCS unencodable CJK characters.
    bad_cjk = {}
    bad_cjk_total = 0
    for rn, r in enumerate(final_rows, start=1):
        for c in ct.TEXT_COLS:
            for ch in CJK_RE.findall(r[c]):
                try:
                    ch.encode("big5hkscs")
                except UnicodeEncodeError:
                    bad_cjk_total += 1
                    bad_cjk.setdefault(ch, []).append((rn, c))
    return {"rows": len(final_rows), "columns": len(fieldnames), "preserved_columns": len(ct.PRESERVED_COLS),
            "global_bracket_imbalances": imbalanced_global, "cell_bracket_imbalances": imbalanced_cells,
            "tab_rows": len(tab_rows), "tabs": total_tabs,
            "big5_hkscs_unencodable_count": bad_cjk_total, "big5_hkscs_unencodable": bad_cjk}
