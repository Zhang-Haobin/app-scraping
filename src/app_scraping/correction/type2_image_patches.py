"""Image-evidence-bound targeted patches for Stage 2B pilot Type 2 anomalies.

Applies ONLY fixes explicitly verified against original screenshots/PDF crops,
checking UID, field, SHA256 hash, uniqueness, and image_sha256 provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .type2_rules import CasePatch, QuestionPatch, text_sha256


@dataclass(frozen=True)
class ImageBoundQuestionPatch:
    question_uid: str
    number: int
    field: str
    old_fragment: str
    new_fragment: str
    rule_name: str
    image_filename: str
    image_sha256: str
    bbox_px: Tuple[int, int, int, int]
    reviewer: str


@dataclass(frozen=True)
class ImageBoundCasePatch:
    case_uid: str
    page: int
    target_type: str  # "block" or "table_cell"
    target_id: str  # "block:3" or "T3"
    row: int | None
    column: int | None
    old_fragment: str
    new_fragment: str
    rule_name: str
    image_filename: str
    image_sha256: str
    bbox_px: Tuple[int, int, int, int]
    reviewer: str


# Post-Qwen image-verified case patches (applied AFTER Qwen/replay so pre_qwen_input and
# replay hashes remain immutable while keeping global edit_len_limit intact).
PILOT_POST_QWEN_CASE_IMAGE_PATCHES: Tuple[ImageBoundCasePatch, ...] = (
    ImageBoundCasePatch(
        case_uid="case-e79d514b5e1249d15e22f2a6be4320877823e2de73dc8785002c0d652c53d0b1",
        page=1,
        target_type="block",
        target_id="block:3",
        row=None,
        column=None,
        old_fragment="遺曬認證文件顯示法院已向鄧個珊發出遺曬認證授予害，她以遺曬執行人身分委託代理出售該單位。",
        new_fragment="遺囑認證文件顯示法院已向鄧佩珊發出遺囑認證授予書，她以遺囑執行人身分委託代理出售該單位。",
        rule_name="img_verified_c01_p1_probate_5chars",
        image_filename="page.png",
        image_sha256="7dbb0285fe1e377e2653df2485cc04630697345f76a84ded96f5bbf4c2ac3888",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit-c01-patch1",
    ),
    ImageBoundCasePatch(
        case_uid="case-b996c19b369b75d83a7bde390d11515e65cbdbcaa94667a8844c5b8c22a8fe13",
        page=4,
        target_type="table_cell",
        target_id="T3",
        row=3,
        column=2,
        old_fragment="「室內約590平方呎」",
        new_fragment="『室內約590平方呎』",
        rule_name="img_verified_c04_p4_double_corner_quotes",
        image_filename="page.png",
        image_sha256="ce38a1c0096f80d3bb9e91b82ac9e6e686b0a9125c151b0998806c4d851188b7",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit-c04-quote-revert",
    ),
)


# Additional Stage 2C pilot fixes (kept separate so Stage 2B pilot-v2 replay stays immutable).
STAGE2C_EXTRA_PILOT_CASE_PATCHES: Tuple[ImageBoundCasePatch, ...] = (
    ImageBoundCasePatch(
        case_uid="case-b996c19b369b75d83a7bde390d11515e65cbdbcaa94667a8844c5b8c22a8fe13",
        page=4,
        target_type="table_cell",
        target_id="T2",
        row=5,
        column=1,
        old_fragment="標18樓B室",
        new_fragment="標的18樓B室",
        rule_name="img_verified_c04_p4_t2_r5c1_biao_di",
        image_filename="page.png",
        image_sha256="ce38a1c0096f80d3bb9e91b82ac9e6e686b0a9125c151b0998806c4d851188b7",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit-c04-r5c1",
    ),
    ImageBoundCasePatch(
        case_uid="case-683faf4a68bb3f2eab4ea089d115047abf53d5858382d20b818183008a73a388",
        page=1,
        target_type="block",
        target_id="block:3",
        row=None,
        column=None,
        old_fragment="否決重大收瞒。",
        new_fragment="否決重大收購。",
        rule_name="img_verified_c07_p1_block3_shou_gou",
        image_filename="page.png",
        image_sha256="d88495bab3071507a4408379ba073181e264ffb5abc48fc5d4d8024b47564b52",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit-c07-block3",
    ),
)


STAGE2C_POST_QWEN_QUESTION_PATCHES: Tuple[ImageBoundQuestionPatch, ...] = (
    ImageBoundQuestionPatch(
        question_uid="q-137bb85144c678fd5aa4b28b25fbca430f4b8dc7918901a7aaf4578727acbe28",
        number=109,
        field="explanation",
        old_fragment="不能因同在查冊欄便視為",
        new_fragment="不能因同在轇轕欄便視為",
        rule_name="img_verified_q109_revert_jiao_ge",
        image_filename="after.png",
        image_sha256="e0998f5ceae9187a283842112c3c0e2115c8b803fa190bdcc716f3cbe1273bf9",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2c-visual-audit-a007-revert",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-a5d397399654716d546159b501e105683c41016d66b6daadd4a7a16bbd187494",
        number=150,
        field="option_a",
        old_fragment="，10%\n照用全部字句",
        new_fragment="照用全部字句",
        rule_name="img_verified_q150_strip_badge_10pct",
        image_filename="after.png",
        image_sha256="a0f5b057a825a7a2f16fb0b206cc2e52b5c49a192e89fa090c669855a7be4253",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2c-visual-audit-r01-badge",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-55448deab63422022c5f537134064f1bb466310555f40fc8217ed42dff7bb848",
        number=234,
        field="option_e",
        old_fragment="管理公司既沒有註冊，便不能發出帳單",
        new_fragment="管理公司既沒有註冊轇轕，便不能發出帳單",
        rule_name="img_verified_q234_revert_jiao_ge",
        image_filename="after.png",
        image_sha256="df2d6658483298c71a3f01d291aa81b37727f5a4a329232902dc4b3c8a07fe49",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2c-visual-audit-a010-revert",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-1c426c04187e7537063526a2256743b659b8ab1afad2c592f21150d38e0909b8",
        number=398,
        field="explanation",
        old_fragment="09-06_CRE.paf；",
        new_fragment="09-06_CRE.pdf；",
        rule_name="img_verified_q398_fix_pdf_ext",
        image_filename="supplement-01.png",
        image_sha256="3406f8f394b609fe58bffec4db4e702be2a138bdcdbf0e9b0969d10cac2f18ee",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2c-visual-audit-a019-fix",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-cf4efaa3c5fd506b50d8c99785d35ae1835c005f3f0c3fc9f551360792738d24",
        number=417,
        field="explanation",
        old_fragment="公司只有一頁從未講解或抽查的指引",
        new_fragment="領峯只有一頁從未講解或抽查的指引",
        rule_name="img_verified_q417_fix_ling_feng",
        image_filename="supplement-01.png",
        image_sha256="c4570cef0977ea3bc9d0213a2257c59dbe52b508cf38fb69e80286246ffd1556",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2c-visual-audit-a026-fix",
    ),
)

STAGE2C_POST_QWEN_CASE_PATCHES: Tuple[ImageBoundCasePatch, ...] = (
    # --- Reverts/fixes for AI new_applied errors (6) ---
    ImageBoundCasePatch(
        case_uid="case-68889e7867843658c90165e3ee6f9e4481640c8d6e906fc2a3cf08a0ec5a2db4",
        page=3, target_type="table_cell", target_id="T1", row=1, column=5,
        old_fragment="受益各方 IN FAVOUR OF", new_fragment="受惠各方 IN FAVOUR OF",
        rule_name="img_verified_c6888_p3_revert_shou_hui",
        image_filename="page.png", image_sha256="dfe7f15acfa51d574cb9c99d507e83e508d1bc1ff8d262d398f202cdf66608a6",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-a079-revert",
    ),
    ImageBoundCasePatch(
        case_uid="case-089c4fb52af4480cc4818e8107ddf733735d38dc114524286de4fb2784af6079",
        page=4, target_type="table_cell", target_id="T3", row=3, column=4,
        old_fragment="核對已註冊業主及按揭", new_fragment="核對已註冊業主及轇轕",
        rule_name="img_verified_c089c_p4_revert_jiao_ge",
        image_filename="page.png", image_sha256="cf4bc28a83767fa978ea25d230ecde4565a1c36e620bfcfe02738333750f944c",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-a091-revert",
    ),
    ImageBoundCasePatch(
        case_uid="case-bb882f9d4ca8cdcbdc7404cd0ed9f179cf853f8a90ed6f6d8728601b03795dac",
        page=3, target_type="table_cell", target_id="T1", row=3, column=5,
        old_fragment="OWNERS AND MANAGER", new_fragment="ALL OWNERS AND MANAGER",
        rule_name="img_verified_cbb88_p3_restore_all_owners",
        image_filename="page.png", image_sha256="dec1dc9b40b47c9a45757ac274f6ef0cc0a05199dd783311e77631017255b7f6",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-a114-revert",
    ),
    ImageBoundCasePatch(
        case_uid="case-bb882f9d4ca8cdcbdc7404cd0ed9f179cf853f8a90ed6f6d8728601b03795dac",
        page=4, target_type="table_cell", target_id="T3", row=2, column=2,
        old_fragment="張啟明以電郵提出指定人為藍港名義有限公司", new_fragment="張啟明以未簽電郵提出藍港名義有限公司",
        rule_name="img_verified_cbb88_p4_restore_wei_qian",
        image_filename="page.png", image_sha256="980250acd5aa7c9b2c2b522e4c507e65af2bcf42476e55470dcf988086729bbd",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-a116-revert",
    ),
    ImageBoundCasePatch(
        case_uid="case-a94a382cd7f49df2134d917fc050cc427308925d8ea9cda29065962dc2c02fb0",
        page=1, target_type="block", target_id="block:3", row=None, column=None,
        old_fragment="承接\n委任", new_fragment="承購\n委任",
        rule_name="img_verified_ca94a_p1_fix_cheng_gou",
        image_filename="page.png", image_sha256="ddddf3d27541aab9ddb428affc11e6e8cc6de96ed6c7ca14add0afb909cf27e9",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-a125-fix",
    ),
    ImageBoundCasePatch(
        case_uid="case-bf750d6821a121c63415bfb495b752161cc80a8ff572b107c5e1329f01b5504e",
        page=1, target_type="block", target_id="block:3", row=None, column=None,
        old_fragment="舊樓\n契所稱的建築面積", new_fragment="舊樓\n書所稱的建築面積",
        rule_name="img_verified_cbf75_p1_revert_lou_shu",
        image_filename="page.png", image_sha256="5048ae1beb24fe010b4c3ec0ac7968273208908f4d7e782079c455b7eb5870bf",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-a127-revert",
    ),
    # --- Verified true OCR errors recovered from rejected items (7) ---
    ImageBoundCasePatch(
        case_uid="case-78dcf5246e7275761f713f59c5ab79b2088f1de3ed01143ac5487c36062c7b14",
        page=6, target_type="table_cell", target_id="T2", row=5, column=2,
        old_fragment="待籔約前確認", new_fragment="待簽約前確認",
        rule_name="img_verified_c78dc_p6_fix_qian_yue",
        image_filename="page.png", image_sha256="d4ce58e3a596420e92fbd86a009f2f3172797f206f0d87a78bc1c69a7cef00e8",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r10-fix",
    ),
    ImageBoundCasePatch(
        case_uid="case-fb653ca8ecb8ac8debbd40d73aba788af7a7cadac839996b8864df995e3f6cb1",
        page=3, target_type="table_cell", target_id="T2", row=1, column=1,
        old_fragment="W3LI目飯", new_fragment="項目 ITEM",
        rule_name="img_verified_cfb65_p3_fix_hdr_item",
        image_filename="page.png", image_sha256="9ebcfbd4cbac7853974d0129432daa9bed18aec82eefe2a4b19c23d0ede96201",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r15-fix",
    ),
    ImageBoundCasePatch(
        case_uid="case-288f0bcb87b123445db00868c8a25381d396393030ad077f84ad2e21a42783d7",
        page=5, target_type="table_cell", target_id="T2", row=5, column=1,
        old_fragment="A00g", new_fragment="BODY",
        rule_name="img_verified_c288f_p5_fix_body_label",
        image_filename="page.png", image_sha256="6c2c92bad9a4876861fa8ebbab69976763608fd5f03dcc309a34f13bdd3232a3",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r16-fix",
    ),
    ImageBoundCasePatch(
        case_uid="case-288f0bcb87b123445db00868c8a25381d396393030ad077f84ad2e21a42783d7",
        page=5, target_type="table_cell", target_id="T3", row=1, column=1,
        old_fragment="W3LI目近", new_fragment="項目 ITEM",
        rule_name="img_verified_c288f_p5_fix_hdr_item",
        image_filename="page.png", image_sha256="6c2c92bad9a4876861fa8ebbab69976763608fd5f03dcc309a34f13bdd3232a3",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r17-fix",
    ),
    ImageBoundCasePatch(
        case_uid="case-4d4d8040add665a8414c6bd75aae9046399726d1a4e6295764045eb13788ec6b",
        page=4, target_type="table_cell", target_id="T1", row=4, column=1,
        old_fragment="其他已登記擊轕", new_fragment="其他已登記轇轕",
        rule_name="img_verified_c4d4d_p4_fix_jiao_ge",
        image_filename="page.png", image_sha256="c3a5d045a42dd27d1b16e7195fc9a9c75b5dc7a0c82493f1e610f2df057a088c",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r24-fix",
    ),
    ImageBoundCasePatch(
        case_uid="case-4d4d8040add665a8414c6bd75aae9046399726d1a4e6295764045eb13788ec6b",
        page=4, target_type="block", target_id="block:1", row=None, column=None,
        old_fragment="物業頍別 PART 1CITEM 6:PROPERTY CATEGORY",
        new_fragment="物業類別 PART 1 C ITEM 6: PROPERTY CATEGORY",
        rule_name="img_verified_c4d4d_p4_fix_category_hdr",
        image_filename="page.png", image_sha256="c3a5d045a42dd27d1b16e7195fc9a9c75b5dc7a0c82493f1e610f2df057a088c",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r23-fix",
    ),
    ImageBoundCasePatch(
        case_uid="case-4d4d8040add665a8414c6bd75aae9046399726d1a4e6295764045eb13788ec6b",
        page=4, target_type="table_cell", target_id="T2", row=2, column=1,
        old_fragment="現有文件所載顙別", new_fragment="現有文件所載類別",
        rule_name="img_verified_c4d4d_p4_fix_lei_bie",
        image_filename="page.png", image_sha256="c3a5d045a42dd27d1b16e7195fc9a9c75b5dc7a0c82493f1e610f2df057a088c",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r25-fix",
    ),
    # --- Format anomalies & remaining empty cell verified on original PNGs (5) ---
    ImageBoundCasePatch(
        case_uid="case-dd17699a345b86fd2aad408e0ade72a369bb1fb8176fcea35f5f6399e545cf4b",
        page=2, target_type="table_cell", target_id="T2", row=2, column=6,
        old_fragment="ASSIGNM ENT", new_fragment="ASSIGNMENT",
        rule_name="img_verified_cdd17_p2_fix_assignment",
        image_filename="page.png", image_sha256="1710dfa095d6ae8de2cb81d16ebe59c08e4ce456ddf0d815b2fd3fdc84500d7a",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-fmt-assignm",
    ),
    ImageBoundCasePatch(
        case_uid="case-dd17699a345b86fd2aad408e0ade72a369bb1fb8176fcea35f5f6399e545cf4b",
        page=2, target_type="table_cell", target_id="T2", row=2, column=7,
        old_fragment="HK$8,260,00 0", new_fragment="HK$8,260,000",
        rule_name="img_verified_cdd17_p2_fix_amount_8260k",
        image_filename="page.png", image_sha256="1710dfa095d6ae8de2cb81d16ebe59c08e4ce456ddf0d815b2fd3fdc84500d7a",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-fmt-8260k",
    ),
    ImageBoundCasePatch(
        case_uid="case-dd17699a345b86fd2aad408e0ade72a369bb1fb8176fcea35f5f6399e545cf4b",
        page=3, target_type="table_cell", target_id="T1", row=3, column=1,
        old_fragment="f:KS6062805", new_fragment="HK9606280050",
        rule_name="img_verified_cdd17_p3_fix_docid_hk960",
        image_filename="page.png", image_sha256="6289a7c8f9aa7f1c9cbf34af99e6d45bd37b45b29e9c5fad58f3cf501a2d4852",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-fmt-hk960",
    ),
    ImageBoundCasePatch(
        case_uid="case-5dc902a98f47e2c846cec1dd454e3e296b1a8c24b23e10f01c56092a847eb01b",
        page=2, target_type="table_cell", target_id="T2", row=2, column=7,
        old_fragment="HK$3,180,000,0\n00", new_fragment="HK$3,180,000,000",
        rule_name="img_verified_c5dc9_p2_fix_amount_3180m",
        image_filename="page.png", image_sha256="e27cb541b2910c7ccfffcb08700ce0b863b6fe4e7f476dbaa6ad4987c402628f",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-fmt-3180m",
    ),
    ImageBoundCasePatch(
        case_uid="case-b607f84f3cf616011e07f8e82c7ae0e0526a0873bc6168b4b91ee877665b9ad9",
        page=3, target_type="table_cell", target_id="T2", row=4, column=4,
        old_fragment="", new_fragment="收件、掃描及入帳資料輸入",
        rule_name="img_verified_cb607_p3_fill_duty_r4c4",
        image_filename="page.png", image_sha256="013a6c81ba13c175757b85422f85cf6b6dd509bf77c62fb54bfe2a7b68ea74f7",
        bbox_px=(0, 0, 1, 1), reviewer="stage2c-visual-audit-r4c4-fill",
    ),
)


def apply_post_qwen_image_verified_case_patches(
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    specs: Sequence[ImageBoundCasePatch] = PILOT_POST_QWEN_CASE_IMAGE_PATCHES,
) -> Tuple[Dict[Tuple[str, str, str], List[Dict[str, Any]]], List[CasePatch]]:
    """Apply image-SHA256-bound case patches after Qwen/replay without altering global guardrails."""
    updated_cases = {
        ck: json.loads(json.dumps(pages, ensure_ascii=False))
        for ck, pages in cases.items()
    }
    by_uid = {ck[0]: (ck, pages) for ck, pages in updated_cases.items()}
    events: List[CasePatch] = []

    for spec in specs:
        if spec.case_uid not in by_uid:
            continue
        ck, pages = by_uid[spec.case_uid]
        uid, cap, ocr = ck
        pg = next((p for p in pages if p["page"] == spec.page), None)
        if pg is None:
            raise ValueError(f"Case page {spec.page} missing for {spec.rule_name}")
        img = pg.get("image") or {}
        if Path(img.get("path", "")).name != spec.image_filename or img.get("sha256") != spec.image_sha256:
            raise ValueError(f"Image evidence hash mismatch for {spec.rule_name}")
        if spec.target_type == "block":
            idx = int(spec.target_id.split(":", 1)[1])
            obj = pg["blocks"][idx]
            rowspan = colspan = None
        elif spec.target_type == "table_cell":
            tbl = next(t for t in pg["tables"] if t["id"] == spec.target_id)
            obj = next(c for c in tbl["cells"] if c["row"] == spec.row and c["column"] == spec.column)
            rowspan, colspan = obj.get("rowspan"), obj.get("colspan")
        else:
            raise ValueError(f"Unsupported case target_type: {spec.target_type}")
        cur = obj.get("text", "")
        if spec.old_fragment == "":
            cnt = 1 if cur == "" else 0
            updated = spec.new_fragment if cnt == 1 else cur
        else:
            cnt = cur.count(spec.old_fragment)
            updated = cur.replace(spec.old_fragment, spec.new_fragment, 1) if cnt == 1 else cur
        if cnt != 1:
            raise ValueError(
                f"Case image patch uniqueness failed for {spec.rule_name}: "
                f"count={cnt} for {spec.old_fragment!r}"
            )
        obj["text"] = updated
        events.append(CasePatch(
            case_uid=uid, capture_version=cap, ocr_version=ocr, page=spec.page,
            target_type=spec.target_type, target_id=spec.target_id,
            row=spec.row, column=spec.column, rowspan=rowspan, colspan=colspan,
            line_ids=tuple(ln.get("line_id", "") for ln in obj.get("lines", ()) if ln.get("line_id")),
            bbox_px=tuple(float(x) for x in (obj.get("bbox_px") or spec.bbox_px)),
            original_sha256=text_sha256(cur),
            old_text=spec.old_fragment,
            new_text=spec.new_fragment,
            rule_name=spec.rule_name,
            tier="image_verified_post_qwen",
            status="applied",
            reason="",
            evidence={
                "kind": "image_verified",
                "image_path": img["path"],
                "image_sha256": img["sha256"],
                "bbox_px": list(spec.bbox_px),
                "reviewer": spec.reviewer,
            },
        ))
    return updated_cases, events


# Single-location fixes bound strictly to UID + field + image evidence (NOT globalized).
PILOT_QUESTION_IMAGE_PATCHES: Tuple[ImageBoundQuestionPatch, ...] = (
    ImageBoundQuestionPatch(
        question_uid="q-4c927ec15921f51e7a93d26410c2399da88ec9244d12036836ff71b98b606848",
        number=95,
        field="option_c",
        old_fragment="電様品牌",
        new_fragment="電梯品牌",
        rule_name="img_verified_q95_dian_ti",
        image_filename="after.png",
        image_sha256="8c0a1f1fc4c30ae2b10c9b08096aaf80637f696526023e8d4f32de8e4401c3dc",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-b96278040c9324d74fa9845f918fe65eac93b4072379f1a511aaf2f3ea1d9d75",
        number=349,
        field="option_a",
        old_fragment="只拍攝電嚣照片",
        new_fragment="只拍攝電器照片",
        rule_name="img_verified_q349_dian_qi",
        image_filename="after.png",
        image_sha256="892f900cfaf992ea0f7b74653d61987e24702c2363f501b1e647620b3066f845",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-0323795b15acc24cbdfb44c8e2b2c9cc7270911b8a3c43bfd547a6c0b41edecb",
        number=177,
        field="explanation",
        old_fragment="反而多了新負\n□",
        new_fragment="反而多了新的負\n擔。",
        rule_name="img_verified_q177_box_dan",
        image_filename="supplement-01.png",
        image_sha256="403bbb642ece012c65c394da75de285c477e78a86169a7113e263957e83ecfde",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit+reocr",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-7eb149a795aabd35032594810d6e386077b7daf4140ce5a4677e52bcec49466d",
        number=376,
        field="explanation",
        old_fragment="用途及移頻別須在收集時或之前",
        new_fragment="用途及轉移類別須在收集時或之前",
        rule_name="img_verified_q376_zhuan_yi_lei_bie",
        image_filename="supplement-01.png",
        image_sha256="c7a9b37738820c232176bd9ce207b1c63543af42daab824428ce75ca01d88f05",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit",
    ),
)

# Q3 AT prefix audit note: raw OCR ALREADY contains AT2106280142 (verified, no edit needed!).
VERIFIED_NO_CHANGE_NOTES: Tuple[Dict[str, str], ...] = (
    {
        "entity_kind": "question",
        "entity_uid": "q-87b09f83d99224c0273e9418edd44843d1659f696c9eb6cfdced1113c6e17352",
        "number": "3",
        "field": "option_d",
        "note": "Raw OCR already contains full ID 'AT2106280142' (earlier 10-char diff snippet truncated 'AT'). Verified against after.png; no duplicate prefix added.",
    },
    {
        "entity_kind": "case",
        "entity_uid": "case-b996c19b369b75d83a7bde390d11515e65cbdbcaa94667a8844c5b8c22a8fe13",
        "number": "",
        "field": "p3:T1:r2c8",
        "note": "Crop ink check ink_ratio=0.0 confirmed genuinely blank REMARKS cell in original PDF; left empty.",
    },
)


def _get_q_field(q: Dict[str, Any], fld: str) -> str:
    if fld == "stem":
        return q["fields"]["stem"]
    if fld == "explanation":
        return q["fields"]["explanation"]
    if fld.startswith("option_"):
        return q["fields"]["options"][fld.split("_", 1)[1].upper()]
    raise ValueError(f"unknown question field: {fld}")


def _set_q_field(q: Dict[str, Any], fld: str, val: str) -> None:
    if fld == "stem":
        q["fields"]["stem"] = val
    elif fld == "explanation":
        q["fields"]["explanation"] = val
    elif fld.startswith("option_"):
        q["fields"]["options"][fld.split("_", 1)[1].upper()] = val
    else:
        raise ValueError(f"unknown question field: {fld}")


def apply_image_verified_question_patches(
    questions: Sequence[Dict[str, Any]],
    specs: Sequence[ImageBoundQuestionPatch] = PILOT_QUESTION_IMAGE_PATCHES,
) -> Tuple[List[Dict[str, Any]], List[QuestionPatch]]:
    out_qs = [json.loads(json.dumps(q, ensure_ascii=False)) for q in questions]
    for orig, copied in zip(questions, out_qs):
        if isinstance(orig.get("case"), tuple):
            copied["case"] = tuple(orig["case"])
    by_uid = {q["uid"]: q for q in out_qs}
    events: List[QuestionPatch] = []

    for spec in specs:
        if spec.question_uid not in by_uid:
            continue
        q = by_uid[spec.question_uid]
        shot = next(
            (s for s in q.get("screenshots", ()) if Path(s["path"]).name == spec.image_filename),
            None,
        )
        if shot is None or shot.get("sha256") != spec.image_sha256:
            raise ValueError(f"Image evidence hash mismatch for Q{spec.number} ({spec.rule_name})")
        cur = _get_q_field(q, spec.field)
        cnt = cur.count(spec.old_fragment)
        if cnt != 1:
            raise ValueError(
                f"Image patch uniqueness failed for Q{spec.number} {spec.field}: "
                f"count={cnt} for {spec.old_fragment!r}"
            )
        updated = cur.replace(spec.old_fragment, spec.new_fragment, 1)
        _set_q_field(q, spec.field, updated)
        events.append(QuestionPatch(
            question_uid=spec.question_uid,
            number=spec.number,
            field=spec.field,
            original_sha256=text_sha256(cur),
            old_text=spec.old_fragment,
            new_text=spec.new_fragment,
            rule_name=spec.rule_name,
            tier="image_verified",
            status="applied",
            reason="",
            evidence={
                "kind": "image_verified",
                "image_path": shot["path"],
                "image_sha256": shot["sha256"],
                "bbox_px": list(spec.bbox_px),
                "reviewer": spec.reviewer,
            },
        ))
    return out_qs, events


def apply_image_verified_case_table_repairs(
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    reocr_results: Dict[str, Any],
) -> Tuple[Dict[Tuple[str, str, str], List[Dict[str, Any]]], List[CasePatch]]:
    """Apply verified crop re-OCR table repairs for e79d514b5 p2 T2 (2x8) and e32dba81b p6 T3 (dash cells + unassigned)."""
    updated_cases = {
        ck: json.loads(json.dumps(pages, ensure_ascii=False))
        for ck, pages in cases.items()
    }
    events: List[CasePatch] = []

    for ck, pages in updated_cases.items():
        uid, cap, ocr = ck
        # 1. case-e79d514b5 p2 T2: replace merged 2x6 table with verified 2x8 table from crop re-OCR.
        if uid.startswith("case-e79d514b5") and "case-e79d514b5_p2_T2" in reocr_results.get("tables", {}):
            re_tbl = reocr_results["tables"]["case-e79d514b5_p2_T2"]["reocr"]
            p2 = pages[1]
            t2_idx = next(i for i, t in enumerate(p2["tables"]) if t["id"] == "T2")
            orig_t2 = p2["tables"][t2_idx]
            new_cells = []
            for cell in re_tbl["cells"]:
                new_cells.append({
                    "row": cell["row"],
                    "column": cell["column"],
                    "rowspan": 1,
                    "colspan": 1,
                    "bbox_px": cell["bbox_px"],
                    "lines": [{"line_id": f"reocr-p2-T2-r{cell['row']}c{cell['column']}", "bbox_px": cell["bbox_px"], "text": cell["text"], "confidence": cell["min_confidence"] or 1.0, "word_fragment": False}] if cell["text"] else [],
                    "text": cell["text"],
                })
            p2["tables"][t2_idx] = {
                **orig_t2,
                "row_count": re_tbl["row_count"],
                "column_count": re_tbl["column_count"],
                "column_edges_px": re_tbl["column_edges_px"],
                "cells": new_cells,
                "unassigned": [],
            }
            events.append(CasePatch(
                case_uid=uid, capture_version=cap, ocr_version=ocr, page=2,
                target_type="table", target_id="T2",
                row=None, column=None, rowspan=None, colspan=None,
                line_ids=(), bbox_px=tuple(float(x) for x in orig_t2["bbox_px"]),
                original_sha256=text_sha256(json.dumps(orig_t2, ensure_ascii=False, sort_keys=True)),
                old_text=f"shape={orig_t2['row_count']}x{orig_t2['column_count']}",
                new_text=f"shape={re_tbl['row_count']}x{re_tbl['column_count']}",
                rule_name="crop_reocr_table_split_2x8",
                tier="crop_reocr",
                status="applied",
                evidence={"kind": "crop_reocr", "image_path": p2["image"]["path"], "image_sha256": p2["image"]["sha256"], "full_crop_png": re_tbl["full_crop_png"], "reviewer": "stage2b-reocr+visual"},
            ))

        # 2. case-e32dba81b p6 T3: resolve unassigned 'HK$80,000現金一', 5 dash cells ('—'), and r2c7 保險雑 -> 保險箱.
        elif uid.startswith("case-e32dba81b") and "case-e32dba81b_p6_T3" in reocr_results.get("tables", {}):
            re_tbl = reocr_results["tables"]["case-e32dba81b_p6_T3"]["reocr"]
            p6 = pages[5]
            t3 = next(t for t in p6["tables"] if t["id"] == "T3")
            re_map = {(c["row"], c["column"]): c for c in re_tbl["cells"]}
            if t3.get("unassigned"):
                old_u = json.dumps(t3["unassigned"], ensure_ascii=False)
                t3["unassigned"] = []
                events.append(CasePatch(
                    case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                    target_type="table_unassigned", target_id="T3",
                    row=None, column=None, rowspan=None, colspan=None,
                    line_ids=(), bbox_px=tuple(float(x) for x in t3["bbox_px"]),
                    original_sha256=text_sha256(old_u),
                    old_text="HK$80,000現金一",
                    new_text="reassigned -> r2c5='HK$80,000現金', r2c6='—'",
                    rule_name="crop_reocr_unassigned_split",
                    tier="crop_reocr",
                    status="applied",
                    evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "full_crop_png": re_tbl["full_crop_png"], "reviewer": "stage2b-reocr+visual"},
                ))
            for cell in t3["cells"]:
                rc = (cell["row"], cell["column"])
                re_c = re_map.get(rc)
                if re_c is None:
                    continue
                if rc == (2, 5) and not cell["text"].strip():
                    orig = cell["text"]
                    cell["text"] = "HK$80,000現金"
                    events.append(CasePatch(
                        case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                        target_type="table_cell", target_id="T3",
                        row=2, column=5, rowspan=cell["rowspan"], colspan=cell["colspan"],
                        line_ids=(), bbox_px=tuple(float(x) for x in cell["bbox_px"]),
                        original_sha256=text_sha256(orig), old_text=orig, new_text=cell["text"],
                        rule_name="crop_reocr_cell_text", tier="crop_reocr", status="applied",
                        evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "bbox_px": re_c["bbox_px"], "reviewer": "stage2b-reocr+visual"},
                    ))
                elif re_c["ink"]["classification"] == "dash_symbol" and not cell["text"].strip():
                    orig = cell["text"]
                    cell["text"] = "—"
                    events.append(CasePatch(
                        case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                        target_type="table_cell", target_id="T3",
                        row=cell["row"], column=cell["column"], rowspan=cell["rowspan"], colspan=cell["colspan"],
                        line_ids=(), bbox_px=tuple(float(x) for x in cell["bbox_px"]),
                        original_sha256=text_sha256(orig), old_text=orig, new_text="—",
                        rule_name="crop_reocr_dash_symbol", tier="crop_reocr", status="applied",
                        evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "bbox_px": re_c["bbox_px"], "reviewer": "stage2b-reocr+visual"},
                    ))
                elif rc == (2, 7) and "保險雑" in cell["text"]:
                    orig = cell["text"]
                    cell["text"] = orig.replace("保險雑", "保險箱")
                    events.append(CasePatch(
                        case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                        target_type="table_cell", target_id="T3",
                        row=2, column=7, rowspan=cell["rowspan"], colspan=cell["colspan"],
                        line_ids=(), bbox_px=tuple(float(x) for x in cell["bbox_px"]),
                        original_sha256=text_sha256(orig), old_text=orig, new_text=cell["text"],
                        rule_name="crop_reocr_bao_xian_xiang", tier="crop_reocr", status="applied",
                        evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "bbox_px": re_c["bbox_px"], "reviewer": "stage2b-reocr+visual"},
                    ))

    return updated_cases, events
