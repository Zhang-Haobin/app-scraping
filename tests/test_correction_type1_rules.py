#!/usr/bin/env python3
"""Unit tests for clean_type1.py."""

from __future__ import annotations

import csv
import re
import tempfile
import unittest
from pathlib import Path

from src.app_scraping.correction import type1_rules as ct


def make_row(**overrides: str) -> dict[str, str]:
    row = {col: "" for col in ct.EXPECTED_COLUMNS}
    row["test_property_id"] = "T-0001"
    row["test_content"] = "題目內容"
    row["test_answer_a"] = "選項甲"
    row["test_answer_b"] = "選項乙"
    row["test_answer_c"] = "選項丙"
    row["test_answer_d"] = "選項丁"
    row["test_answer_e"] = ""
    row["real_answer"] = "A"
    row["real_answer_description"] = "解析內容"
    row["answer_wrong"] = "0"
    row["remark"] = "keep-raw"
    row["create_time"] = "2026-01-01 00:00:00"
    row["update_time"] = "2026-01-02 00:00:00"
    row["isDelete"] = "0"
    row["type"] = "1"
    row.update(overrides)
    return row


class TestPercentageFilter(unittest.TestCase):
    def test_strips_when_three_plus_options_sum_to_100(self) -> None:
        row = make_row(
            test_answer_a="代理須書面披露 25%",
            test_answer_b="代理毋須披露\n35%",
            test_answer_c="僅口頭通知即可40%",
            test_answer_d="交由律師決定",
        )
        cleaned, stats = ct.clean_rows([row])
        self.assertEqual(cleaned[0]["test_answer_a"], "代理須書面披露")
        self.assertEqual(cleaned[0]["test_answer_b"], "代理毋須披露")
        self.assertEqual(cleaned[0]["test_answer_c"], "僅口頭通知即可")
        self.assertEqual(cleaned[0]["test_answer_d"], "交由律師決定")
        self.assertEqual(stats.rule_hits[ct.RULE_STRIP_PCT], 3)

    def test_strips_at_inclusive_sum_boundaries_97_and_103(self) -> None:
        row_97 = make_row(
            test_answer_a="甲 32%",
            test_answer_b="乙 32%",
            test_answer_c="丙 33%",
        )
        cleaned_97, _ = ct.clean_rows([row_97])
        self.assertEqual(cleaned_97[0]["test_answer_a"], "甲")
        self.assertEqual(cleaned_97[0]["test_answer_c"], "丙")

        row_103 = make_row(
            test_answer_a="甲 34%",
            test_answer_b="乙 34%",
            test_answer_c="丙 35%",
        )
        cleaned_103, _ = ct.clean_rows([row_103])
        self.assertEqual(cleaned_103[0]["test_answer_a"], "甲")
        self.assertEqual(cleaned_103[0]["test_answer_c"], "丙")

    def test_keeps_when_sum_outside_range(self) -> None:
        row_low = make_row(
            test_answer_a="甲 32%",
            test_answer_b="乙 32%",
            test_answer_c="丙 32.9%",
        )
        cleaned_low, stats_low = ct.clean_rows([row_low])
        self.assertEqual(cleaned_low[0]["test_answer_a"], "甲 32%")
        self.assertEqual(stats_low.rule_hits[ct.RULE_STRIP_PCT], 0)

        row_high = make_row(
            test_answer_a="甲 34%",
            test_answer_b="乙 34%",
            test_answer_c="丙 35.1%",
        )
        cleaned_high, stats_high = ct.clean_rows([row_high])
        self.assertEqual(cleaned_high[0]["test_answer_c"], "丙 35.1%")
        self.assertEqual(stats_high.rule_hits[ct.RULE_STRIP_PCT], 0)

    def test_keeps_pure_numeric_answers(self) -> None:
        row = make_row(
            test_answer_a="25%",
            test_answer_b="2.25%",
            test_answer_c="50%",
            test_answer_d="22.75%",
        )
        cleaned, stats = ct.clean_rows([row])
        self.assertEqual(cleaned[0]["test_answer_a"], "25%")
        self.assertEqual(cleaned[0]["test_answer_b"], "2.25%")
        self.assertEqual(cleaned[0]["test_answer_c"], "50%")
        self.assertEqual(cleaned[0]["test_answer_d"], "22.75%")
        self.assertEqual(stats.rule_hits[ct.RULE_STRIP_PCT], 0)

    def test_keeps_when_only_one_or_two_options_have_percent(self) -> None:
        row_one = make_row(test_answer_a="方案一 100%")
        cleaned_one, stats_one = ct.clean_rows([row_one])
        self.assertEqual(cleaned_one[0]["test_answer_a"], "方案一 100%")
        self.assertEqual(stats_one.rule_hits[ct.RULE_STRIP_PCT], 0)

        row_two = make_row(
            test_answer_a="方案一 50%",
            test_answer_b="方案二 50%",
        )
        cleaned_two, stats_two = ct.clean_rows([row_two])
        self.assertEqual(cleaned_two[0]["test_answer_a"], "方案一 50%")
        self.assertEqual(cleaned_two[0]["test_answer_b"], "方案二 50%")
        self.assertEqual(stats_two.rule_hits[ct.RULE_STRIP_PCT], 0)


class TestOcrTyposAndDrift(unittest.TestCase):
    def test_all_ocr_typo_rules(self) -> None:
        cases = [
            ("\U0002836d讓", "轉讓", "typo_zhuan_u2836d"),
            ("\u8f4c移", "轉移", "typo_zhuan_u8f4c"),
            ("尊讓契", "轉讓契", "typo_zun_rang"),
            ("物業旳面積", "物業的面積", "typo_de_u65f3"),
            ("追討用金", "追討佣金", "typo_yong_jin"),
            ("溝買單位", "購買單位", "typo_gou_mai"),
            ("瞒樓意向", "購樓意向", "typo_man_lou"),
            ("腾入住宅", "購入住宅", "typo_teng_ru"),
            ("周未假期", "周末假期", "typo_zhou_wei"),
            ("內部樓様", "內部樓梯", "typo_lou_ti_yang_trad"),
            ("天台樓样", "天台樓梯", "typo_lou_ti_yang_simp"),
            ("富作超過", "當作超過", "typo_fu_zuo"),
            ("（ili）正確", "（iii）正確", "typo_roman_ili"),
            ("甲纇地盤", "甲類地盤", "typo_class_jia"),
            ("乙顃地盤", "乙類地盤", "typo_class_yi"),
            ("丙纇地盤", "丙類地盤", "typo_class_bing"),
            ("丁纇地盤", "丁類地盤", "typo_class_ding"),
            ("物業種纇", "物業種類", "typo_lei_u7e87"),
            ("此顃安排", "此類安排", "typo_lei_u9843"),
            ("丁顟地盤", "丁類地盤", "typo_lei_u985f"),
            ("下一個公曆月白前一日", "下一個公曆月的前一日", "typo_bai_qian_yi_ri"),
            ("只通用於持有6個月", "只適用於持有6個月", "typo_zhi_tong_yong_yu"),
            ("把把處所用作非法", "把處所用作非法", "typo_dup_ba_ba_chu_suo"),
            ("資料頻別及對象", "資料類別及對象", "typo_pin_to_lei"),
            ("申請按揭貨款", "申請按揭貸款", "typo_huo_kuan"),
            ("買賣跟主盤時", "買賣銀主盤時", "typo_gen_zhu_pan"),
            ("通知承按跟行", "通知承按銀行", "typo_cheng_an_gen_hang"),
            ("相關人\n土須負責任", "相關人\n士須負責任", ct.RULE_TYPO_XIANG_GUAN_REN_TU),
            ("登記登記期內", "登記期內", "typo_dup_deng_ji_qi"),
        ]
        for raw, expected, rule_name in cases:
            with self.subTest(rule_name=rule_name):
                cleaned, stats = ct.clean_rows([make_row(test_content=raw)])
                self.assertEqual(cleaned[0]["test_content"], expected)
                self.assertEqual(stats.rule_hits[rule_name], 1)

    def test_yong_jin_skips_legitimate_compounds(self) -> None:
        text = "專用金、備用金及信用金不可挪用金。"
        cleaned, stats = ct.clean_rows([make_row(test_content=text)])
        self.assertEqual(cleaned[0]["test_content"], text)
        self.assertEqual(stats.rule_hits["typo_yong_jin"], 0)

    def test_all_simplified_drift_chars(self) -> None:
        raw = "商業大厦内带盗竊黄类装甚麽商舗"
        expected = "商業大廈內帶盜竊黃類裝甚麼商舖"
        cleaned, stats = ct.clean_rows([make_row(test_content=raw)])
        self.assertEqual(cleaned[0]["test_content"], expected)
        for rule_name, _, _ in ct.SIMP_DRIFT_RULES:
            self.assertEqual(stats.rule_hits[rule_name], 1)


class TestPunctuationAndLayout(unittest.TestCase):
    def test_dash_variants_and_yi_yi_rule_tag(self) -> None:
        text = "甲—一乙；丙一—丁；戊――己；辛-—壬；癸—-子；丑--寅；（i）符合一一按通告執行。"
        cleaned, stats = ct.clean_rows([make_row(real_answer_description=text)])
        self.assertEqual(
            cleaned[0]["real_answer_description"],
            "甲——乙；丙——丁；戊——己；辛——壬；癸——子；丑——寅；（i）符合——按通告執行。",
        )
        self.assertEqual(stats.rule_hits[ct.RULE_DASH_MIXED_EM_YI], 1)
        self.assertEqual(stats.rule_hits[ct.RULE_DASH_MIXED_YI_EM], 1)
        self.assertEqual(stats.rule_hits[ct.RULE_DASH_HORIZONTAL_BAR], 1)
        self.assertEqual(stats.rule_hits[ct.RULE_DASH_MIXED_HYPHEN_EM], 1)
        self.assertEqual(stats.rule_hits[ct.RULE_DASH_MIXED_EM_HYPHEN], 1)
        self.assertEqual(stats.rule_hits[ct.RULE_DASH_DOUBLE_HYPHEN], 1)
        self.assertEqual(stats.rule_hits[ct.RULE_DASH_YI_YI], 1)
        yi_yi_diffs = [d for d in stats.diffs if d.rule_name == ct.RULE_DASH_YI_YI]
        self.assertEqual(len(yi_yi_diffs), 1)
        self.assertIn("符合一一按通告", yi_yi_diffs[0].old_snippet)
        self.assertIn("符合——按通告", yi_yi_diffs[0].new_snippet)

    def test_strip_ui_your_choice_only_on_answer_cols(self) -> None:
        row = make_row(
            test_content="題幹\n你的送擇",
            test_answer_a="只有（i）\n你旳送擇",
            test_answer_b="必然整份無效\n你送擇  ",
        )
        cleaned, stats = ct.clean_rows([row])
        self.assertEqual(cleaned[0]["test_content"], "題幹\n你的送擇")
        self.assertEqual(cleaned[0]["test_answer_a"], "只有（i）")
        self.assertEqual(cleaned[0]["test_answer_b"], "必然整份無效")
        self.assertEqual(stats.rule_hits["typo_de_u65f3"], 1)
        self.assertEqual(stats.rule_hits[ct.RULE_STRIP_CHOICE_LABEL], 2)

    def test_fix_ocr_division_sign_and_preserve_subtractions(self) -> None:
        div_row = make_row(
            real_answer_description="600,000-\n0.04=15,000,000；60萬元-0.05=1,200萬元；1-0.04=25；60萬元-0.06。",
        )
        cleaned_def, stats_def = ct.clean_rows([div_row], merge_newlines=False)
        self.assertEqual(
            cleaned_def[0]["real_answer_description"],
            "600,000÷\n0.04=15,000,000；60萬元÷0.05=1,200萬元；1÷0.04=25；60萬元÷0.06。",
        )
        self.assertEqual(stats_def.rule_hits[ct.RULE_FIX_DIVISION_SIGN], 4)
        self.assertEqual(len(stats_def.invariant_blocks), 0)

        cleaned_mg, stats_mg = ct.clean_rows([div_row], merge_newlines=True)
        self.assertEqual(
            cleaned_mg[0]["real_answer_description"],
            "600,000÷0.04=15,000,000；60萬元÷0.05=1,200萬元；1÷0.04=25；60萬元÷0.06。",
        )
        self.assertEqual(stats_mg.rule_hits[ct.RULE_FIX_DIVISION_SIGN], 4)
        self.assertEqual(len(stats_mg.invariant_blocks), 0)

        # Normal subtractions (Rows 508/771/772 patterns) must stay untouched.
        sub_text = (
            "100,000,000-70,000,000-15,000,000=15,000,000元；"
            "1億元-4,000萬元-1,000萬元=3,000萬元；"
            "1.2億元-8,500萬元=3,500萬元。"
        )
        cleaned_sub, stats_sub = ct.clean_rows([make_row(real_answer_description=sub_text)])
        self.assertEqual(cleaned_sub[0]["real_answer_description"], sub_text)
        self.assertEqual(stats_sub.rule_hits[ct.RULE_FIX_DIVISION_SIGN], 0)

    def test_v2_extra_49_rules_and_protected_contexts(self) -> None:
        # 頻 negative lookahead preserves 頻繁/頻道/頻率; protected 「「 and 可供佔用佔用許可證 untouched.
        keep_text = "頻繁進入、電視頻道、出現頻率；「「合法嵌套」」；可供佔用佔用許可證。"
        cleaned_keep, stats_keep = ct.clean_rows([make_row(test_content=keep_text)])
        self.assertEqual(cleaned_keep[0]["test_content"], keep_text)
        self.assertEqual(stats_keep.rule_hits["typo_pin_to_lei"], 0)
        self.assertEqual(stats_keep.rule_hits["typo_dup_deng_ji_qi"], 0)

        # Strip leading option labels E） / ） only on answer columns.
        opt_row = make_row(
            test_content="）題幹不應改動",
            test_answer_a="）只有（i）",
            test_answer_e="E）地產代理公司",
        )
        cleaned_opt, stats_opt = ct.clean_rows([opt_row])
        self.assertEqual(cleaned_opt[0]["test_content"], "）題幹不應改動")
        self.assertEqual(cleaned_opt[0]["test_answer_a"], "只有（i）")
        self.assertEqual(cleaned_opt[0]["test_answer_e"], "地產代理公司")
        self.assertEqual(stats_opt.rule_hits[ct.RULE_STRIP_OPTION_PREFIX], 2)

        # Exact punctuation repairs without touching legal nested （（...）） outside exact patterns.
        punct_text = "《條例》》；99-01CR）；〈簡樸房條例》；（第（（16）段）；正確。（（iv）"
        cleaned_p, stats_p = ct.clean_rows([make_row(real_answer_description=punct_text)])
        self.assertEqual(
            cleaned_p[0]["real_answer_description"],
            "《條例》；99-01（CR）；〈簡樸房條例〉；（第（16）段）；正確。（iv）",
        )
        self.assertEqual(stats_p.rule_hits["punct_dup_book_close"], 1)
        self.assertEqual(stats_p.rule_hits[ct.RULE_FIX_CR_OPEN_PAREN], 1)
        self.assertEqual(stats_p.rule_hits["punct_jianpu_book_bracket"], 1)
        self.assertEqual(stats_p.rule_hits["punct_dup_paren_sec16"], 1)
        self.assertEqual(stats_p.rule_hits["punct_dup_paren_iv"], 1)

        # 相關人\n土 merges cleanly to 相關人士 when --merge-newlines is enabled.
        ren_row = make_row(real_answer_description="相關人\n土須負責任")
        cleaned_ren, _ = ct.clean_rows([ren_row], merge_newlines=True)
        self.assertEqual(cleaned_ren[0]["real_answer_description"], "相關人士須負責任")

    def test_square_box_and_section_spacing(self) -> None:
        row = make_row(
            test_content="根據《地產代理條例》第 30 條及第  15  條規定。",
            test_answer_a="選項甲 □",
            test_answer_b="簽約時不作披露\n□",
        )
        cleaned, stats = ct.clean_rows([row])
        self.assertEqual(
            cleaned[0]["test_content"],
            "根據《地產代理條例》第30條及第15條規定。",
        )
        self.assertEqual(cleaned[0]["test_answer_a"], "選項甲")
        self.assertEqual(cleaned[0]["test_answer_b"], "簽約時不作披露")
        self.assertEqual(stats.rule_hits[ct.RULE_SECTION_SPACING], 2)
        self.assertEqual(stats.rule_hits[ct.RULE_REMOVE_BOX], 2)

    def test_whitelist_and_tab_table_preserved(self) -> None:
        whitelist_text = "劏房、寫字枱、鰂魚涌、深水埗、羣眾、衞生、屋邨、掛鈎、掛鉤、臨約、公契、送讓契"
        table_text = "參考資料\n欄目一\t欄目二\n（i） 分項一\n（ii） 分項二\n（iii） 分項三\n（iv） 分項四"
        row = make_row(
            test_content=whitelist_text,
            real_answer_description=table_text,
        )
        cleaned, _ = ct.clean_rows([row])
        self.assertEqual(cleaned[0]["test_content"], whitelist_text)
        self.assertEqual(cleaned[0]["real_answer_description"], table_text)

    def test_newlines_preserved_by_default_and_merged_selectively_when_enabled(self) -> None:
        text = (
            "參考資料\n"
            "通告13-05（CR）\n"
            "甲\t乙\n"
            "根據條例規定，代理人\n"
            "必須妥善保存紀錄。\n"
            "（i） 第一項\n"
            "說明文字\n"
            "（ii） 第二項\n"
            "123\n"
            "456"
        )
        row = make_row(test_content=text)

        cleaned_default, _ = ct.clean_rows([row], merge_newlines=False)
        self.assertEqual(cleaned_default[0]["test_content"], text)

        cleaned_merged, stats_merged = ct.clean_rows([row], merge_newlines=True)
        expected = (
            "參考資料\n"
            "通告13-05（CR）\n"
            "甲\t乙\n"
            "根據條例規定，代理人必須妥善保存紀錄。\n"
            "（i） 第一項\n"
            "說明文字\n"
            "（ii） 第二項\n"
            "123\n"
            "456"
        )
        self.assertEqual(cleaned_merged[0]["test_content"], expected)
        self.assertEqual(stats_merged.rule_hits[ct.RULE_MERGE_NEWLINES], 1)

    def test_merge_newlines_protects_ref_subtitle_option_bullets_and_math(self) -> None:
        text = (
            "參考資料\n"
            "通告13-05（CR）《保障個人資料》；第1原則\n"
            "根據通告規定，以下哪項\n"
            "敘述正確？\n"
            "A：甲選項\n"
            "B. 乙選項\n"
            "100,000,000-\n"
            "70,000,000=30,000,000"
        )
        cleaned, stats = ct.clean_rows([make_row(test_content=text)], merge_newlines=True)
        expected = (
            "參考資料\n"
            "通告13-05（CR）《保障個人資料》；第1原則\n"
            "根據通告規定，以下哪項敘述正確？\n"
            "A：甲選項\n"
            "B. 乙選項\n"
            "100,000,000-\n"
            "70,000,000=30,000,000"
        )
        self.assertEqual(cleaned[0]["test_content"], expected)
        self.assertEqual(stats.rule_hits[ct.RULE_MERGE_NEWLINES], 1)
        self.assertEqual(len(stats.invariant_blocks), 0)

        # Split whitelist term 公\n契 heals cleanly when merging newlines.
        split_wl = make_row(test_content="查閱大廈公\n契條款")
        cleaned_wl, stats_wl = ct.clean_rows([split_wl], merge_newlines=True)
        self.assertEqual(cleaned_wl[0]["test_content"], "查閱大廈公契條款")
        self.assertEqual(len(stats_wl.invariant_blocks), 0)


class TestFalsePositivesAndInvariants(unittest.TestCase):
    def test_false_positive_phrases_untouched(self) -> None:
        text = (
            "請一一列舉以下各項：同一一手住宅、按提名人關係、"
            "專業土地界線、引領訪客入場、收集目的的、特別是是否。"
        )
        cleaned, stats = ct.clean_rows([make_row(test_content=text)])
        self.assertEqual(cleaned[0]["test_content"], text)
        self.assertEqual(len(stats.diffs), 0)

    def test_numeric_invariant_blocks_mutating_rule(self) -> None:
        stats = ct.CleaningStats(total_rows=1)
        stats.ensure_rule_keys(["bad_num_rule"])
        orig = "印花稅率為 4.25%，成交日期 2026-01-15，編號 15-04。"
        result = ct._apply_pattern_rule(
            orig,
            row_num=1,
            field_name="test_content",
            rule_name="bad_num_rule",
            pattern=re.compile(r"4\.25%"),
            replacement_fn=lambda _m: "4.50%",
            stats=stats,
        )
        self.assertEqual(result, orig)
        self.assertEqual(stats.invariant_blocks_by_rule["bad_num_rule"], 1)
        self.assertEqual(stats.invariant_blocks_by_reason["numeric_invariant"], 1)
        self.assertEqual(len(stats.diffs), 0)

    def test_whitelist_and_protected_phrase_guards(self) -> None:
        stats = ct.CleaningStats(total_rows=1)
        orig = "劏房的按提名人關係\t甲\n（i）一"
        self.assertEqual(
            ct.check_field_invariants(orig, orig.replace("劏", "割"), "r1")[0],  # type: ignore[index]
            "whitelist_term",
        )
        self.assertEqual(
            ct.check_field_invariants(orig, orig.replace("按提名人關係", "按名義人關係"), "r2")[0],  # type: ignore[index]
            "protected_phrase",
        )
        self.assertEqual(
            ct.check_field_invariants(orig, orig.replace("\t", " "), "r3")[0],  # type: ignore[index]
            "tab_structure",
        )
        self.assertEqual(
            ct.check_field_invariants(orig, orig.replace("（i）", ""), "r4")[0],  # type: ignore[index]
            "roman_item_structure",
        )
        self.assertIsNone(ct.check_field_invariants(orig, orig, "r5"))
        self.assertEqual(stats.total_rows, 1)

    def test_preserved_columns_and_csv_roundtrip_and_row_count_guard(self) -> None:
        row = make_row(
            test_property_id="ID-999",
            test_content="商業大厦",
            real_answer="CD",
            answer_wrong="12",
            remark="raw-remark",
            create_time="2025-11-11 11:11:11",
            update_time="2025-12-12 12:12:12",
            isDelete="0",
            type="1",
        )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            inp = t / "in.csv"
            out = t / "out.csv"
            diff = t / "diff.csv"
            rep = t / "report.md"
            with inp.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ct.EXPECTED_COLUMNS))
                w.writeheader()
                w.writerow(row)

            # Strict expected_rows mismatch must fail loudly.
            with self.assertRaises(AssertionError):
                ct.clean_csv(inp, out, diff, rep, expected_rows=970)

            stats = ct.clean_csv(inp, out, diff, rep, expected_rows=1)
            self.assertEqual(stats.rule_hits["simp_drift_xia"], 1)

            with out.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames or ()), ct.EXPECTED_COLUMNS)
                out_rows = list(reader)
            self.assertEqual(len(out_rows), 1)
            self.assertEqual(out_rows[0]["test_content"], "商業大廈")
            for col in ct.PRESERVED_COLS:
                self.assertEqual(out_rows[0][col], row[col])

            with diff.open("r", encoding="utf-8-sig", newline="") as f:
                diff_rows = list(csv.DictReader(f))
            self.assertEqual(len(diff_rows), 1)
            self.assertEqual(diff_rows[0]["row_num"], "1")
            self.assertEqual(diff_rows[0]["field"], "test_content")
            self.assertEqual(diff_rows[0]["rule_name"], "simp_drift_xia")
            self.assertEqual(diff_rows[0]["old_snippet"], "商業大厦")
            self.assertEqual(diff_rows[0]["new_snippet"], "商業大廈")
            self.assertTrue(rep.exists())


if __name__ == "__main__":
    unittest.main()
