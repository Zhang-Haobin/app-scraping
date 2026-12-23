"""Frozen prompt and model metadata for the historical Type 1 run."""

import json
from typing import Dict, List, Sequence, Tuple

from .type1_rules import TEXT_COLS


MODEL_NAME = "qwen3.8-27b"

SYSTEM_PROMPT = """你是香港地產代理資格考試（EAQE）Type 1 繁體中文題庫的謹慎校對員。你的唯一任務是在**盡量少改動**的前提下，輸出局部替換補丁（JSON Patch）修復 OCR 錯誤。
只允許修復以下兩類問題：
1. 補回 OCR 明顯遺漏的「的」字（寧缺勿濫；不確定處、法例簡稱及固定專有名詞內不要強加「的」）。
2. 修正明顯的形近錯別字（如誤識為其他常用繁體字），以及明顯的殘缺括號或句尾多餘殘留引號（如 `”`）。
同時留意明顯的多餘重字（如「把把」）和句中殘留彎引號（`“`、`”`），但遇到疑似文字殘損無法確定原文時（如缺字亂碼）不要硬猜，留空跳過。
嚴格禁止：
- 禁止轉成簡體字或改用內地用語（保留香港繁體書面語如 `毋須`、`甚麼`、`釐定`、`按揭`、`物業`、`條例`）。
- 禁止改動以下港式與地產法律用字詞：`劏`、`枱`、`鰂`、`埗`、`羣`、`衞`、`邨`、`鈎`、`鉤`、`臨約`、`公契`、`送讓契`。
- 禁止改寫句式、語氣、法例解釋或答案含義。
- 禁止修改任何數字、百分比、金額、日期、年份、通告編號、表格編號或法例條號。
- 禁止增刪 `\\t` 製表符、破壞表格結構或改動羅馬數字分項（`（i）`–`（v）`）。
輸出格式：必須為合法 JSON 對象 `{"patches": [{"row_id": 題號整數, "field": "欄位名", "old": "原文短片段", "new": "修正後短片段"}]}`。
每條 `old` 建議帶前後 3–6 個字上下文，確保在該欄位內唯一出現；無須修改的題目不要輸出任何補丁（無問題時返回 `{"patches": []}`）。"""

def build_user_prompt(batch_items: Sequence[Tuple[int, Dict[str, str]]]) -> str:
    payload = []
    for row_num, row in batch_items:
        fields = {
            col: row.get(col, "")
            for col in TEXT_COLS
            if row.get(col, "")
        }
        payload.append({"row_id": row_num, "fields": fields})
    return (
        "請校對以下香港地產代理資格考試 Type 1 題目，僅輸出 JSON Patch 補丁對象"
        "（無須修改時返回 {\"patches\": []}）：\n"
        + json.dumps(payload, ensure_ascii=False)
    )
