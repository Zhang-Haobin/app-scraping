# Type 1 OCR 校订离线迁移

首轮基准为 970 道题、15 列的历史正式终审版本。冻结的输入是已过参考表复核的 `pre_reviewed_snapshot`。规则 v2 启用合并换行，之后回放全量 Qwen 的历史裁决，再应用 33 条终审补丁。最终 CSV 保留原验收件的 UTF-8 BOM、CRLF、列序和内容。已知误改保留在此版本中，作为后续修订的回归基准。

## 运行

从项目根目录运行。将 `OCR_CLEANER_EVIDENCE` 指向原工具的只读备份目录，其中应有 `archive/` 和 `final/`。同一运行 ID 可以逐段执行，也可用 `--stage all`。重复运行会验证并复用已有阶段。

```sh
.venv/bin/python -B -m src.app_scraping.correction.cli inspect-source --type type1
.venv/bin/python -B -m src.app_scraping.correction.cli inspect-source --type type2

.venv/bin/python -B -m src.app_scraping.correction.cli run --type type1 \
  --evidence-dir "$OCR_CLEANER_EVIDENCE" --run-id historical-v2-merged-final --stage all
.venv/bin/python -B -m src.app_scraping.correction.cli export --type type1 \
  --run-id historical-v2-merged-final
```

工作状态在 `data/corrections/<run-id>/`。每个阶段含 CSV、历史格式 diff、逐 UID 裁决 `decisions.jsonl`、带完整原文和修订文字的 `changes.jsonl`、统计和哈希清单。`source/` 中的 UID 映射保留题序、原始 OCR 与截图路径及哈希。导出只接受完整且校验通过的阶段链，发布到 `delivery/Type1/corrected/<run-id>/`。选用 `--xlsx` 时使用现有本机 Node 工作簿运行时，并逐格读回。发布目录与发布选项一同封存，若需另一种输出组合，使用另一运行 ID。

离线回放使用现有 Python 环境及标准库。`qwen.py` 只处理已注入的响应、JSON 和校验重试，CLI 没有在线请求路径。`.env.example` 记录未来授权在线工作的变量名，当前命令不读取凭据。测试可以用注入的响应模拟 403 停止、断点和失败重试。

## 文件迁移与写入边界

| 原文件 | 新位置与职责 |
| --- | --- |
| `clean_type1.py` | `correction/type1_rules.py` 保留字段、顺序和报告。公共规则执行和结构校验拆到 `rules.py`、`validation.py`。 |
| `proofread_qwen.py` | `qwen.py` 保留解析、强度和注入式重试，`type1_profile.py` 保留模型和提示词，`type1_qwen.py` 保留 Type 1 规则及原测试需要的模拟驱动。 |
| `post_patch_type1.py` | `type1_patches.py` 保留 33 条补丁和终审校验。经核验的历史行号只用于一次绑定，随后按 UID、字段、修改前后哈希和唯一原片段应用。 |
| 两份原测试 | `tests/test_correction_type1_rules.py` 和 `tests/test_correction_type1_qwen.py`，包含原有的临时文件用例。 |
| 历史产物和报告 | 原地读取。已接纳的主链文件哈希固定在 `correction/baseline.py`。 |

`source_ledger.py` 在现有生产锁上取得共享锁，检查 WAL 和 SQLite 完整性，以 `mode=ro&immutable=1` 读取已封存的正式账本，并在退出前重新核验账本哈希。它独立于采集的可写 `Ledger`。`type1_source.py` 将账本的 970 个 UID、逐 UID 原始 OCR、导出批次、原始 CSV 及冻结校订 CSV 逐行核对。冻结输入和参考表验收报告各有已知哈希，仅允许验收记录对应的 11 道题的题干与原始 OCR 存在差异。

`engine.py` 执行冻结规则和历史回放。`store.py` 使用既有打包校验和原子发布写入独立阶段，每个阶段校验前一阶段的清单哈希和当前输入。完整阶段可复用，输入不符、补丁冲突或工件改动会停止。`exports.py` 只消费完整运行，并对新的版本目录做独立发布。写入路径检查拒绝正式账本、原 OCR、既有 reviewed 交付、别名越界和硬链接覆盖。

## 证据覆盖与冻结风险

| 项目 | 结果 |
| --- | --- |
| 主链规则 v2，合并换行 | 970 题 CSV 和 6,989 条规则 diff 均可逐字节复现。 |
| 全量 Qwen | 970 行均记录完成。有 76 条裁决，其中 69 条采纳、6 条拒绝、1 条无改动。应用记录后输出与历史 Qwen CSV 逐字节一致。现有记录缺少原始请求和响应、批次边界、尝试序列及逐批 token，因此只复现留存的补丁裁决及结果。 |
| 终审及最终交付 | 33 条补丁、26 道题，diff 和最终 CSV 逐字节一致。历史补丁表未逐条附图或审批 ID，保留此来源局限。 |
| 20 题试跑 | 原输入快照缺失。从现存合并版重建时，第 774、811、913 题解析有差异。 |
| 旧保留换行版本 | 历史 diff 有 349 条，现存源码以关闭合并运行有 403 条，50 个单元格不同。旧源码快照缺失。 |

已知风险保留在冻结版本中。用样例可复现 `頻密 → 類密`，冻结输入中未找到该词，宽泛的 `頻` 规则在合并基准有 26 次命中。`貨款 → 貸款`、`用金 → 佣金` 和百分比尾标等规则依赖局部规则或选项统计，需在后续以截图核对语义。终审中的 6 条模型误改回退和 9 条历史护栏例外按原记录重放。通过结构校验的复现件仍继承这些历史风险。

## 下一轮 Type 2 边界

当前 `inspect-source --type type2` 核验 424 个 UID、31 个案例版本、121 个 PDF 页面、三张工作表及其交付清单。只读数据契约将题干、选项键及解析关联到题目 UID 和截图，案例页则用案例 UID、采集版本、OCR 版本及页码关联到截图、块、表格和阅读顺序。Type 2 校订和现有 `type2_excel.py` 的运行行为留在现有版本。

下一轮先准备少量具有人工原图标注的题目、普通案例页与跨页表格作为验收夹具。题目字段和案例单元格分别定位，案例单元格增加坐标及原文哈希，整表结构和页序保持受保护。待原图证据、局部修改和重复回放都可核验后，再考虑全量校订，并在独立版本目录生成 Excel 与案例文档。
