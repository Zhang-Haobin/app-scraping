# 项目架构与每日自动采集路线

## 现有架构

当前有三条运行路径。试跑入口面向桌面校准、截图和同批 OCR 续跑。Type 1 正式入口支持实时采集、历史截图回放、离线 OCR 和分批 CSV 导出。Type 2 生产入口负责 424 题的采集、续跑和累计交付。正式运行依赖已登录的 macOS 桌面、目标窗口、屏幕录制和鼠标控制权限。现有识别引擎是本机 Apple Vision。 [运行说明](../README.md) · [Type 2 正式运行说明](type2-production.md)

正式命令以 `src.app_scraping` 模块或 `scripts/` 启动。试跑的截图、日志和 OCR 检查点分别进入 `data/captures/`、`data/logs/` 和 `data/trials/`。正式账本与交付清单保持原有路径，历史实验由回归测试直接从 `archive/analysis/` 读取。归档检查点若需续跑，先在工作目录生成可写副本。 [试跑续跑说明](../README.md#边采集边-ocr)

```mermaid
flowchart LR
    Trial["试跑入口"] --> TrialOCR["试跑截图与 OCR 检查点"]
    Type1["Type 1 统一入口"] --> Session["题目身份、动作与会话状态"]
    Type2["Type 2 生产脚本"] --> Session
    Session --> Desktop["桌面驱动和原始截图"]
    Desktop --> OCR["Apple Vision 与版面解析"]
    Desktop --> Cases["案例 PDF 页面与版本化缓存"]
    Session --> Ledger["SQLite 断点与产物清单"]
    OCR --> Ledger
    Cases --> Ledger
    Ledger --> Export["CSV 或累计 XLSX 交付"]
```

| 模块 | 职责与主要依赖 |
| --- | --- |
| `estate_scraper`、`practice_capture`、`practice_trial` | 加载坐标和试跑配置，通过 ScreenCaptureKit 获取窗口图像，通过 Quartz 或 PyAutoGUI 执行输入，使用视觉模板和题号识别确认页面状态。 [窗口采集](../src/app_scraping/estate_scraper.py) · [练习采集](../src/app_scraping/practice_capture.py) |
| `pipeline`、`unified_pipeline`、`unified_replay` | 试跑 OCR 使用 `run.json` 和逐题结果续跑。正式会话通过驱动接口执行已确认的动作，根据 SQLite 校验断点和顺序，回放驱动读取本地证据。 [试跑流水线](../src/app_scraping/pipeline.py) · [正式会话](../src/app_scraping/unified_pipeline.py) · [回放驱动](../src/app_scraping/unified_replay.py) |
| `unified_live`、`type1_async`、`type1_recovery` | Type 1 使用实时驱动和独立 OCR Worker。原图提交和 OCR 完成各有状态，延迟任务可由账本恢复，翻题仍由会话和实时驱动控制。 [实时驱动](../src/app_scraping/unified_live.py) · [异步 OCR](../src/app_scraping/type1_async.py) |
| `type2_production`、`type2_production_live`、`type2_live` | 生产会话在通用会话上使用专门的 Type 2 驱动，保留案例切换、PDF 返回原题、翻题、终题和延迟 OCR 的证据。 [生产入口](../src/app_scraping/type2_production.py) · [生产驱动](../src/app_scraping/type2_production_live.py) |
| `case_navigation`、`case_scroll`、`case_ocr`、`pipeline_cases` | 识别案例、滚动并验证页面，保存原图、裁图、页序和结构化 OCR。版本化缓存将题目关联到已核验的案例正文。 [案例导航](../src/app_scraping/case_navigation.py) · [案例缓存](../src/app_scraping/pipeline_cases.py) |
| `vision_ocr`、`ocr_layout`、`ocr_table`、`question_ocr`、`type2_question` | 调用本机 Vision，结合 OpenCV、Pillow 和布局规则生成结构化题目，保留识别来源与待复核标记。 [Vision 封装](../src/app_scraping/vision_ocr.py) · [Type 1 OCR](../src/app_scraping/question_ocr.py) · [Type 2 OCR](../src/app_scraping/type2_question.py) |
| `pipeline_state`、`atomic_files`、`type2_delivery`、`type2_excel` | 使用 SQLite WAL、动作记录、文件锁、内容哈希和原子发布。Type 2 累计交付先对账，再由本机 Node 构建工作簿并核查旁件。Type 1 原始 CSV 按批次导出，970 题校订版另有验收记录。 [持久化](../src/app_scraping/pipeline_state.py) · [Type 2 交付](../src/app_scraping/type2_delivery.py) · [导出实现](../src/app_scraping/type2_excel.py) |

## 影响每日运行的技术债务

| 现状 | 对无人值守运行的影响 |
| --- | --- |
| Type 2 生产入口固定题库、序列、运行 ID、424 题范围和交付路径。Type 1 的范围通过终端参数提供。 | 每日任务需要独立定义题库版本、授权范围、状态根和产物目标，并区分续跑与新任务。 [Type 2 生产入口](../src/app_scraping/type2_production.py) |
| 正式数据根和试跑各有锁。锁的范围取决于命令及其使用的目录。 | 同一桌面上来自不同数据根的任务需要共享一个桌面锁。调度器需要在操作前验证窗口、权限、屏幕会话和可用磁盘。 [正式会话锁](../src/app_scraping/unified_pipeline.py) · [试跑入口](../src/app_scraping/estate_scraper.py) |
| 生产流程会在题号、页面身份、案例或动作证据冲突时暂停。参考 PDF 的内容确认存在人工入口。 | 调度器需要可读的暂停原因、可恢复断点与人工核对状态。重试必须沿用原运行身份和范围。 [正式会话](../src/app_scraping/unified_pipeline.py) · [参考资料确认](../src/app_scraping/pipeline_cases.py) |
| 生产账本部分字段与历史 OCR 清单保存绝对路径。回归依赖被 Git 忽略的本地截图以及在 macOS 上可调用的 Vision。 | 在另一台主机复现时，需要按版本准备夹具并检查其哈希。路径兼容要能识别迁移后的同一批次。 [路径检查](../src/app_scraping/pipeline.py) · [本地图像回归](../tests/test_type2_layout_transitions.py) |
| Python 依赖未固定版本。工作簿生成默认查找本机 Codex 运行时，也支持注入 Node 和其包路径。 | 调度环境需要明确 Python、Vision OCR revision、Node 和工作簿依赖。环境检查应在持有桌面前完成。 [Python 依赖](../requirements.txt) · [工作簿运行时](../src/app_scraping/type2_excel.py) |
| Type 1 校订版来自验收步骤，Type 2 质量审计保留题目和页面的 OCR 复核项。 | 自动发布需要可复验的校订来源、准确的交付版本和待复核状态。每日结果应记录缺失及待 OCR 数量。 [Type 1 验收说明](../README.md#type-1-正式运行) · [Type 2 交付说明](type2-production.md) |

## 分阶段路线

| 阶段 | 工作与验收 |
| --- | --- |
| 1. 固定离线基线 | 固定运行环境和夹具清单，记录截图与 OCR 的版本和哈希。把识别、续跑、导出和中断后的重复执行在独立数据根内跑通。完成条件为同一输入重复回放得到同一题目集合，账本和交付引用均可验证。 |
| 2. 定义每日任务和恢复协议 | 为日程明确题库、版本、范围、运行 ID、资源限制和输出位置。由上游任务定义当天范围。调度层复用现有会话，统一报告完成、可重试暂停和人工核对三类结果。测试同一任务重复下发、执行中断和磁盘不足。 |
| 3. 接入单桌面调度 | 在 macOS 用户会话中用 `launchd` 的用户级 `LaunchAgent` 启动包装命令。先检查会话、权限、窗口和身份，再取得桌面锁。会话不具备条件时记录原因并退出。仅对暂态故障做有限重试，出现身份冲突时保留现场供核对。验收覆盖锁屏、权限变化、重复触发及中断后续跑。 |
| 4. 验证每日交付 | 将保存截图后的离线 OCR、审计和发布作为可独立复验的阶段，用独立数据根进行小范围试运行。完成条件为计划范围内的题目无缺失，待 OCR 与待核对状态清晰，重复发布复用已核验批次，正式账本及现有交付可以按原路径访问。 |

现有 970 题和 424 题批次可作为离线回归和交付核验的基线。每日采集的范围、触发条件和试运行安排属于下一阶段。
