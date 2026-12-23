# 10分鐘地產截图与坐标校准

## 项目目录

| 位置 | 用途 |
| --- | --- |
| 根目录 | `README.md`、`config.yaml` 和 `requirements.txt`。从这里以 `python -m src.app_scraping.<模块>` 调用 Python 命令。 |
| `src/app_scraping/` | 采集、OCR、Type 1 / Type 2 流水线与导出的正式实现。Python 代码通过 `src.app_scraping` 导入。 |
| `src/app_scraping/practice_templates/` | 练习页面的视觉匹配模板。 |
| `scripts/`、`tests/`、`docs/` | 正式续跑和导出脚本、离线回归和运行文档。 |
| `resources/大牌題庫.csv` | 现有 15 列导出模板。 |
| `data/` | 正式账本和数据留在原有路径。手动和试跑截图在 `captures/`，运行日志在 `logs/`，新试跑 OCR 状态在 `trials/`。 |
| `delivery/` | 正式交付。Type 1 的校订 CSV 位于 `Type1/Type1-970-reviewed.utf8.csv`，Type 2 的工作簿和旁件位于 `Type2/`。 |
| `archive/` | 历史实验、历史脚本、回归夹具和验收原件。历史交付位于 `old_exports/outputs/`，原始 Excel 位于 `source_materials/`。 |

本地数据、交付、归档及模板由 `.gitignore` 排除。从其他检出目录运行时，需要提供相应模板和离线测试夹具。项目结构及每日自动采集路线见 [架构与自动化报告](docs/architecture-and-automation.md)。

从项目根目录运行离线回归和帮助命令。测试使用临时账本和已保存的图像，部分用例调用本机 Apple Vision。三个 Type 2 shell 脚本会按自身位置找到项目根目录。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m src.app_scraping.unified_pipeline --help
.venv/bin/python -B -m src.app_scraping.type2_production --help
```

根目录的 Python 启动文件已收拢为同名模块。旧命令 `python 模块.py` 改用 `python -m src.app_scraping.模块`，参数沿用原命令。历史 OCR 基线可用 `.venv/bin/python -m src.app_scraping.archive_runner archive/analysis/ocr-optimization-round1/baseline/question_ocr.py --help` 查看。历史源码及当时生成的路径记录保存在 `archive/analysis/`。

旧试跑资料按原批次保存。历史 OCR 读取 `data/logs/estate_scraper.log` 中按批次记录的重叠率。日志快照位于 `archive/logs/estate_scraper-before-layout.log`。

在 macOS 14 或更新版本的已登录桌面会话中运行。给启动 Python 的应用开启「屏幕与系统音频录制」和「辅助功能」。如果授权后检查仍失败，退出并重新打开该应用。

```bash
cd /Users/tonyzhang/Downloads/app_scraping
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

打开「10分鐘地產」的一道练习题，然后运行所需命令。截图用 ScreenCaptureKit 按窗口捕获。[Apple 单窗口截图文档](https://developer.apple.com/documentation/screencapturekit/sccontentfilter/init%28desktopindependentwindow%3A%29?changes=latest_minor)

```bash
.venv/bin/python -m src.app_scraping.estate_scraper doctor
.venv/bin/python -m src.app_scraping.estate_scraper coords
.venv/bin/python -m src.app_scraping.estate_scraper capture --group question-001
.venv/bin/python -m src.app_scraping.estate_scraper move-test
```

- `doctor` 显示权限、屏幕尺寸和窗口边界。
- `coords` 实时显示鼠标的屏幕绝对坐标和窗口内坐标。窗口移动或调整大小后重新运行。
- `capture` 保存整窗的原始 PNG。同一道题的每次手动截图可使用同一个 `--group`，生成的文件在 `data/captures/<分组>/` 下。
- `move-test` 将鼠标移到 `config.yaml` 里的测试坐标。按 Ctrl+C 停止，或将鼠标移到主屏幕任意角落触发移动测试的安全停止。

在 `config.yaml` 的 `capture.region` 填写 `[左, 上, 右, 下]` 可同时保存 `region.png`。把鼠标移到区域的两个角，用 `coords` 读取相对于窗口左上角的逻辑坐标。程序会按实际截图像素比例裁切，整窗 `window.png` 也会保留。

## Type 1 正式运行

已完成的 970 题使用 `data/production/eaqe/production/type1/`，运行 ID 为 `type1-production-970`，序列为 `standard-practice-970`。正式交付为 `delivery/Type1/Type1-970-reviewed.utf8.csv`，其哈希和第 960–970 题的参考表复核记录位于 `archive/analysis/type1-production-970-final/verification.json`。源 OCR 导出及编码审计在正式账本的 `exports/` 下。如需恢复此特定批次，原续跑命令已迁至 `./scripts/resume_type1.sh`。

历史终审版的离线复现位于 `delivery/Type1/corrected/historical-v2-merged-final/Type1-970-final.utf8.csv`。该版本保留历史验收中的已知文字风险。规则、Qwen 历史补丁和终审补丁的回放检查点位于独立的 `data/corrections/`。 [OCR 校订迁移与离线回放](docs/ocr-correction-migration.md)

在已授权的 Terminal 中运行。先将 App 停在本次获授权起始题的题首，确认题号、总题数与题干可见。以下以普通练习第 1–20 题为例，使用前按本次授权范围填写绝对起止题号。每次新任务使用新的 `TYPE1_RUN`，续跑沿用同一个值。题库、版本和练习序列相同的任务沿用同一组标识。

```zsh
cd /Users/tonyzhang/Downloads/app_scraping
TYPE1_FIRST=1
TYPE1_STOP=20
TYPE1_RUN=type1-001-020
type1_args=(--data-root "$PWD/data" --bank-id eaqe --edition prod
            --sequence-id standard-practice-1394 --mode type1)
type1() { .venv/bin/python -m src.app_scraping.unified_pipeline "${type1_args[@]}" "$@"; }

type1 live --run-id "$TYPE1_RUN" --start-at "$TYPE1_FIRST" --stop-at "$TYPE1_STOP" \
  --async-ocr --ocr-queue-limit 20 && type1 export
```

`--async-ocr` 启用单个后台 OCR Worker。截图完整提交后可翻题，待处理状态由 SQLite 保存。默认队列容量为 20，包含正在识别的题目。默认磁盘保留量为 512 MiB，可在 `live` 或 `export` 前通过全局参数 `--reserve-mib` 调整。题号、作答状态、翻页和截图完整性检查仍由主线程执行。

### 中断与同步备选

- **继续采集**。保留数据根、题库标识、`--run-id` 和原起止参数。核对实际题号，保持当前题的作答状态。若停在解析底部，只向上滚回同一题的题首。若程序报告上一动作未确认，保留现场供核验。非终态恢复仍以实时题号、题干和作答证据为准。
- **只处理已保存截图**。运行 `type1 drain-ocr` 可补完待处理的 OCR，随后运行 `type1 export`。两个命令均可离线执行。
- **已完成的断点**。用同一命令检查已停在目标题的断点时，程序校验已持久化的终题身份、作答记录和产物哈希。若仅剩 OCR，异步命令会先排空队列。返回 `reused_completed_checkpoint: true` 和 `count: 0` 表示本次未新增采集。累计题数以 SQLite 和导出记录为准。
- **同步备选**。如从异步模式切换，先运行 `type1 drain-ocr` 处理已有任务，再沿用原范围和断点运行下列命令。同步模式在每题完成 OCR 和结构校验后翻题。

```zsh
type1 live --run-id "$TYPE1_RUN" --start-at "$TYPE1_FIRST" --stop-at "$TYPE1_STOP" \
  && type1 export
```

正式数据在 `data/<bank-id>/<edition>/type1/`。SQLite 记录断点和动作，`questions/` 保留截图与逐题结果，`exports/` 里的每批导出含原有 15 列 `questions.utf8.csv`。编码核验通过时同时生成 CP950 `questions.csv`。按题目 UID 记录导出批次，重复运行导出会复用已有批次。Type 2 继续独立使用 `--mode type2`，按原流程生成独立 `Type2.xlsx`。

下一轮实机验收使用独立目录，见 [Type 1 百题稳定性测试方案](docs/type1-100-stability.md)。

## Type 2 正式运行

在 App 打开 Type 2 案例练习，停在未作答的 **1/424** 题首。用已授权的 Terminal 执行第一条采集命令。暂停或中断后使用续跑命令。第 424 题保存后运行导出命令。

```bash
cd /Users/tonyzhang/Downloads/app_scraping
./scripts/run_type2.sh
# 中断后
./scripts/resume_type2.sh
# 采集结束后
./scripts/export_type2.sh
```

正式账本、截图和日志在 `data/production/eaqe/production/type2/`。现有 `delivery/Type2/` 包含 424 道题、31 个案例和 121 个 PDF 页面的截图、OCR 与审计旁件。交付目录的文件集合须与 `commit.json` 一致。整理时发现的 Finder 元数据按原有层级保存在 `archive/old_exports/Type2-finder-metadata/`。恢复方式、耗时及暂停条件见 [Type 2 正式运行说明](docs/type2-production.md)。

## 采集练习题

打开本次授权范围内的起始题。试跑期间保持窗口位置和大小。

```bash
.venv/bin/python -m src.app_scraping.estate_scraper collect --count 10
```

`--count` 接受任意正整数，默认采集 1 题。完成指定数量后结束。无法确认画面切换时，保留已采集的截图和最后一张调试图。

原图按采集序号保存在 `data/captures/trial-*/question-*/`。每个目录的 `metadata.json` 里可查看 OCR 读到的原始题号和总题数，读不到的值为 `null`。原始题号不连续、总题数变化或与 `--question` 提示不符时，程序会写入日志并继续采集。

点击选项后默认随机等待 100–300 毫秒，由 `collection.answer_wait_range_seconds` 配置。将它设为 `null` 可使用 `collection.answer_wait_seconds` 的固定 1 秒等待。初始等待结束后，每隔 100 毫秒复查作答结果，最长 3 秒。实际等待和重试次数写入运行日志。

脚本点击「下一題」后，比较两张稳定的题目顶部画面，确认题干或选项内容发生变化。解析补图通过灰框边缘和画面重叠判断，识别到灰框下方的空白后停止滚动。每题张数、用时和总用时写入 `data/logs/estate_scraper.log`。

补图默认使用 `legacy` 小步滚动，常用窗口下约 207 逻辑点。将 `collection.trial.scroll_mode` 设为 `adaptive` 可按有效内容区高度计算位移，单次最多 400 逻辑点，目标重叠 40%，最低 30%。`adaptive` 滚动过远时会保留可衔接的中间帧，必要时向上回滚并重新核对重叠。Quartz 位移为零时用 PyAutoGUI 重试。实际位移和每张补图的重叠率会写入日志。

## 识别已有截图

`vision_ocr` 对选中的采集序号逐张运行本机 Apple Vision。直接使用原图，按 `zh-Hant`、`en-US` 的优先顺序识别。运行时可以关闭练习 App。[Apple Vision 文字识别文档](https://developer.apple.com/documentation/vision/recognizing-text-in-images)

```bash
.venv/bin/python -m src.app_scraping.vision_ocr --captures archive/captures/trial-archive/trial-20261221-220817-pke550ug \
  --questions 1 7 23 36 51 54 60 78 89 100 --output data/trials/ocr-run
```

`--output` 指定新的结果目录。`raw-text.txt` 按截图保存原始识别文字。`results.json` 还包含每条文字的置信度和坐标，以及逐图、逐题和整批识别耗时。`bbox_px` 的原点为原图左上角，`bbox_normalized` 的原点为左下角。

## 从已有截图导出题库格式

在本机 Terminal 中运行。`--questions` 选择采集序号。`--compare` 同时测量拼接 OCR 和逐图 OCR，并在 `metadata/` 中保留两组结果。

```bash
.venv/bin/python -m src.app_scraping.question_ocr --captures archive/captures/trial-archive/trial-20261222-094255-8hwu8is3 \
  --questions 8 16 23 34 37 45 49 60 77 83 --compare --output data/trials/ocr-run-compare
```

输出目录包含汇总 `questions.json`、逐题 `questions/`、`raw-ocr.txt` 和逐题 `metadata/`。题库 JSON 和 CSV 使用 `resources/大牌題庫.csv` 的 15 列。`questions.utf8.csv` 始终保留 Unicode 全文。所有字符可按 CP950 编码，或按 `--cp950-review` 核验转换后可编码时，同时生成 `questions.csv`。编码异常和转换位置见 `metadata.json`。缺少的可选项在 JSON 中为 `null`，CSV 对应单元格留空。

拼接根据采集 metadata 中的重叠率估计位移，并以原图验证。旧批次继续读取日志。结构提取失败时尝试备用路径，仍无法提取的题进入 `exceptions.json`。用 `.venv/bin/python -m src.app_scraping.ocr_review --help` 查看复测命令。

## 边采集边 OCR

在本机 Terminal 打开练习题后运行。主线程继续采集，单个后台 Worker 识别已完整保存的题目。

```bash
.venv/bin/python -m src.app_scraping.estate_scraper collect --count 30 --with-ocr --ocr-output data/trials/live-pipeline-30
```

采集写入 `data/captures/trial-*`，并在每题完整保存后提交 `metadata.json`。流水线目录的 `items/` 保存逐题结果，`latest.json` 指向最新汇总，`metrics/` 记录每次运行的耗时、题号 Vision、全文 OCR、进程 CPU、峰值内存、可用空间和队列深度。默认保留 512 MiB 磁盘余量，进程峰值内存达到 2 GiB 时停止提交新题。实机阈值可通过配置的 `pipeline.min_free_mib` 和 `pipeline.max_rss_mib` 调整。

中断后，可在 Terminal 用原流水线目录和对应截图批次续跑 OCR。已经提交的题目结果直接进入汇总，重复的任务会被跳过。

```bash
.venv/bin/python -m src.app_scraping.pipeline --captures "data/captures/原批次目录名" --output data/trials/live-pipeline-30
```

已归档的试跑可先将检查点复制到新的工作目录，再运行离线续跑。`prepare_archived_trial.py` 根据原清单找到对应归档截图，只调整工作副本的截图路径。原有结果和导出仍可在归档批次中查阅。

```bash
trial_capture=$(.venv/bin/python scripts/prepare_archived_trial.py archive/analysis/live-pipeline-30 \
  --output data/trials/resumed-pipeline-30) &&
  .venv/bin/python -m src.app_scraping.pipeline --captures "$trial_capture" --output data/trials/resumed-pipeline-30
```

若还需采集，先在 App 手动确认起点，再运行新的 `collect` 批次。正式汇总一直生成 UTF-8 CSV。所有字符可编码或已用 `--cp950-review` 核验转换时，同时生成 CP950 CSV。

## 单独验证滚动

打开一道已作答且解析超出一屏的题，停在题目顶部。先运行 PyAutoGUI 滚轮测试。

```bash
.venv/bin/python -m src.app_scraping.estate_scraper scroll-test
```

终端会显示鼠标在内容区中央的实测位置，以及 `data/captures/scroll-test-*/` 下 `before.png` 和 `after.png` 的路径。对照同一行文字在两张原图中的位置确认位移。若滚轮测试无位移，用同一命令加 `--method quartz` 测原生像素滚轮，再按需用 `--method drag` 测向上拖动。每次将题目回到顶部再运行。
