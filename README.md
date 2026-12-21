# 10分鐘地產截图与坐标校准

在 macOS 14 或更新版本的已登录桌面会话中运行。给启动 Python 的应用开启「屏幕与系统音频录制」和「辅助功能」。如果授权后检查仍失败，退出并重新打开该应用。

```bash
cd /Users/tonyzhang/Downloads/app_scraping
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

打开「10分鐘地產」的一道练习题，然后运行所需命令。截图用 ScreenCaptureKit 按窗口捕获。[Apple 单窗口截图文档](https://developer.apple.com/documentation/screencapturekit/sccontentfilter/init%28desktopindependentwindow%3A%29?changes=latest_minor)

```bash
.venv/bin/python estate_scraper.py doctor
.venv/bin/python estate_scraper.py coords
.venv/bin/python estate_scraper.py capture --group question-001
.venv/bin/python estate_scraper.py move-test
```

- `doctor` 显示权限、屏幕尺寸和窗口边界。
- `coords` 实时显示鼠标的屏幕绝对坐标和窗口内坐标。窗口移动或调整大小后重新运行。
- `capture` 保存整窗的原始 PNG。同一道题的每次手动截图可使用同一个 `--group`，生成的文件在 `captures/<分组>/` 下。
- `move-test` 将鼠标移到 `config.yaml` 里的测试坐标。按 Ctrl+C 停止，或将鼠标移到主屏幕任意角落触发移动测试的安全停止。

在 `config.yaml` 的 `capture.region` 填写 `[左, 上, 右, 下]` 可同时保存 `region.png`。把鼠标移到区域的两个角，用 `coords` 读取相对于窗口左上角的逻辑坐标。程序会按实际截图像素比例裁切，整窗 `window.png` 也会保留。

## 采集练习题

打开本次授权范围内的起始题。试跑期间保持窗口位置和大小。

```bash
.venv/bin/python estate_scraper.py collect --count 10
```

`--count` 接受任意正整数，默认采集 1 题。完成指定数量后结束。无法确认画面切换时，保留已采集的截图和最后一张调试图。

原图按采集序号保存在 `captures/trial-*/question-*/`。每个目录的 `metadata.json` 里可查看 OCR 读到的原始题号和总题数，读不到的值为 `null`。原始题号不连续、总题数变化或与 `--question` 提示不符时，程序会写入日志并继续采集。

点击选项后默认随机等待 100–300 毫秒，由 `collection.answer_wait_range_seconds` 配置。将它设为 `null` 可使用 `collection.answer_wait_seconds` 的固定 1 秒等待。初始等待结束后，每隔 100 毫秒复查作答结果，最长 3 秒。实际等待和重试次数写入运行日志。

脚本点击「下一題」后，比较两张稳定的题目顶部画面，确认题干或选项内容发生变化。解析补图通过灰框边缘和画面重叠判断，识别到灰框下方的空白后停止滚动。每题张数、用时和总用时写入 `logs/estate_scraper.log`。

补图默认使用 `legacy` 小步滚动，常用窗口下约 207 逻辑点。将 `collection.trial.scroll_mode` 设为 `adaptive` 可按有效内容区高度计算位移，单次最多 400 逻辑点，目标重叠 40%，最低 30%。`adaptive` 滚动过远时会保留可衔接的中间帧，必要时向上回滚并重新核对重叠。Quartz 位移为零时用 PyAutoGUI 重试。实际位移和每张补图的重叠率会写入日志。

## 识别已有截图

`vision_ocr.py` 对选中的采集序号逐张运行本机 Apple Vision。直接使用原图，按 `zh-Hant`、`en-US` 的优先顺序识别。运行时可以关闭练习 App。[Apple Vision 文字识别文档](https://developer.apple.com/documentation/vision/recognizing-text-in-images)

```bash
.venv/bin/python vision_ocr.py --captures captures/trial-20261221-151137-ddc5wj6y \
  --questions 1 7 23 36 51 54 60 78 89 100 --output analysis/ocr-run
```

`--output` 指定新的结果目录。`raw-text.txt` 按截图保存原始识别文字。`results.json` 还包含每条文字的置信度和坐标，以及逐图、逐题和整批识别耗时。`bbox_px` 的原点为原图左上角，`bbox_normalized` 的原点为左下角。

## 从已有截图导出题库格式

在本机 Terminal 中运行。`--questions` 选择采集序号。`--compare` 同时测量拼接 OCR 和逐图 OCR，并在 `metadata/` 中保留两组结果。

```bash
.venv/bin/python question_ocr.py --captures captures/trial-20261221-154832-3zrnrfnp \
  --questions 8 16 23 34 37 45 49 60 77 83 --compare --output analysis/ocr-run
```

输出目录包含汇总 `questions.json`、逐题 `questions/`、`raw-ocr.txt` 和逐题 `metadata/`。题库 JSON 和 CSV 使用 `大牌題庫.csv` 的 15 列。`questions.utf8.csv` 始终保留 Unicode 全文。所有字符可按 CP950 编码，或按 `--cp950-review` 核验转换后可编码时，同时生成 `questions.csv`。编码异常和转换位置见 `metadata.json`。缺少的可选项在 JSON 中为 `null`，CSV 对应单元格留空。

拼接根据采集 metadata 中的重叠率估计位移，并以原图验证。旧批次继续读取日志。结构提取失败时尝试备用路径，仍无法提取的题进入 `exceptions.json`。用 `ocr_review.py --help` 可以查看两种路径的复测命令。

## 边采集边 OCR

在本机 Terminal 打开练习题后运行。主线程继续采集，单个后台 Worker 识别已完整保存的题目。

```bash
.venv/bin/python estate_scraper.py collect --count 30 --with-ocr --ocr-output analysis/live-pipeline-30
```

采集仍写入 `captures/trial-*`，并在每题完整保存后提交 `metadata.json`。流水线目录的 `items/` 保存逐题结果，`latest.json` 指向最新汇总，`metrics/` 记录每次运行的耗时、题号 Vision、全文 OCR、进程 CPU、峰值内存、可用空间和队列深度。默认保留 512 MiB 磁盘余量，进程峰值内存达到 2 GiB 时停止提交新题。实机阈值可通过配置的 `pipeline.min_free_mib` 和 `pipeline.max_rss_mib` 调整。

中断后，可在 Terminal 用原流水线目录和对应截图批次续跑 OCR。已经提交的题目结果直接进入汇总，重复的任务会被跳过。

```bash
.venv/bin/python pipeline.py --captures "captures/原批次目录名" --output analysis/live-pipeline-30
```

这是离线 OCR 续跑。若还需采集，先在 App 手动确认起点，再运行新的 `collect` 批次。独立采集使用原命令 `.venv/bin/python estate_scraper.py collect --count 30`，完成后可运行 `question_ocr.py`。正式汇总一直生成 UTF-8 CSV；在所有字符可编码、或已用 `--cp950-review` 核验转换时，同时生成 CP950 CSV。

## 单独验证滚动

打开一道已作答且解析超出一屏的题，停在题目顶部。先运行 PyAutoGUI 滚轮测试。

```bash
.venv/bin/python estate_scraper.py scroll-test
```

终端会显示鼠标在内容区中央的实测位置，以及 `captures/scroll-test-*/` 下 `before.png` 和 `after.png` 的路径。对照同一行文字在两张原图中的位置确认位移。若滚轮测试无位移，用同一命令加 `--method quartz` 测原生像素滚轮，再按需用 `--method drag` 测向上拖动。每次将题目回到顶部再运行。
