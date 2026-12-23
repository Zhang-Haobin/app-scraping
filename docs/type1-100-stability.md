# Type 1 连续 100 题稳定性验收

批准后再执行以下命令。使用独立根目录，从获授权的普通练习题首起连续采集 100 题，在第 100 题作答并保存后停止。计划包含一次真实中断和同一断点续跑。全程使用 Type 1，之后独立完成 15 列导出。

## 准备

- 核对起点未作答，题号、总题数 1394 和题干同时可见。默认范围为 1–100。若获批的是其他连续区间，同时调整下列起止值。
- 20 题试跑的整目录约占 108 MiB。百题建议起始至少有 2 GiB 可用，并以 1024 MiB 作为实盘保留量。每个阶段记录根目录实际大小、剩余磁盘和诊断目录大小。
- 继续使用一个 OCR Worker，队列上限 20。这一轮的目标是稳定性，采集和 OCR 参数保持现有配置。

```zsh
cd /Users/tonyzhang/Downloads/app_scraping
TYPE1_ROOT="$PWD/data/trials/type1-stability-100/$(date -u +%Y%m%dT%H%M%SZ)"
TYPE1_RUN=type1-stability-100
TYPE1_FIRST=1
TYPE1_STOP=100
mkdir -p "$TYPE1_ROOT"
type1_args=(--data-root "$TYPE1_ROOT" --bank-id eaqe --edition stability-100
            --sequence-id standard-practice-1394 --mode type1 --reserve-mib 1024)
type1() { .venv/bin/python -m src.app_scraping.unified_pipeline "${type1_args[@]}" "$@"; }
TYPE1_DB="$TYPE1_ROOT/eaqe/stability-100/type1/state.sqlite3"
df -Pk "$TYPE1_ROOT"
```

## 实机采集及一次中断

用已授权的 Terminal 启动第一段。保留两个终端日志，便于区分正常退出和人为中断。

```zsh
/usr/bin/time -l .venv/bin/python -m src.app_scraping.unified_pipeline "${type1_args[@]}" live \
  --run-id "$TYPE1_RUN" --start-at "$TYPE1_FIRST" --stop-at "$TYPE1_STOP" \
  --async-ocr --ocr-queue-limit 20 \
  > "$TYPE1_ROOT/segment-1.json" 2> "$TYPE1_ROOT/segment-1.log"
```

1. 在另一 Terminal 用 `sqlite3 -readonly "$TYPE1_DB"` 查询 `questions`、`intents` 和 `runs`，或观察 App 题号。以下路径变量需使用第一段设置的值。在约第 40–60 题，从终端对运行中的进程发送一次 Ctrl+C。记录时间、当前题号、作答状态和最近已确认的作答、翻页记录。
2. 保留中断前已提交的 `capture/commit.json` 和 `result/commit.json` 的哈希和修改时间。用 `type1 drain-ocr > "$TYPE1_ROOT/drain-after-interrupt.json"` 补完已保存截图对应的 OCR，核对动作记录及前述已完成文件保持原样。
3. 查看原题或已确认的连续下一题。若当前停在解析位置，只向上滚至同一题的题首，以便重新确认题号及身份。若作答或翻页记录未确认，按程序诊断单独核验现场。恢复时沿用同一根目录、同一题库标识、同一运行 ID 和原范围，换用新的日志文件名：

```zsh
/usr/bin/time -l .venv/bin/python -m src.app_scraping.unified_pipeline "${type1_args[@]}" live \
  --run-id "$TYPE1_RUN" --start-at "$TYPE1_FIRST" --stop-at "$TYPE1_STOP" \
  --async-ocr --ocr-queue-limit 20 \
  > "$TYPE1_ROOT/segment-2.json" 2> "$TYPE1_ROOT/segment-2.log"
```

第二段成功后检查终态、队列和导出。重复导出的路径及哈希必须一致。

```zsh
type1 live --run-id "$TYPE1_RUN" --start-at "$TYPE1_FIRST" --stop-at "$TYPE1_STOP" \
  --async-ocr --ocr-queue-limit 20 > "$TYPE1_ROOT/stopped-check.json" &&
  type1 drain-ocr > "$TYPE1_ROOT/final-drain.json" &&
  type1 export > "$TYPE1_ROOT/export-paths.txt"
```

## 观测与验收

| 检查项 | 验收方法 |
| --- | --- |
| 题号及作答 | 对比 SQLite 题号与完整预期区间，确认 100 个不同 UID、100 条已确认作答、99 条顺序翻页。逐条核验翻页动作的源题号和确认的目标题号相差 1、总数仍为 1394，终题没有下一题动作。 |
| 长解析及滚动 | 完整核验所有三张或更多截图的题，以及至少 5 道双图题（若双图题不足 5 道则全部检查）。对照每道题的原始截图、解析结束位置、补图位移、重叠和最终结构化输出。记录滚动失败次数和异常现场。 |
| 断点 | 比对中断前后的动作表和既有文件哈希及修改时间，直至补齐原范围。终态复核应返回 `reused_completed_checkpoint: true`、`count: 0`，并且保持终题和作答状态。 |
| OCR 队列 | 记录两段 JSON 中可用的 `ocr_pipeline` 数据，以及中断点和采集期间定时采样的 SQLite 状态。将 `capture_saved`、`ocr_pending`、`ocr_complete` 合计作为调度中的未完成项，峰值应不超过 20。最终排空输出的 `ocr_seconds_by_question` 为空，且无待处理记录。 |
| 内存和磁盘 | 记录 `/usr/bin/time -l` 的 `maximum resident set size`，运行期间使用 `ps -o rss= -p <Python进程PID>` 每 10 秒抄录 RSS，同时采样 `du -sk "$TYPE1_ROOT"`、`df -Pk "$TYPE1_ROOT"`。比较前后各段的稳态增长和峰值。RSS 达到 2 GiB 或磁盘接近保留量时人工暂停核查；磁盘另有程序保留量检查。 |
| 文件和导出 | 核对 100 个截图包及 100 个结构化结果包的 SHA-256，核验 `exported` 中题目 UID 唯一及批次提交标记。UTF-8 CSV 与 JSON 应各有 100 题、15 列且逐字段一致。CP950 写入文件时同样核对读回结果，遇到不兼容字符时核查编码审计及 UTF-8 原文。再次导出应复用同一批次。 |
| 性能 | 按 `capture/originals/metadata.json` 文件修改时间统计相邻题的截图提交间隔。把跨中断间隔单独记录，稳态报告均值、P50、P95、最长间隔以及样本数。另报运行总耗时、OCR 排空和导出耗时，参照已验收的 1.483 秒间隔。 |

可用以下命令快速查阅待处理状态、各阶段数量及动作计数。最终还需按上表逐条核验。

```zsh
sqlite3 -readonly "$TYPE1_DB" <<'SQL'
SELECT state, COUNT(*) FROM questions GROUP BY state;
SELECT action, COUNT(*), COUNT(resolved) FROM intents GROUP BY action;
SELECT COUNT(*), COUNT(DISTINCT uid) FROM exported WHERE channel = 'type1-csv';
SELECT cursor FROM runs WHERE id = 'type1-stability-100';
SQL
```

第 100 题完成后保留日志、诊断和资源采样，等待人工验收。
