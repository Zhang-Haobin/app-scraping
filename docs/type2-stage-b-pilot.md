# Type 2 阶段 B 六页 PDF 实机 A/B 方案

获批后再运行。用同一案例、同一道 Type 2 小题，优先选择已有六页基线的 Case 1。A、B 分别使用空缓存，保留各自的整窗证据、原图和日志。两组从同一题首及相同作答状态开始，保持屏幕倍率、窗口尺寸、PDF 缩放和配置一致。打开 PDF 后的初始位置以各组的 `pdf_entered.png` 核对，主对照要求首次打开均停在第一页附近。若初始位置不同，分别报告首页定位成本，并另行取得相同起点的样本。

本项验收已完成。首页 A 组直接复用 23:39:33 的成功运行，记录为 6/6 页、40.190 秒。以后需要原策略首页基线时先核对这次证据。[原始 A 组](../archive/analysis/type2-performance/stage-b-live-case1-01/home-original-02/audit.json) · [A/B 实机报告](../archive/analysis/type2-performance/stage-b-live-case1-02/report.md)

日常运行可直接使用 `.venv/bin/python -m src.app_scraping.case_navigation --fast-case-scroll`。省略 `--cache` 时复用项目内默认缓存，证据单独按运行记录保存。需要空缓存时加 `--fresh-cache`。用 `--evidence` 指定的是证据父目录，程序每次在其下分配新的 UTC 时间戳子目录。启动日志会输出实际缓存和证据目录。

## 已授权 Terminal 命令

```zsh
cd /Users/tonyzhang/Downloads/app_scraping
CASE_BENCH_ROOT="$PWD/data/trials/type2-performance/stage-b-live-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$CASE_BENCH_ROOT"
```

**A 组原策略**

```zsh
.venv/bin/python -m src.app_scraping.case_navigation \
  --cache "$CASE_BENCH_ROOT/original/cache" \
  --evidence "$CASE_BENCH_ROOT/original/evidence"
```

先核验 A 组已返回同一题，并从日志读取本次实际证据路径。然后为 B 组准备同一窗口和 PDF 初始位置。

**B 组有效视口策略**

```zsh
.venv/bin/python -m src.app_scraping.case_navigation --fast-case-scroll \
  --cache "$CASE_BENCH_ROOT/fast/cache" \
  --evidence "$CASE_BENCH_ROOT/fast/evidence"
```

两组若暂停，保留失败窗口、最后两帧、运行日志和缓存。先核验现场再决定是否恢复。已验收缓存保持原样。另用独立副本测试部分缓存回补，最长耗时样本可从末页起步，单独报告这组的反向定位时间。

## 计时和内容校验

- 取各组 `evidence/run.json` 的总耗时、打开、首页定位与身份核验、正向采集、退出及返回原题。逐帧截图、Vision 调用和返回身份核验耗时也在此处记录。
- 取各组 `cache/<case-key>/navigation/*/navigation.json` 的拖动次数、回拉次数、请求及实测位移、方向、重叠、稳定等待、截图次数、位移重试和逐页定位、裁切、校验、落盘耗时。稳定等待包含其中的采帧耗时。页定位时间包括自上一页提交到本页核验的所有工作，两者不能与分项重复累加。
- 比对两组 manifest 的身份、总页数、保存顺序、每页双语页脚和文件哈希。核对裁切框与整窗的实际纸边。优化组应处于有效阅读区。用原图比对正文、页脚和表格，可接受可解释的渲染平移与边缘差异。要求无漏页、无重复页、无越过末页的多余动作。
- 核对 `return_validation.json` 的退出、题号、身份、题干及作答状态。通过后在两个缓存上独立运行原案例 OCR，并记录其内部耗时。比较每页结构、表格与单元格、法律条款、关键数字及金额，发现差异按原图判读。不要把 OCR 耗时并入 PDF 导航加返回原题的主指标。

```zsh
# 用两份已验证 manifest 的 case_key 代入实际案例目录名。
CASE_KEY=case-1
A_CACHE="$CASE_BENCH_ROOT/original/cache/$CASE_KEY"
B_CACHE="$CASE_BENCH_ROOT/fast/cache/$CASE_KEY"
PYTHONPATH=. .venv/bin/python archive/analysis/case-reader-substep2/compare_pages.py \
  "$B_CACHE" --manual "$A_CACHE" > "$CASE_BENCH_ROOT/crop-comparison.json"
.venv/bin/python -m src.app_scraping.case_ocr --cache "$A_CACHE" --output "$CASE_BENCH_ROOT/original/ocr"
.venv/bin/python -m src.app_scraping.case_ocr --cache "$B_CACHE" --output "$CASE_BENCH_ROOT/fast/ocr"
```

历史基线为六页总耗时 40.246–43.875 秒，正向阶段 34.647 秒。主对照报告是否接近 25–30 秒，并核对收益是否来自实际拖动与回拉减少。安全暂停与内容完整性独立判定。
