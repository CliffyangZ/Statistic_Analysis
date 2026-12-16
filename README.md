# bible.fhl.net 2026/10 流量統計與探勘（應用統計 Final Report, Option 3）

資料：`bible_202610.parquet`（約 5,800 萬筆，不可外流，已 gitignore）。

## 執行
```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cd src
../.venv/bin/python 01_aggregate.py   # 串流彙總原始 log → data/agg/（8GB 記憶體可跑）
../.venv/bin/python 02_stats.py       # 描述/推論統計、迴歸、時間序列 → results/stats_summary.md + figures
../.venv/bin/python 03_mining.py      # 分群、區段共現、異常偵測 → results/mining_summary.md
```
報告大綱對應：2 前處理(01) / 3 描述 + 4 推論 + 5 迴歸時序(02) / 6 探勘(02 末段、03)。
`report/` 放最後撰寫的報告。
