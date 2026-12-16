# 統計結果摘要

## 2. 資料概況與機器人過濾
- 總請求數：58,373,389；疑似機器人請求：38,955,325（66.7%）
- 人類 visitor（ip+ua）總數：4,239,989（visitor 層級分析使用 10% 雜湊抽樣，n=424,341）
- 排除不完整日：['2026-11-01']
- 時間範圍：2026-10-01 ~ 2026-10-31（31 天）

## 3. 描述性統計
- 每日 unique visit（人類）：平均 246,529、中位數 255,809、SD 77,680、IQR 116,000、偏態 0.22、CV 31.51%
- 每位人類 visitor 的請求數：中位數 1、P90 7、P99 29、P99.9 245；偏態 180.7（長尾）

## 4. 推論統計

### T1 平日 vs 週末每日 UV
- H0：兩者平均相同。平日 n=22 平均 250,334；週末 n=9 平均 237,229
- Shapiro-Wilk p=<0.001；Welch t=0.54, p=0.594；Mann-Whitney p=0.679；Cohen's d=0.17

### T1b/T2b 去趨勢後的週內效應
- 線性趨勢 5,583 UV/天，解釋每日 UV 變異的 42.7%
- 平日 vs 週末：Welch t=0.57, p=0.576；Mann-Whitney p=0.648；Cohen's d=0.21
- 七天比較：ANOVA F=0.31, p=0.925；Kruskal-Wallis p=0.970

### T2 一週七天 UV 差異
- ANOVA F=0.16, p=0.984；Kruskal-Wallis H=0.46, p=0.998
- 效果量 η²=0.04
- Tukey HSD 顯著配對（1=Mon..7=Sun）：無

### T3 四個時段的每小時請求量
- Kruskal-Wallis H=107.7, p=<0.001（n=744 個 date-hour）
  - afternoon(12-17) vs evening(18-23): Bonferroni p=0.005
  - afternoon(12-17) vs morning(6-11): Bonferroni p=1.000
  - afternoon(12-17) vs night(0-5): Bonferroni p=<0.001
  - evening(18-23) vs morning(6-11): Bonferroni p=<0.001
  - evening(18-23) vs night(0-5): Bonferroni p=<0.001
  - morning(6-11) vs night(0-5): Bonferroni p=<0.001

### T4 裝置類型 x 時段（請求數）
- χ²=141,511, df=3, p=<0.001；Cramér's V=0.085（樣本極大，應以效果量判讀）
- 手機佔比：afternoon(12-17) 7.0%, evening(18-23) 11.3%, morning(6-11) 10.3%, night(0-5) 5.2%

### T5 分布檢定
- 每小時請求量：平均 26,100、變異 92,077,041，變異/平均=3,528（遠大於 1 → 不符合 Poisson，需 Negative Binomial）
- 每位 visitor 請求數尾端（≥10）冪律指數 α̂=2.69（Hill MLE, n=29,034）；對 lognormal 的 K-S D=0.435

### T6 Bootstrap 95% CI（5000 次）
- 每日 UV 平均：[219,817, 273,578]；中位數：[213,795, 278,143]

### T7 相關
- 每小時請求數與 UV：log-log Pearson r=0.681；Spearman ρ=0.655（p=<0.001）

## 5. 迴歸與預測
- 模型：log(請求數+1) ~ 小時（24 類）+ 週末 + 趨勢；訓練 576 筆 / 測試最後 7 天
- R²=0.265（adj 0.232）；週末係數=0.002（p=0.915）；趨勢/天=0.0145
- Durbin-Watson=0.80（<2 表示殘差正自相關）；最大 VIF=1.9；測試集 MAPE=16.0%
- STL（period=24）：季節成分變異占比 19.4%；趨勢 28.9%
- ACF：lag24=0.32、lag168=0.17（日與週週期性）

## 6. 內容集中度（書卷）
- 排除非 1–66 的 book 參數（雜訊/掃描）：2,439,012 筆（50.7%）
- 書卷數 66（book id 1–66）；Gini=0.842；前 5 名（book id）佔 68.5%：[3, 4, 21, 10, 20]