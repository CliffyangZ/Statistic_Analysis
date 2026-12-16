"""階段 2：描述統計、推論統計、迴歸與時間序列。輸入為 data/agg/*.parquet，輸出 results/。"""
import warnings
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from common import AGG, RES, FIG

warnings.filterwarnings("ignore")
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3})
rng = np.random.default_rng(42)
OUT: list[str] = []


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def pval(p: float) -> str:
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def cohens_d(a, b) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png")
    plt.close()


def band(h: int) -> str:
    return "night(0-5)" if h < 6 else "morning(6-11)" if h < 12 else "afternoon(12-17)" if h < 18 else "evening(18-23)"


# ---------------------------------------------------------------- 載入
hourly = pl.read_parquet(AGG / "hourly.parquet").to_pandas()
daily = pl.read_parquet(AGG / "daily_uv.parquet").to_pandas()
visitor = pl.read_parquet(AGG / "visitor.parquet").to_pandas()
book = pl.read_parquet(AGG / "book.parquet").to_pandas()
req_dist = pl.read_parquet(AGG / "req_dist.parquet").to_pandas()  # 人類 visitor 請求數的完整分布
hourly["date"] = pd.to_datetime(hourly["date"])
daily["date"] = pd.to_datetime(daily["date"])
# 排除不完整的日子（請求量 < 中位數的 50%，例如月底溢出的殘缺日）
_dr = daily.groupby("date").requests.sum()
_ok = _dr[_dr >= 0.5 * _dr.median()].index
_dropped = sorted(set(_dr.index) - set(_ok))
daily, hourly = daily[daily.date.isin(_ok)], hourly[hourly.date.isin(_ok)]

# ================================================================ 2. 資料概況
say("# 統計結果摘要\n\n## 2. 資料概況與機器人過濾")
tot_req = daily.requests.sum()
bot_req = daily.loc[daily.is_bot, "requests"].sum()
say(f"- 總請求數：{tot_req:,}；疑似機器人請求：{bot_req:,}（{bot_req/tot_req:.1%}）")
say(f"- 人類 visitor（ip+ua）總數：{req_dist.n_visitors.sum():,}（visitor 層級分析使用 10% 雜湊抽樣，n={len(visitor):,}）")
say(f"- 排除不完整日：{[str(x.date()) for x in _dropped] or '無'}")
say(f"- 時間範圍：{daily.date.min().date()} ~ {daily.date.max().date()}（{daily.date.nunique()} 天）")

# ================================================================ 3. 描述統計
say("\n## 3. 描述性統計")
h = daily[~daily.is_bot].set_index("date").sort_index()
h["weekend"] = h.dow >= 6
h["t"] = np.arange(len(h))
d = h.uv.describe()
say(f"- 每日 unique visit（人類）：平均 {d['mean']:,.0f}、中位數 {d['50%']:,.0f}、SD {d['std']:,.0f}、"
    f"IQR {h.uv.quantile(.75)-h.uv.quantile(.25):,.0f}、偏態 {stats.skew(h.uv):.2f}、CV {d['std']/d['mean']:.2%}")

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(h.index, h.uv, marker="o", ms=3, label="human UV")
bots = daily[daily.is_bot].set_index("date").uv.sort_index()
ax.plot(bots.index, bots, marker="s", ms=3, label="bot UV", alpha=.7)
ax.set(title="Daily unique visits (ip + ua)", ylabel="UV"); ax.legend()
save("fig01_daily_uv")

hh = hourly[~hourly.is_bot].groupby(["date", "hour"], as_index=False).agg(requests=("requests", "sum"), uv=("uv", "sum"))
hh["dow"] = hh.date.dt.dayofweek
heat = hh.groupby(["dow", "hour"]).requests.mean().unstack()
plt.figure(figsize=(9, 3.6))
sns.heatmap(heat, cmap="YlOrRd", yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
plt.title("Mean hourly requests (human), weekday x hour"); save("fig02_heatmap")

hu = visitor[~visitor.is_bot]
q = hu.n_req.quantile([.5, .9, .99, .999])
say(f"- 每位人類 visitor 的請求數：中位數 {q[.5]:.0f}、P90 {q[.9]:.0f}、P99 {q[.99]:.0f}、P99.9 {q[.999]:.0f}；"
    f"偏態 {stats.skew(hu.n_req):.1f}（長尾）")
plt.figure(figsize=(5, 3.6))
plt.loglog(req_dist.n_req, req_dist.n_visitors, ".", ms=3); plt.xlabel("requests per visitor"); plt.ylabel("# visitors")
plt.title("Heavy-tailed activity (log-log)"); save("fig03_loglog")

# ================================================================ 4. 推論統計
say("\n## 4. 推論統計")

# T1 平日 vs 週末
wd, we = h.loc[~h.weekend, "uv"], h.loc[h.weekend, "uv"]
sw = stats.shapiro(h.uv)
tt = stats.ttest_ind(wd, we, equal_var=False)
mw = stats.mannwhitneyu(wd, we)
say(f"\n### T1 平日 vs 週末每日 UV\n- H0：兩者平均相同。平日 n={len(wd)} 平均 {wd.mean():,.0f}；週末 n={len(we)} 平均 {we.mean():,.0f}")
say(f"- Shapiro-Wilk p={pval(sw.pvalue)}；Welch t={tt.statistic:.2f}, p={pval(tt.pvalue)}；Mann-Whitney p={pval(mw.pvalue)}；Cohen's d={cohens_d(wd, we):.2f}")

# T1b/T2b 去趨勢：整月 UV 有上升趨勢，先扣掉線性趨勢再比週內效應
_fit = np.polyfit(h.t, h.uv, 1)
h["uv_dt"] = h.uv - np.polyval(_fit, h.t)
_r2 = 1 - h.uv_dt.var() / h.uv.var()
_wd, _we = h.loc[~h.weekend, "uv_dt"], h.loc[h.weekend, "uv_dt"]
_tt = stats.ttest_ind(_wd, _we, equal_var=False); _mw = stats.mannwhitneyu(_wd, _we)
_kw = stats.kruskal(*[g.uv_dt.values for _, g in h.groupby("dow")]); _an = stats.f_oneway(*[g.uv_dt.values for _, g in h.groupby("dow")])
say(f"\n### T1b/T2b 去趨勢後的週內效應\n- 線性趨勢 {_fit[0]:,.0f} UV/天，解釋每日 UV 變異的 {_r2:.1%}")
say(f"- 平日 vs 週末：Welch t={_tt.statistic:.2f}, p={pval(_tt.pvalue)}；Mann-Whitney p={pval(_mw.pvalue)}；Cohen's d={cohens_d(_wd, _we):.2f}")
say(f"- 七天比較：ANOVA F={_an.statistic:.2f}, p={pval(_an.pvalue)}；Kruskal-Wallis p={pval(_kw.pvalue)}")

# T2 星期效應
groups = [g.uv.values for _, g in h.groupby("dow")]
an = stats.f_oneway(*groups); kw = stats.kruskal(*groups)
say(f"\n### T2 一週七天 UV 差異\n- ANOVA F={an.statistic:.2f}, p={pval(an.pvalue)}；Kruskal-Wallis H={kw.statistic:.2f}, p={pval(kw.pvalue)}")
eta = (an.statistic * 6) / (an.statistic * 6 + (len(h) - 7))
say(f"- 效果量 η²={eta:.2f}")
tk = pairwise_tukeyhsd(h.uv, h.dow)
sig = [(r[0], r[1]) for r in tk.summary().data[1:] if r[-1]]
say(f"- Tukey HSD 顯著配對（1=Mon..7=Sun）：{sig if sig else '無'}")
fig, ax = plt.subplots(figsize=(6, 3.6)); sns.boxplot(x=h.dow, y=h.uv, ax=ax); ax.set(xticklabels=list("MTWTFSS"), xlabel="day of week", title="UV by weekday")
save("fig04_dow_box")

# T3 時段差異
hh["band"] = hh.hour.map(band)
bg = [g.requests.values for _, g in hh.groupby("band")]
kw3 = stats.kruskal(*bg)
say(f"\n### T3 四個時段的每小時請求量\n- Kruskal-Wallis H={kw3.statistic:.1f}, p={pval(kw3.pvalue)}（n={len(hh)} 個 date-hour）")
bands = sorted(hh.band.unique()); pairs = [(a, b) for i, a in enumerate(bands) for b in bands[i + 1:]]
for a, b in pairs:
    p = stats.mannwhitneyu(hh[hh.band == a].requests, hh[hh.band == b].requests).pvalue
    say(f"  - {a} vs {b}: Bonferroni p={pval(min(1, p*len(pairs)))}")

# T4 裝置 x 時段 卡方
dev = hourly[~hourly.is_bot].copy(); dev["band"] = dev.hour.map(band)
ct = dev.pivot_table(index="device", columns="band", values="requests", aggfunc="sum")
chi2, p, dof, _ = stats.chi2_contingency(ct)
v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
say(f"\n### T4 裝置類型 x 時段（請求數）\n- χ²={chi2:,.0f}, df={dof}, p={pval(p)}；Cramér's V={v:.3f}（樣本極大，應以效果量判讀）")
say("- 手機佔比：" + ", ".join(f"{b} {ct.loc['mobile', b]/ct[b].sum():.1%}" for b in ct.columns))

# T5 分布：過度離散 + 長尾指數
m, var = hh.requests.mean(), hh.requests.var()
say(f"\n### T5 分布檢定\n- 每小時請求量：平均 {m:,.0f}、變異 {var:,.0f}，變異/平均={var/m:,.0f}（遠大於 1 → 不符合 Poisson，需 Negative Binomial）")
x = hu.n_req[hu.n_req >= 10].values.astype(float)
alpha = 1 + len(x) / np.sum(np.log(x / 9.5))
_lx = np.log(hu.n_req.sample(min(len(hu), 200000), random_state=1).values.astype(float))
ks = stats.kstest((_lx - _lx.mean()) / _lx.std(), "norm")
say(f"- 每位 visitor 請求數尾端（≥10）冪律指數 α̂={alpha:.2f}（Hill MLE, n={len(x):,}）；對 lognormal 的 K-S D={ks.statistic:.3f}")

# T6 Bootstrap CI
bs = np.array([rng.choice(h.uv.values, len(h)).mean() for _ in range(5000)])
bm = np.array([np.median(rng.choice(h.uv.values, len(h))) for _ in range(5000)])
say(f"\n### T6 Bootstrap 95% CI（5000 次）\n- 每日 UV 平均：[{np.percentile(bs,2.5):,.0f}, {np.percentile(bs,97.5):,.0f}]；中位數：[{np.percentile(bm,2.5):,.0f}, {np.percentile(bm,97.5):,.0f}]")

# T7 相關
r, pr = stats.pearsonr(np.log(hh.requests + 1), np.log(hh.uv + 1)); rs, ps = stats.spearmanr(hh.requests, hh.uv)
say(f"\n### T7 相關\n- 每小時請求數與 UV：log-log Pearson r={r:.3f}；Spearman ρ={rs:.3f}（p={pval(ps)}）")

# ================================================================ 5. 迴歸與預測
say("\n## 5. 迴歸與預測")
hh = hh.sort_values(["date", "hour"]).reset_index(drop=True)
hh["t"] = np.arange(len(hh)) / 24
hh["weekend"] = (hh.dow >= 5).astype(int)
hh["ly"] = np.log(hh.requests + 1)
last7 = hh.date >= hh.date.max() - pd.Timedelta(days=6)
train, test = hh[~last7], hh[last7]
mod = smf.ols("ly ~ C(hour) + weekend + t", data=train).fit(cov_type="HC3")
pred = np.expm1(mod.predict(test)); mape = np.mean(np.abs(pred - test.requests) / test.requests)
X = pd.get_dummies(train[["hour", "weekend", "t"]].assign(hour=train.hour.astype(str)), drop_first=True).astype(float)
vif = max(variance_inflation_factor(sm.add_constant(X).values, i) for i in range(1, X.shape[1] + 1))
dw = sm.stats.durbin_watson(mod.resid)
say(f"- 模型：log(請求數+1) ~ 小時（24 類）+ 週末 + 趨勢；訓練 {len(train)} 筆 / 測試最後 7 天")
say(f"- R²={mod.rsquared:.3f}（adj {mod.rsquared_adj:.3f}）；週末係數={mod.params['weekend']:.3f}（p={pval(mod.pvalues['weekend'])}）；趨勢/天={mod.params['t']:.4f}")
say(f"- Durbin-Watson={dw:.2f}（<2 表示殘差正自相關）；最大 VIF={vif:.1f}；測試集 MAPE={mape:.1%}")
plt.figure(figsize=(9, 3.4)); plt.plot(test.date + pd.to_timedelta(test.hour, "h"), test.requests, label="actual")
plt.plot(test.date + pd.to_timedelta(test.hour, "h"), pred, label="predicted"); plt.legend(); plt.title(f"Hold-out forecast (MAPE {mape:.1%})")
save("fig05_forecast")

# 時間序列：STL 與 ACF
ts = hh.set_index(hh.date + pd.to_timedelta(hh.hour, "h")).requests.astype(float)
res = STL(np.log(ts + 1), period=24, robust=True).fit()
say(f"- STL（period=24）：季節成分變異占比 {res.seasonal.var()/np.log(ts+1).var():.1%}；趨勢 {res.trend.var()/np.log(ts+1).var():.1%}")
a = acf(np.log(ts + 1), nlags=24 * 8)
say(f"- ACF：lag24={a[24]:.2f}、lag168={a[168]:.2f}（日與週週期性）")
res.plot(); save("fig06_stl")

# ================================================================ 6a. 內容集中度
say("\n## 6. 內容集中度（書卷）")
_junk = book[~book.book.between(1, 66)].requests.sum()
say(f"- 排除非 1–66 的 book 參數（雜訊/掃描）：{_junk:,} 筆（{_junk/book.requests.sum():.1%}）")
book = book[book.book.between(1, 66)]
bk = book.sort_values("requests").reset_index(drop=True)
cum = np.cumsum(bk.requests) / bk.requests.sum(); n = len(bk)
gini = 1 - 2 * np.sum(cum) / n + 1 / n
top = book.sort_values("requests", ascending=False).head(5)
say(f"- 書卷數 {n}（book id 1–66）；Gini={gini:.3f}；前 5 名（book id）佔 {top.requests.sum()/book.requests.sum():.1%}：{top.book.tolist()}")
plt.figure(figsize=(4.4, 4)); plt.plot(np.r_[0, np.arange(1, n + 1) / n], np.r_[0, cum]); plt.plot([0, 1], [0, 1], "--")
plt.title(f"Lorenz curve (Gini={gini:.2f})"); save("fig07_lorenz")

(RES / "stats_summary.md").write_text("\n".join(OUT), encoding="utf-8")
print(f"\n寫入 {RES/'stats_summary.md'}")
