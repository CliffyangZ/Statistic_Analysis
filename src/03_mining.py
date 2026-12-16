"""階段 3：資料探勘 —— 使用者分群、區段共現（lift）、異常偵測。"""
import re
import warnings
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import AGG, RES, FIG

warnings.filterwarnings("ignore")
FIG.mkdir(parents=True, exist_ok=True)
OUT: list[str] = ["# 資料探勘結果"]


def say(s=""):
    print(s); OUT.append(s)


# ---------------------------------------------------------------- 使用者分群
say("\n## 6.1 人類 visitor 分群（K-means，10% 雜湊抽樣）")
v = pl.read_parquet(AGG / "visitor.parquet").filter(~pl.col("is_bot")).to_pandas()
v["span_h"] = (v.last_ts - v.first_ts).dt.total_seconds() / 3600
feat = pd.DataFrame({
    "log_req": np.log1p(v.n_req), "n_days": v.n_days, "n_sections": v.n_sections,
    "log_span": np.log1p(v.span_h), "err_rate": v.err_rate, "log_bytes": np.log1p(v.mean_bytes.fillna(0)),
})
Xs = StandardScaler().fit_transform(feat)
idx = np.random.default_rng(0).choice(len(Xs), min(len(Xs), 20000), replace=False)
scores = {k: silhouette_score(Xs[idx], KMeans(k, n_init=3, random_state=0).fit_predict(Xs[idx])) for k in range(2, 8)}
k = max(scores, key=scores.get)
say("- silhouette：" + "、".join(f"k={a}:{s:.3f}" for a, s in scores.items()) + f" → 選 k={k}")
km = KMeans(k, n_init=5, random_state=0).fit(Xs)
v["cluster"] = km.labels_
prof = v.groupby("cluster").agg(visitors=("visitor", "size"), med_req=("n_req", "median"), mean_days=("n_days", "mean"),
                                mean_sections=("n_sections", "mean"), err=("err_rate", "mean"), mobile=("device", lambda s: (s == "mobile").mean()))
prof["share"] = prof.visitors / prof.visitors.sum()
say("\n" + prof.round(3).to_markdown())
prof.round(4).to_csv(RES / "cluster_profile.csv")
pc = PCA(2).fit_transform(Xs[idx])
plt.figure(figsize=(5.5, 4.2)); plt.scatter(pc[:, 0], pc[:, 1], c=km.labels_[idx], s=3, cmap="tab10")
plt.title(f"K-means clusters (k={k}) on PCA plane"); plt.tight_layout(); plt.savefig(FIG / "fig08_clusters.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 區段共現 (support / confidence / lift)
say("\n## 6.2 同一 visitor-day 內的網站區段共現")
ASSET = r"(?i)\.(ico|png|jpe?g|gif|svg|txt|xml|js|css|map|webmanifest)$|^(robots|favicon|apple-touch)"
s = [[x for x in t if not re.search(ASSET, x)] for t in pl.read_parquet(AGG / "sessions.parquet")["sections"].to_list()]
s = [t for t in s if len(t) >= 2]
N = len(s)
single = Counter(x for t in s for x in t)
pair = Counter(p for t in s for p in combinations(sorted(t), 2))
rows = []
for (a, b), c in pair.items():
    if c / N >= 0.002:
        rows.append((a, b, c / N, c / single[a], c / single[b], (c / N) / ((single[a] / N) * (single[b] / N))))
rules = pd.DataFrame(rows, columns=["A", "B", "support", "conf_A→B", "conf_B→A", "lift"]).sort_values("lift", ascending=False)
say(f"- （2% visitor 抽樣）{N:,} 個 visitor-day（≥2 次請求）；support≥0.2% 的配對（已排除 favicon / apple-touch-icon 等自動請求） {len(rules)} 組")
if len(rules):
    say("\n" + rules.head(10).round(3).to_markdown(index=False))
    rules.to_csv(RES / "section_cooccurrence.csv", index=False)

# ---------------------------------------------------------------- 異常偵測
say("\n## 6.3 異常偵測")
d = pl.read_parquet(AGG / "daily_uv.parquet").filter(~pl.col("is_bot")).sort("date").to_pandas().set_index("date")
med = d.uv.median(); mad = (d.uv - med).abs().median()
d["robust_z"] = 0.6745 * (d.uv - med) / mad
an = d[d.robust_z.abs() > 3.5]
say(f"- 每日 UV 的 robust z-score（MAD）>3.5 的日子：{[str(i) for i in an.index] or '無'}")
rd = pl.read_parquet(AGG / "req_dist.parquet").sort("n_req").to_pandas()
tot_v = rd.n_visitors.sum(); tot_r = (rd.n_req * rd.n_visitors).sum()
cum_v = rd.n_visitors.cumsum() / tot_v
p999 = rd.loc[cum_v >= 0.999, "n_req"].iloc[0]; p99 = rd.loc[cum_v >= 0.99, "n_req"].iloc[0]
top = rd[rd.n_req >= p999]; top1 = rd[rd.n_req >= p99]
say(f"- 全量分布（{tot_v:,} 位人類 visitor）：P99={p99}、P99.9={p999} 次請求")
say(f"- 前 1% visitor 貢獻 {(top1.n_req*top1.n_visitors).sum()/tot_r:.1%} 的人類請求；前 0.1%（≥{p999} 次，{top.n_visitors.sum():,} 位）貢獻 {(top.n_req*top.n_visitors).sum()/tot_r:.1%}")
heavy = v[v.n_req >= 5000].sort_values("n_req", ascending=False)
say(f"- 10% 抽樣中請求數 ≥5000 的 visitor 共 {len(heavy)} 位，其中活躍 ≥20 天的 {(heavy.n_days >= 20).sum()} 位（疑似排程爬蟲或共用 IP），單日爆量（≤2 天）{(heavy.n_days <= 2).sum()} 位")
say("\n" + heavy.head(10)[["n_req", "n_days", "n_sections", "err_rate"]].round(3).to_markdown(index=False))
(RES / "mining_summary.md").write_text("\n".join(OUT), encoding="utf-8")
