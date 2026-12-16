"""階段 1：把 58M 筆原始 log 串流彙總成小表，存到 data/agg/。可續跑（已存在的輸出會跳過）。

記憶體策略：visitor 層級先逐日彙總，再依 visitor 雜湊分 8 批合併；
visitor 表只保留 10% 雜湊抽樣（visitor_hash % 10 == 0），另存完整的請求數分布 req_dist。
"""
import time
import datetime as dt
import polars as pl
from common import AGG, base_lazy

AGG.mkdir(parents=True, exist_ok=True)
lf = base_lazy()
human = lf.filter(~pl.col("is_bot"))


def run(name: str, q: pl.LazyFrame) -> None:
    out = AGG / f"{name}.parquet"
    if out.exists():
        print(f"{name:12s} skip (exists)", flush=True)
        return
    t = time.time()
    df = q.collect(engine="streaming")
    df.write_parquet(out)
    print(f"{name:12s} rows={df.height:>9,}  {time.time()-t:6.1f}s", flush=True)


run("hourly", lf.group_by("date", "hour", "is_bot", "device").agg(
    pl.len().alias("requests"), pl.col("visitor").n_unique().alias("uv"),
    pl.col("bytes").sum().alias("bytes"), pl.col("is_err").sum().alias("errors")))
run("daily_uv", lf.group_by("date", "dow", "is_bot").agg(
    pl.len().alias("requests"), pl.col("visitor").n_unique().alias("uv")))

run("section", lf.group_by("section", "is_bot").agg(pl.len().alias("requests")))
run("book", human.filter(pl.col("book").is_not_null())
    .group_by("book").agg(pl.len().alias("requests"), pl.col("visitor").n_unique().alias("uv")))
run("status", lf.group_by("status", "is_bot").agg(pl.len().alias("requests")))
run("top_paths", human.group_by("path").agg(pl.len().alias("requests"))
    .sort("requests", descending=True).head(500))

# 區段共現：只取 2% visitor 雜湊抽樣
run("sessions", human.filter((pl.col("section") != "") & (pl.col("visitor") % 50 == 0))
    .group_by("visitor", "date").agg(pl.col("section").unique().alias("sections"), pl.len().alias("n"))
    .filter(pl.col("n") >= 2))

# ---- visitor：逐日 → 分批合併
if not (AGG / "visitor.parquet").exists():
    vday = AGG / "vday"; vday.mkdir(exist_ok=True)
    days = pl.read_parquet(AGG / "daily_uv.parquet")["date"].unique().sort().to_list()
    for d in days:
        out = vday / f"{d}.parquet"
        if out.exists():
            continue
        t = time.time()
        q = (human.filter(pl.col("date") == d)
             .group_by("visitor").agg(
                 pl.len().alias("n_req"), pl.col("section").n_unique().alias("n_sections"),
                 pl.col("ts").min().alias("first_ts"), pl.col("ts").max().alias("last_ts"),
                 pl.col("bytes").sum().alias("sum_bytes"), pl.col("is_err").sum().alias("n_err"),
                 pl.col("hour").sum().alias("sum_hour"), pl.col("device").first().alias("device")))
        df = q.collect(engine="streaming")
        df.write_parquet(out)
        print(f"vday {d} rows={df.height:>9,} {time.time()-t:5.1f}s", flush=True)

    parts, dist = [], []
    for b in range(8):
        g = (pl.scan_parquet(vday / "*.parquet").filter(pl.col("visitor") % 8 == b)
             .group_by("visitor").agg(
                 pl.col("n_req").sum(), pl.len().alias("n_days"), pl.col("n_sections").max(),
                 pl.col("first_ts").min(), pl.col("last_ts").max(), pl.col("sum_bytes").sum(),
                 pl.col("n_err").sum(), pl.col("sum_hour").sum(), pl.col("device").first())
             .collect(engine="streaming"))
        dist.append(g.group_by("n_req").len().rename({"len": "n_visitors"}))
        parts.append(g.filter(pl.col("visitor") % 10 == 0).with_columns(
            (pl.col("sum_bytes") / pl.col("n_req")).alias("mean_bytes"),
            (pl.col("n_err") / pl.col("n_req")).alias("err_rate"),
            (pl.col("sum_hour") / pl.col("n_req")).alias("mean_hour"),
            pl.lit(False).alias("is_bot")).drop("sum_bytes", "n_err", "sum_hour"))
        print(f"bucket {b} visitors={g.height:,}", flush=True)
        del g
    pl.concat(dist).group_by("n_req").agg(pl.col("n_visitors").sum()).sort("n_req").write_parquet(AGG / "req_dist.parquet")
    pl.concat(parts).write_parquet(AGG / "visitor.parquet")
    print("visitor sample rows", sum(p.height for p in parts), flush=True)
