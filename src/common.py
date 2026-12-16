"""共用設定與前處理（lazy，不會一次載入 58M 筆）。"""
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "bible_202610.parquet"
AGG = ROOT / "data" / "agg"
RES = ROOT / "results"
FIG = RES / "figures"

BOT_PATTERN = (
    r"(?i)bot|spider|crawl|slurp|scrape|fetch|http-client|python-requests|curl/|wget|"
    r"go-http-client|java/|okhttp|axios|headless|monitor|check|scan|dataforseo|semrush|ahrefs|"
    r"bytespider|petalbot|facebookexternalhit|preview"
)
MOBILE_PATTERN = r"(?i)mobile|android|iphone|ipad|ipod"


def base_lazy() -> pl.LazyFrame:
    """加上衍生欄位：日期、小時、星期、機器人旗標、裝置、區段、書卷、visitor。"""
    ua = pl.col("ua").fill_null("")
    return pl.scan_parquet(RAW).with_columns(
        pl.col("ts").dt.date().alias("date"),
        pl.col("ts").dt.hour().alias("hour"),
        (pl.col("ts").dt.weekday()).alias("dow"),  # 1=Mon .. 7=Sun
        ua.str.contains(BOT_PATTERN).alias("is_bot"),
        pl.when(ua.str.contains(MOBILE_PATTERN)).then(pl.lit("mobile")).otherwise(pl.lit("desktop")).alias("device"),
        pl.col("path").fill_null("").str.extract(r"^/([^/?]*)", 1).fill_null("").alias("section"),
        pl.col("url").fill_null("").str.extract(r"book=(\d+)", 1).cast(pl.Int32, strict=False).alias("book"),
        pl.concat_str([pl.col("client_ip"), pl.col("ua").fill_null("")], separator="|").hash().alias("visitor"),
        (pl.col("status") >= 400).alias("is_err"),
    )
