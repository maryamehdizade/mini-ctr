"""DVC stage `stats`: the CTR-stats table, stats/day=YYYYMMDD/part.parquet, for each day in params.stats.days."""

import datetime
import shutil
import sys
from pathlib import Path

import polars as pl

from src.common.io import CLEAN_ROOT, STATS_ROOT, STATS_SCHEMA, read_clean_day, write_stats
from src.common.params import load_params, publisher_column

# Names compute_stats knows how to aggregate. Anything else in key_types is an error.
_KEY_TYPES = ("global", "publisher", "device_model", "hour_of_day")


def _count_exprs() -> list[pl.Expr]:
    """Impression count and click sum. `pl.len()` and an uncast sum are not Int64."""
    return [
        pl.len().cast(pl.Int64).alias("imps"),
        pl.col("click").sum().cast(pl.Int64).alias("clicks"),
    ]


def _rows_for_column(history: pl.LazyFrame, key_type: str, column: str) -> pl.LazyFrame:
    """One row per value of `column` on `history`, with that value as a string key."""
    return (
        history.group_by(column)
        .agg(_count_exprs())
        .select(
            pl.lit(key_type).alias("key_type"),
            pl.col(column).cast(pl.String).alias("key"),
            "imps",
            "clicks",
        )
    )


def compute_stats(clean_root: Path, day: int, key_types: list[str], publisher_col: str) -> pl.DataFrame:
    """The stats used for scoring `day`: one row per (key_type, key), counted over every clean day before `day`."""
    unknown = [name for name in key_types if name not in _KEY_TYPES]
    if len(unknown) > 0:
        raise ValueError(f"unknown key type {unknown[0]!r}")

    # hive_partitioning=False, or the day= folder names add a second `day` column.
    history = (
        pl.scan_parquet(clean_root / "*" / "part.parquet", hive_partitioning=False)
        .filter(pl.col("day") < day)
        .select("click", publisher_col, "device_model", "hour_of_day")
    )
    parts: list[pl.LazyFrame] = []
    for name in key_types:
        if name == "global":
            parts.append(
                history.select(_count_exprs())
                .with_columns(pl.lit("global").alias("key_type"), pl.lit("all").alias("key"))
                .select("key_type", "key", "imps", "clicks")
            )
        elif name == "publisher":
            parts.append(_rows_for_column(history, "publisher", publisher_col))
        elif name == "device_model":
            parts.append(_rows_for_column(history, "device_model", "device_model"))
        else:
            # hour_of_day is Int8; the key is "0".."23", with no zero-padding.
            parts.append(_rows_for_column(history, "hour_of_day", "hour_of_day"))
    if len(parts) == 0:
        return pl.DataFrame(schema=STATS_SCHEMA)
    # pl.lit(day) is not Int32.
    return (
        pl.concat(parts, how="vertical")
        .with_columns(pl.lit(day).cast(pl.Int32).alias("day"))
        .select("day", "key_type", "key", "imps", "clicks")
        .collect()
        .cast(STATS_SCHEMA)
    )


def days_before(first: int, end: int) -> list[int]:
    """Every calendar day from `first` up to, not including, `end`, all YYYYMMDD."""
    first_date, end_date = (datetime.datetime.strptime(str(day), "%Y%m%d") for day in (first, end))
    dates = [first_date + datetime.timedelta(days=n) for n in range((end_date - first_date).days)]
    return [int(date.strftime("%Y%m%d")) for date in dates]


def build_stats(clean_root: Path, stats_root: Path, params: dict) -> None:
    """Writes the stats for every day in params.stats.days, replacing stats_root."""
    stats_days = params["stats"]["days"]
    # Each stats day counts every day before it, so the clean days must start before the first stats day and have no
    # gap up to the last one; otherwise the counts come out short.
    clean_days = sorted(int(path.name.removeprefix("day=")) for path in clean_root.glob("day=*"))
    if len(clean_days) == 0 or clean_days[0] >= stats_days[0]:
        sys.exit(f"{clean_root}: no clean day before {stats_days[0]}, the first day in params.stats.days")
    missing = sorted(set(days_before(first=clean_days[0], end=max(stats_days))) - set(clean_days))
    if len(missing) > 0:
        sys.exit(f"{clean_root}: clean days {missing} are missing; is every day of the drop in RAW_DIR?")
    first_day = stats_days[0]
    publisher_col = publisher_column(params)
    # A drop of the other slice has one placeholder value in the publisher column: `slice` is wrong in params.yaml.
    if read_clean_day(day=first_day, root=clean_root, columns=[publisher_col])[publisher_col].nunique() == 1:
        sys.exit(f"{publisher_col} has one value on {first_day}: is `slice` in params.yaml site, as Phase 1 asks?")
    shutil.rmtree(stats_root, ignore_errors=True)
    for day in stats_days:
        stats = compute_stats(
            clean_root=clean_root,
            day=day,
            key_types=params["stats"]["key_types"],
            publisher_col=publisher_col,
        )
        write_stats(day=day, stats=stats, root=stats_root)
        print(f"stats for {day}: {stats.height} keys")


if __name__ == "__main__":
    build_stats(clean_root=CLEAN_ROOT, stats_root=STATS_ROOT, params=load_params())
