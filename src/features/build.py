"""The one feature module. Training, evaluation and (in Phase 2) the service all call build_features."""

import numpy as np
import pandas as pd

# The public tests pass only publisher_col and alpha. Serving and a partial feature_params.json still need a value.
_DEFAULT_PUBLISHER_COL = "site_id"
_DEFAULT_ALPHA = 3.0


def build_features(raw: pd.DataFrame, stats: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Turns raw impressions into model input: one row per input row, in the same order."""
    # raw: the Avazu columns without `click`. In serving the values come from JSON, so any of them may be missing,
    # null or of the wrong type; such a field gets a default, never an error, and the output has no NaN.
    # stats: the stats table of the day the rows are scored on (read_stats_day of src/common/io.py). Counts are from
    # earlier days only; this function does not recompute them.
    # params: at least "publisher_col" (site_id or app_id) and "alpha" (the smoothing pseudo-count).
    publisher_col = params.get("publisher_col", _DEFAULT_PUBLISHER_COL)
    alpha = float(params.get("alpha", _DEFAULT_ALPHA))
    # prior is the raw global CTR, clicks / imps, not a smoothed rate. The backoff model reads it as global_ctr.
    prior = _global_ctr(stats)
    publisher_imps, publisher_clicks = _lookup(raw, stats, key_type="publisher", column=publisher_col)
    device_imps, device_clicks = _lookup(raw, stats, key_type="device_model", column="device_model")
    # Same index as raw, so one request lines up with that row of a batch. k is applied in BaselineModel.predict:
    # an unseen key stays at `prior` here, with an impression count of 0.
    return pd.DataFrame(
        {
            "publisher_imps": publisher_imps,
            "publisher_ctr": _smooth(publisher_clicks, publisher_imps, alpha, prior),
            "device_imps": device_imps,
            "device_ctr": _smooth(device_clicks, device_imps, alpha, prior),
            "global_ctr": np.full(len(raw), prior, dtype=np.float64),
        },
        index=raw.index,
    )


def _global_ctr(stats: pd.DataFrame) -> float:
    """Raw CTR of the global / "all" row. A missing row or zero impressions is 0.0, so the frame has no NaN."""
    if stats.empty:
        return 0.0
    keys = _string_keys(stats["key"]).to_numpy()
    # Positional: the stats index is not a row id, and a boolean Series would align on it.
    matches = np.flatnonzero((stats["key_type"].to_numpy() == "global") & (keys == "all"))
    if len(matches) == 0:
        return 0.0
    row = stats.iloc[int(matches[0])]
    imps = float(row["imps"])
    clicks = float(row["clicks"])
    if imps <= 0.0 or not np.isfinite(imps) or not np.isfinite(clicks):
        return 0.0
    return clicks / imps


def _lookup(raw: pd.DataFrame, stats: pd.DataFrame, key_type: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Impression and click counts for `column`, one entry per raw row. A missing column or key is (0, 0)."""
    n = len(raw)
    imps = np.zeros(n, dtype=np.int64)
    clicks = np.zeros(n, dtype=np.int64)
    if n == 0 or stats.empty:
        return imps, clicks
    # Dictionaries, not a join: each row is scored from its own key, independent of the rest of the batch.
    counts = _count_maps(stats, key_type)
    if len(counts) == 0:
        return imps, clicks
    if column in raw.columns:
        keys = _string_keys(raw[column]).tolist()
    else:
        keys = [None] * n
    for i, key in enumerate(keys):
        pair = counts.get(key) if key is not None else None
        if pair is None:
            continue
        imps[i] = pair[0]
        clicks[i] = pair[1]
    return imps, clicks


def _count_maps(stats: pd.DataFrame, key_type: str) -> dict[str, tuple[int, int]]:
    """key -> (imps, clicks) for one key type. Later duplicate keys win; the written table has none."""
    rows = stats.loc[stats["key_type"] == key_type, ["key", "imps", "clicks"]]
    if rows.empty:
        return {}
    keys = _string_keys(rows["key"])
    return {
        key: (int(imp), int(click))
        for key, imp, click in zip(keys, rows["imps"], rows["clicks"])
        if key is not None
    }


def _string_keys(values: pd.Series) -> pd.Series:
    """String values aligned to `values`. Null and NaN become None, which the lookup treats as unseen."""
    try:
        as_string = values.astype("string")
    except (TypeError, ValueError):
        as_string = values.map(_stringify, na_action="ignore")
        as_string = pd.Series(as_string, index=values.index, dtype="object").astype("string")
    keys = as_string.astype(object)
    # astype("string") stores nulls as <NA>. None is what dict lookup and `notna` both treat as missing.
    return keys.where(as_string.notna(), None)


def _stringify(value: object) -> str:
    """str() for a value that is already known not to be null."""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _smooth(clicks: np.ndarray, imps: np.ndarray, alpha: float, prior: float) -> np.ndarray:
    """(clicks + alpha * prior) / (imps + alpha). A zero denominator stays at the prior, which is finite."""
    clicks_f = np.asarray(clicks, dtype=np.float64)
    imps_f = np.asarray(imps, dtype=np.float64)
    denom = imps_f + alpha
    numer = clicks_f + (alpha * prior)
    smoothed = np.full(imps_f.shape, prior, dtype=np.float64)
    np.divide(numer, denom, out=smoothed, where=denom != 0)
    np.copyto(smoothed, prior, where=~np.isfinite(smoothed))
    return smoothed
