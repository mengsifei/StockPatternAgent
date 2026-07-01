"""Feature engineering for price pattern windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowFeature:
    """保存单个滑动窗口的特征向量、摘要指标和原始收盘价。"""

    ts_code: str
    start_date: str
    end_date: str
    vector: np.ndarray
    summary: dict[str, float]
    close: np.ndarray

    def to_record(self) -> dict[str, Any]:
        """把窗口特征转换成 LangGraph state 可传递的字典。"""

        return {
            "ts_code": self.ts_code,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "vector": self.vector,
            "summary": self.summary,
            "close": self.close,
        }


def build_query_feature(df: pd.DataFrame, ts_code: str, window: int) -> dict[str, Any]:
    """提取目标股票最近 window 个交易日的 query 特征。"""

    clean = prepare_price_frame(df)
    if len(clean) < window:
        raise ValueError(f"{ts_code} has {len(clean)} rows, need at least {window}.")
    feature = build_window_feature(clean.tail(window), ts_code)
    return feature.to_record()


def build_historical_windows(
    frames: dict[str, pd.DataFrame],
    window: int,
    exclude_tail: int = 0,
) -> list[dict[str, Any]]:
    """把历史行情切成滑动窗口，并附加次日 OHLC 标签。"""

    records: list[dict[str, Any]] = []
    for ts_code, frame in frames.items():
        clean = prepare_price_frame(frame)
        usable_end = len(clean) - 1 - exclude_tail
        if usable_end < window:
            continue
        for start in range(0, usable_end - window + 1):
            end = start + window
            feature = build_window_feature(clean.iloc[start:end], ts_code).to_record()
            feature["window"] = window
            feature["chunk_type"] = "fixed"
            feature["next_day_ohlc"] = compute_next_day_ohlc(clean, end - 1)
            feature["future_returns"] = {}
            feature["max_drawdowns"] = {}
            records.append(feature)
    return records


def build_window_feature(window_df: pd.DataFrame, ts_code: str) -> WindowFeature:
    """把一个价格窗口转换为收益、量能、振幅、均线偏离等数值特征。"""

    clean = prepare_price_frame(window_df)
    if len(clean) < 1:
        raise ValueError("A feature window needs at least one row.")

    close = clean["close"].to_numpy(dtype=float)
    high = clean["high"].to_numpy(dtype=float) if "high" in clean else close
    low = clean["low"].to_numpy(dtype=float) if "low" in clean else close
    volume = clean["vol"].to_numpy(dtype=float) if "vol" in clean else np.ones_like(close)

    returns = pct_change(close)
    volume_change = pct_change(volume)
    amplitude = safe_divide(high - low, close)
    normalized_close = normalize_series(close)

    ma_short = rolling_mean(close, min(5, len(close)))[-1]
    ma_long = rolling_mean(close, min(10, len(close)))[-1]
    ma_deviation_short = safe_scalar_divide(close[-1] - ma_short, ma_short)
    ma_deviation_long = safe_scalar_divide(close[-1] - ma_long, ma_long)

    summary = {
        "total_return": safe_scalar_divide(close[-1] - close[0], close[0]),
        "mean_return": safe_nanmean(returns),
        "volatility": safe_nanstd(returns),
        "mean_volume_change": safe_nanmean(volume_change),
        "mean_amplitude": safe_nanmean(amplitude),
        "ma_deviation_short": float(ma_deviation_short),
        "ma_deviation_long": float(ma_deviation_long),
        "last_close": float(close[-1]),
    }

    summary_feature_keys = [
        "total_return",
        "mean_return",
        "volatility",
        "mean_volume_change",
        "mean_amplitude",
        "ma_deviation_short",
        "ma_deviation_long",
    ]
    vector = np.concatenate(
        [
            returns,
            volume_change,
            amplitude,
            normalized_close,
            np.array([summary[key] for key in summary_feature_keys], dtype=float),
        ]
    )
    vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)

    return WindowFeature(
        ts_code=ts_code,
        start_date=str(clean.iloc[0]["trade_date"]),
        end_date=str(clean.iloc[-1]["trade_date"]),
        vector=vector.astype(float),
        summary=summary,
        close=close,
    )


def prepare_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    """清洗价格 DataFrame，补齐必要列并按交易日升序排列。"""

    if df is None or df.empty:
        return pd.DataFrame()
    required = {"trade_date", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    clean = df.copy()
    clean["trade_date"] = clean["trade_date"].astype(str)
    clean = clean.sort_values("trade_date").drop_duplicates("trade_date")
    for column in ["open", "high", "low", "close", "vol", "amount", "turnover_rate"]:
        if column in clean.columns:
            clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean = clean.dropna(subset=["close"]).reset_index(drop=True)
    if "high" not in clean.columns:
        clean["high"] = clean["close"]
    if "low" not in clean.columns:
        clean["low"] = clean["close"]
    if "vol" not in clean.columns:
        clean["vol"] = 1.0
    return clean


def pct_change(values: np.ndarray) -> np.ndarray:
    """计算相邻元素百分比变化，自动处理除零和异常值。"""

    values = values.astype(float)
    previous = values[:-1]
    current = values[1:]
    return safe_divide(current - previous, previous)


def normalize_series(values: np.ndarray) -> np.ndarray:
    """把序列标准化为均值 0、标准差 1，常数序列返回 0。"""

    values = values.astype(float)
    std = float(np.nanstd(values))
    if std == 0.0 or np.isnan(std):
        return np.zeros_like(values, dtype=float)
    return (values - float(np.nanmean(values))) / std


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """计算滚动均值，窗口前段使用已有样本。"""

    series = pd.Series(values.astype(float))
    return series.rolling(window=window, min_periods=1).mean().to_numpy(dtype=float)


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """执行数组除法，并把 NaN/Inf 统一替换为 0。"""

    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def safe_scalar_divide(numerator: float, denominator: float) -> float:
    """执行标量除法，并把除零、NaN 和 Inf 统一处理为 0。"""

    if denominator == 0 or np.isnan(denominator):
        return 0.0
    value = numerator / denominator
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return float(value)


def safe_nanmean(values: np.ndarray) -> float:
    """计算均值，空数组或全 NaN 时返回 0。"""

    if values.size == 0 or np.isnan(values).all():
        return 0.0
    return float(np.nanmean(values))


def safe_nanstd(values: np.ndarray) -> float:
    """计算标准差，空数组或全 NaN 时返回 0。"""

    if values.size == 0 or np.isnan(values).all():
        return 0.0
    return float(np.nanstd(values))


def compute_next_day_ohlc(df: pd.DataFrame, anchor_index: int) -> dict[str, float | str | None]:
    """计算窗口结束后下一交易日 OHLC 相对锚点收盘价的变化。"""

    next_index = anchor_index + 1
    if next_index >= len(df):
        return {
            "trade_date": None,
            "open_return": None,
            "high_return": None,
            "low_return": None,
            "close_return": None,
        }

    anchor_close = float(df.iloc[anchor_index]["close"])
    next_row = df.iloc[next_index]
    return {
        "trade_date": str(next_row["trade_date"]),
        "open_return": safe_scalar_divide(float(next_row["open"]) - anchor_close, anchor_close),
        "high_return": safe_scalar_divide(float(next_row["high"]) - anchor_close, anchor_close),
        "low_return": safe_scalar_divide(float(next_row["low"]) - anchor_close, anchor_close),
        "close_return": safe_scalar_divide(float(next_row["close"]) - anchor_close, anchor_close),
    }


def compute_future_returns(
    df: pd.DataFrame,
    anchor_index: int,
    horizons: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float | None]:
    """计算锚点之后多个持有周期的未来收益。"""

    close = df["close"].to_numpy(dtype=float)
    anchor = close[anchor_index]
    returns: dict[str, float | None] = {}
    for horizon in horizons:
        target_index = anchor_index + horizon
        key = f"{horizon}d"
        if target_index >= len(close):
            returns[key] = None
        else:
            returns[key] = safe_scalar_divide(close[target_index] - anchor, anchor)
    return returns


def compute_forward_drawdowns(
    df: pd.DataFrame,
    anchor_index: int,
    horizons: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float | None]:
    """计算锚点之后多个持有周期内的最大回撤。"""

    close = df["close"].to_numpy(dtype=float)
    anchor = close[anchor_index]
    drawdowns: dict[str, float | None] = {}
    for horizon in horizons:
        target_index = anchor_index + horizon
        key = f"{horizon}d"
        if target_index >= len(close):
            drawdowns[key] = None
            continue
        future_path = close[anchor_index : target_index + 1]
        running_max = np.maximum.accumulate(future_path)
        dd = safe_divide(future_path - running_max, running_max)
        drawdowns[key] = float(np.nanmin(dd))
        if anchor != 0:
            anchor_drawdown = safe_scalar_divide(np.nanmin(future_path) - anchor, anchor)
            drawdowns[key] = min(drawdowns[key], anchor_drawdown)
    return drawdowns
