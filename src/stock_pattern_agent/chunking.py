"""历史走势切片策略，包括固定交易日窗口和 CZSC 启发式窗口。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowSlice:
    """表示一个待入库的历史走势片段。"""

    start: int
    end: int
    window: int
    chunk_type: str


def generate_window_slices(
    frame: pd.DataFrame,
    trade_dates: list[str],
    windows: tuple[int, ...],
    chunk_mode: str = "fixed",
) -> list[WindowSlice]:
    """按指定策略生成历史走势切片。"""

    if chunk_mode == "czsc":
        slices = czsc_inspired_window_slices(frame, trade_dates, windows)
        if slices:
            return slices
    return fixed_window_slices(frame, trade_dates, windows)


def fixed_window_slices(
    frame: pd.DataFrame,
    trade_dates: list[str],
    windows: tuple[int, ...],
) -> list[WindowSlice]:
    """生成 3/6/9 这类固定交易日滑动窗口。"""

    slices: list[WindowSlice] = []
    for window in sorted(set(windows)):
        if window < 1:
            continue
        for start in range(0, len(frame) - window + 1):
            end = start + window
            if is_consecutive_trading_window(frame, start, end, trade_dates):
                slices.append(WindowSlice(start=start, end=end, window=window, chunk_type="fixed"))
    return slices


def czsc_inspired_window_slices(
    frame: pd.DataFrame,
    trade_dates: list[str],
    windows: tuple[int, ...],
) -> list[WindowSlice]:
    """用分型/摆动点启发式生成更少的类 CZSC 窗口。"""

    real_czsc_slices = real_czsc_window_slices(frame, trade_dates, windows)
    if real_czsc_slices:
        return real_czsc_slices

    pivots = detect_turning_points(frame)
    if len(pivots) < 2:
        return []
    allowed = sorted(set(window for window in windows if window >= 1))
    if not allowed:
        return []

    slices: list[WindowSlice] = []
    seen: set[tuple[int, int]] = set()
    for left, right in zip(pivots[:-1], pivots[1:], strict=False):
        span = right - left + 1
        window = max([item for item in allowed if item <= span], default=min(allowed))
        start = max(left, right - window + 1)
        end = start + window
        if end > len(frame):
            continue
        key = (start, end)
        if key in seen:
            continue
        if is_consecutive_trading_window(frame, start, end, trade_dates):
            seen.add(key)
            slices.append(WindowSlice(start=start, end=end, window=window, chunk_type="czsc"))
    return slices


def real_czsc_window_slices(
    frame: pd.DataFrame,
    trade_dates: list[str],
    windows: tuple[int, ...],
) -> list[WindowSlice]:
    """如果本地安装了 czsc，优先按 CZSC 识别出的笔来生成窗口。"""

    try:
        from czsc import CZSC, Freq, format_standard_kline
    except Exception:
        return []

    allowed = sorted(set(window for window in windows if window >= 1))
    if not allowed:
        return []
    try:
        czsc_frame = frame.copy()
        czsc_frame["dt"] = pd.to_datetime(czsc_frame["trade_date"].astype(str))
        if "symbol" not in czsc_frame.columns:
            symbol = str(czsc_frame["ts_code"].iloc[0]) if "ts_code" in czsc_frame else ""
            czsc_frame["symbol"] = symbol
        freq = getattr(Freq, "D", None) or getattr(Freq, "DAY", None) or "日线"
        bars = format_standard_kline(czsc_frame, freq=freq)
        czsc_obj = CZSC(bars)
    except Exception:
        return []

    date_to_row = {
        pd.to_datetime(value).strftime("%Y%m%d"): index
        for index, value in enumerate(frame["trade_date"].astype(str))
    }
    slices: list[WindowSlice] = []
    seen: set[tuple[int, int]] = set()
    for bi in getattr(czsc_obj, "bi_list", []):
        start_date = extract_bi_date(bi, ("sdt", "start_dt", "fx_a"))
        end_date = extract_bi_date(bi, ("edt", "end_dt", "fx_b"))
        if not start_date or not end_date:
            continue
        left = date_to_row.get(start_date)
        right = date_to_row.get(end_date)
        if left is None or right is None or right <= left:
            continue
        span = right - left + 1
        window = max([item for item in allowed if item <= span], default=min(allowed))
        start = max(left, right - window + 1)
        end = start + window
        key = (start, end)
        if key in seen:
            continue
        if is_consecutive_trading_window(frame, start, end, trade_dates):
            seen.add(key)
            slices.append(WindowSlice(start=start, end=end, window=window, chunk_type="czsc"))
    return slices


def extract_bi_date(bi: object, names: tuple[str, ...]) -> str | None:
    """从 CZSC BI 对象上尽量兼容地提取起止日期。"""

    for name in names:
        value = getattr(bi, name, None)
        if value is None:
            continue
        if hasattr(value, "dt"):
            value = value.dt
        try:
            return pd.to_datetime(value).strftime("%Y%m%d")
        except Exception:
            continue
    return None


def detect_turning_points(frame: pd.DataFrame, min_gap: int = 3) -> list[int]:
    """基于局部高低点检测简化分型位置。"""

    if len(frame) < min_gap:
        return []
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    pivots = [0]
    for index in range(1, len(frame) - 1):
        is_top = high[index] >= high[index - 1] and high[index] >= high[index + 1]
        is_bottom = low[index] <= low[index - 1] and low[index] <= low[index + 1]
        if (is_top or is_bottom) and index - pivots[-1] >= min_gap:
            pivots.append(index)
    if len(frame) - 1 - pivots[-1] >= min_gap:
        pivots.append(len(frame) - 1)
    return pivots


def is_consecutive_trading_window(
    frame: pd.DataFrame,
    start: int,
    end: int,
    trade_dates: list[str],
) -> bool:
    """判断窗口内日期是否是连续市场交易日。"""

    if end > len(frame) or start < 0 or end <= start:
        return False
    trade_index = {trade_date: index for index, trade_date in enumerate(trade_dates)}
    dates = frame.iloc[start:end]["trade_date"].astype(str).tolist()
    indexes = [trade_index.get(item) for item in dates]
    if any(index is None for index in indexes):
        return False
    numeric_indexes = np.asarray(indexes, dtype=int)
    return bool(np.all(np.diff(numeric_indexes) == 1))
