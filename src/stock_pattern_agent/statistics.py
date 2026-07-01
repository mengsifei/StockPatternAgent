"""Next-day OHLC statistics for retrieved patterns."""

from __future__ import annotations

from typing import Any

import numpy as np


def summarize_performance(matches: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总相似样本次日开高低收的相对变化。"""

    fields = ("open", "high", "low", "close")
    stats: dict[str, Any] = {
        "sample_count": len(matches),
        "next_day": {},
        "similarity": summarize_values([m.get("similarity") for m in matches]),
    }
    for field in fields:
        key = f"{field}_return"
        moves = [
            match.get("next_day_ohlc", {}).get(key)
            for match in matches
            if match.get("next_day_ohlc", {}).get(key) is not None
        ]
        stats["next_day"][field] = summarize_values(moves)
    stats["next_day"]["close_up_probability"] = win_rate(
        [
            match.get("next_day_ohlc", {}).get("close_return")
            for match in matches
            if match.get("next_day_ohlc", {}).get("close_return") is not None
        ]
    )
    return stats


def summarize_values(values: list[float | None]) -> dict[str, float | int | None]:
    """计算均值、中位数、分位数、最小值和最大值。"""

    clean = np.asarray([v for v in values if v is not None], dtype=float)
    if clean.size == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    return {
        "count": int(clean.size),
        "mean": float(np.mean(clean)),
        "median": float(np.median(clean)),
        "p10": float(np.quantile(clean, 0.10)),
        "p25": float(np.quantile(clean, 0.25)),
        "p75": float(np.quantile(clean, 0.75)),
        "p90": float(np.quantile(clean, 0.90)),
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
    }


def win_rate(values: list[float | None]) -> float | None:
    """计算正收益样本占比，空样本返回 None。"""

    clean = np.asarray([v for v in values if v is not None], dtype=float)
    if clean.size == 0:
        return None
    return float(np.mean(clean > 0))


def price_summary(
    move_summary: dict[str, float | int | None],
    current_close: float | int | None,
) -> dict[str, float | int | None]:
    """把相对变化分布换算为当前股票的价格分布。"""

    if current_close is None:
        return {key: None for key in move_summary}
    base = float(current_close)
    result: dict[str, float | int | None] = {}
    for key, value in move_summary.items():
        if key == "count":
            result[key] = value
        elif value is None:
            result[key] = None
        else:
            result[key] = base * (1 + float(value))
    return result
