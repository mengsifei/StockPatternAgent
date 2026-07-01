"""Lightweight rule-based stock screening."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from stock_pattern_agent.features import prepare_price_frame
from stock_pattern_agent.state import ScreeningRule, SelectedStock


def parse_screening_rule(
    query: str,
    limit: int,
    min_amount: float = 0.0,
    min_turnover_rate: float = 0.0,
    min_abs_pct_chg: float = 0.0,
) -> ScreeningRule:
    """把中文查询粗略解析为动量、量能、波动和换手筛选条件。"""

    normalized = query or ""
    rule: ScreeningRule = {
        "momentum_days": 20,
        "min_return": 0.0,
        "min_volume_ratio": 1.0,
        "min_volatility": 0.0,
        "min_amount": min_amount,
        "min_turnover_rate": min_turnover_rate,
        "min_abs_pct_chg": min_abs_pct_chg,
        "sort_by": "liquidity_activity",
        "limit": limit,
    }
    if "放量" in normalized or "成交量" in normalized:
        rule["min_volume_ratio"] = 1.2
    if "上涨" in normalized or "强势" in normalized:
        rule["min_return"] = 0.03
    if "波动" in normalized or "振幅" in normalized:
        rule["min_volatility"] = 0.015
    if "换手" in normalized:
        rule["min_turnover_rate"] = max(float(rule.get("min_turnover_rate", 0.0)), 1.0)
    if "下跌" in normalized or "跌幅" in normalized:
        rule["pct_chg_direction"] = -1
    if "上涨" in normalized or "涨幅" in normalized or "强势" in normalized:
        rule["pct_chg_direction"] = 1

    amount_threshold = parse_amount_threshold(normalized)
    if amount_threshold is not None:
        rule["min_amount"] = amount_threshold
    turnover_threshold = parse_percent_threshold(normalized, ("换手", "换手率"))
    if turnover_threshold is not None:
        rule["min_turnover_rate"] = turnover_threshold
    pct_threshold = parse_percent_threshold(normalized, ("涨幅", "跌幅", "涨跌幅"))
    if pct_threshold is not None:
        rule["min_abs_pct_chg"] = pct_threshold
    return rule


def parse_amount_threshold(query: str) -> float | None:
    """从中文查询中解析成交额阈值，返回 Tushare amount 口径的千元值。"""

    matched = re.search(r"成交额[^0-9]*(\d+(?:\.\d+)?)\s*(亿|万)?", query)
    if not matched:
        return None
    value = float(matched.group(1))
    unit = matched.group(2) or ""
    if unit == "亿":
        return value * 100_000
    if unit == "万":
        return value * 10
    return value


def parse_percent_threshold(query: str, keywords: tuple[str, ...]) -> float | None:
    """从中文查询中解析百分比阈值，返回百分数口径。"""

    for keyword in keywords:
        matched = re.search(rf"{keyword}[^0-9]*(\d+(?:\.\d+)?)\s*%?", query)
        if matched:
            return float(matched.group(1))
    return None


def select_stocks_from_frames(
    frames: dict[str, pd.DataFrame],
    stock_info: pd.DataFrame | None,
    rule: ScreeningRule,
) -> list[SelectedStock]:
    """基于已加载行情和股票信息筛选候选股票。"""

    candidates: list[SelectedStock] = []
    for ts_code, frame in frames.items():
        metrics = score_frame(frame, rule)
        if metrics is None:
            continue
        if metrics["passed"]:
            info = lookup_stock_info(stock_info, ts_code)
            candidates.append(
                {
                    "ts_code": ts_code,
                    "name": info.get("name", ts_code),
                    "industry": info.get("industry"),
                    "score": metrics["score"],
                    "reason": metrics["reason"],
                }
            )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[: int(rule.get("limit", 5))]


def select_stocks_from_market_snapshot(
    snapshot: pd.DataFrame,
    stock_info: pd.DataFrame | None,
    rule: ScreeningRule,
) -> list[SelectedStock]:
    """基于全市场单日快照按成交额、涨跌幅和换手率初筛股票。"""

    if snapshot is None or snapshot.empty:
        return []
    frame = snapshot.copy()
    for column in ["amount", "pct_chg", "turnover_rate", "volume_ratio", "total_mv"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    min_amount = float(rule.get("min_amount", 0.0))
    min_turnover = float(rule.get("min_turnover_rate", 0.0))
    min_abs_pct = float(rule.get("min_abs_pct_chg", 0.0))
    if "amount" in frame.columns and min_amount > 0:
        frame = frame[frame["amount"] >= min_amount]
    if "turnover_rate" in frame.columns and min_turnover > 0:
        frame = frame[frame["turnover_rate"] >= min_turnover]
    if "pct_chg" in frame.columns and min_abs_pct > 0:
        frame = frame[frame["pct_chg"].abs() >= min_abs_pct]
    direction = int(rule.get("pct_chg_direction", 0))
    if direction > 0 and "pct_chg" in frame.columns:
        frame = frame[frame["pct_chg"] > 0]
    if direction < 0 and "pct_chg" in frame.columns:
        frame = frame[frame["pct_chg"] < 0]
    if frame.empty:
        return []

    amount_score = percentile_rank(frame, "amount")
    turnover_score = percentile_rank(frame, "turnover_rate")
    pct_score = percentile_rank(frame, "pct_chg", absolute=True)
    frame["_screen_score"] = amount_score * 0.5 + turnover_score * 0.25 + pct_score * 0.25
    frame = frame.sort_values("_screen_score", ascending=False)

    candidates: list[SelectedStock] = []
    for _, row in frame.head(int(rule.get("limit", 5))).iterrows():
        ts_code = str(row["ts_code"])
        info = lookup_stock_info(stock_info, ts_code)
        reason = (
            f"成交额 {float(row.get('amount', 0.0)):.0f}千元，"
            f"涨跌幅 {float(row.get('pct_chg', 0.0)):.2f}%，"
            f"换手率 {float(row.get('turnover_rate', 0.0)):.2f}%"
        )
        candidates.append(
            {
                "ts_code": ts_code,
                "name": info.get("name", ts_code),
                "industry": info.get("industry"),
                "score": float(row["_screen_score"]),
                "reason": reason,
            }
        )
    return candidates


def percentile_rank(frame: pd.DataFrame, column: str, absolute: bool = False) -> pd.Series:
    """对快照列做百分位排名，缺失列返回 0。"""

    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    values = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    if absolute:
        values = values.abs()
    return values.rank(pct=True).fillna(0.0)


def score_frame(frame: pd.DataFrame, rule: ScreeningRule) -> dict[str, Any] | None:
    """计算单只股票是否满足规则，以及用于排序的综合分数。"""

    clean = prepare_price_frame(frame)
    momentum_days = int(rule.get("momentum_days", 20))
    if len(clean) < max(momentum_days, 2):
        return None

    recent = clean.tail(momentum_days)
    close = recent["close"].to_numpy(dtype=float)
    volume = recent["vol"].to_numpy(dtype=float)
    returns = np.diff(close) / close[:-1]
    total_return = (close[-1] - close[0]) / close[0] if close[0] else 0.0
    volatility = float(np.std(returns)) if returns.size else 0.0

    half = max(len(volume) // 2, 1)
    early_volume = float(np.mean(volume[:half]))
    late_volume = float(np.mean(volume[half:]))
    volume_ratio = late_volume / early_volume if early_volume else 1.0
    turnover_rate = _last_numeric(recent, "turnover_rate")

    checks = [
        total_return >= float(rule.get("min_return", 0.0)),
        volume_ratio >= float(rule.get("min_volume_ratio", 1.0)),
        volatility >= float(rule.get("min_volatility", 0.0)),
    ]
    if "min_turnover_rate" in rule:
        checks.append(turnover_rate >= float(rule["min_turnover_rate"]))

    score = total_return * 100 + volume_ratio + volatility * 100
    if turnover_rate:
        score += turnover_rate / 10

    reason = (
        f"{momentum_days}日收益 {total_return:.2%}，"
        f"量能比 {volume_ratio:.2f}，波动率 {volatility:.2%}"
    )
    if turnover_rate:
        reason += f"，换手率 {turnover_rate:.2f}%"

    return {"passed": all(checks), "score": float(score), "reason": reason}


def lookup_stock_info(stock_info: pd.DataFrame | None, ts_code: str) -> dict[str, Any]:
    """从股票基础信息表中查找名称和行业。"""

    if stock_info is None or stock_info.empty or "ts_code" not in stock_info.columns:
        return {"name": ts_code, "industry": None}
    matched = stock_info[stock_info["ts_code"] == ts_code]
    if matched.empty:
        return {"name": ts_code, "industry": None}
    row = matched.iloc[0].to_dict()
    return {
        "name": row.get("name") or ts_code,
        "industry": row.get("industry"),
    }


def _last_numeric(frame: pd.DataFrame, column: str) -> float:
    """读取 DataFrame 某列最后一个有效数值。"""

    if column not in frame.columns:
        return 0.0
    series = pd.to_numeric(frame[column], errors="coerce").dropna()
    if series.empty:
        return 0.0
    return float(series.iloc[-1])
