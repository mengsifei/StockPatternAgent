"""LangGraph state types."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

MetricName = Literal["cosine", "correlation"]


class ScreeningRule(TypedDict, total=False):
    """规则选股条件，来自用户查询或默认配置。"""

    momentum_days: int
    min_return: float
    min_volume_ratio: float
    min_volatility: float
    min_turnover_rate: float
    min_amount: float
    min_abs_pct_chg: float
    pct_chg_direction: int
    sort_by: str
    limit: int
    ts_codes: list[str]


class SelectedStock(TypedDict):
    """进入分析流程的候选股票。"""

    ts_code: str
    name: str
    industry: str | None
    score: float
    reason: str


class PatternMatch(TypedDict):
    """历史相似走势片段及其次日 OHLC 标签。"""

    ts_code: str
    name: str
    industry: str | None
    start_date: str
    end_date: str
    window: int
    chunk_type: str
    similarity: float
    future_returns: dict[str, float | None]
    max_drawdowns: dict[str, float | None]
    next_day_ohlc: dict[str, float | str | None]
    feature_summary: dict[str, float]


class TushareApiPlan(TypedDict, total=False):
    """Agent 为本次分析选择的 Tushare API 调用计划。"""

    api_name: str
    title: str
    reason: str
    params: dict[str, Any]
    fields: list[str]
    retrieval: dict[str, Any]


class AgentState(TypedDict, total=False):
    """LangGraph 节点之间共享的完整状态。"""

    trace_dir: str
    trace_stdout: bool
    lookback_window_user_provided: bool
    history_window_user_provided: bool
    user_query: str
    ts_code: str | None
    start_date: str
    end_date: str
    lookback_window: int
    history_window: int
    top_k: int
    metric: MetricName
    tool_results: dict[str, Any]
    screening_rule: ScreeningRule
    retrieval_source: str
    tushare_api_plan: list[TushareApiPlan]
    tushare_catalog_summary: list[dict[str, Any]]
    selected_stocks: list[SelectedStock]
    market_data: dict[str, Any]
    dynamic_data_summary: dict[str, Any]
    query_feature: dict[str, Any]
    query_features: dict[int, dict[str, Any]]
    hierarchy_windows: list[int]
    historical_windows: list[dict[str, Any]]
    similar_patterns: list[PatternMatch]
    performance_stats: dict[str, Any]
    analysis_report: str
    final_report: str
    guardrail_notes: list[str]
    errors: list[str]
