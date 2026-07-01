"""Research report formatting."""

from __future__ import annotations

from typing import Any

MAX_OHLC_INTERVAL_WIDTH = 0.03


def build_template_report(state: dict[str, Any]) -> str:
    """在不调用 LLM 时，根据 state 生成确定性的中文研究报告。"""

    errors = state.get("errors") or []
    if errors:
        return build_error_report(errors)

    selected = state.get("selected_stocks") or []
    target = selected[0] if selected else {"ts_code": state.get("ts_code") or "N/A"}
    stats = state.get("performance_stats") or {}
    matches = state.get("similar_patterns") or []
    query_feature = state.get("query_feature") or {}
    summary = query_feature.get("summary") or {}
    tool_results = state.get("tool_results") or {}

    lines = [
        f"# {target.get('ts_code')} 相似走势研究报告",
        "",
        "## 运行上下文",
        *format_tool_context(tool_results),
        "",
        "## 当前走势特征",
        f"- 股票：{target.get('name', target.get('ts_code'))} ({target.get('ts_code')})",
        f"- 行业：{target.get('industry') or '未知'}",
        (
            f"- 窗口：{query_feature.get('start_date', 'N/A')} 至 "
            f"{query_feature.get('end_date', 'N/A')}"
        ),
        f"- 区间收益：{format_pct(summary.get('total_return'))}",
        f"- 日收益波动率：{format_pct(summary.get('volatility'))}",
        f"- 平均振幅：{format_pct(summary.get('mean_amplitude'))}",
        f"- 短均线偏离：{format_pct(summary.get('ma_deviation_short'))}",
        f"- 长均线偏离：{format_pct(summary.get('ma_deviation_long'))}",
        f"- 当前收盘价：{format_price(summary.get('last_close'))}",
        "",
        "## 历史相似样本",
        f"- 样本数量：{stats.get('sample_count', 0)}",
        f"- 平均相似度：{format_number((stats.get('similarity') or {}).get('mean'))}",
        f"- 检索来源：{state.get('retrieval_source', 'N/A')}",
    ]

    api_plan = state.get("tushare_catalog_summary") or state.get("tushare_api_plan") or []
    dynamic_data = (state.get("market_data") or {}).get("dynamic") or {}
    if api_plan:
        lines.extend(["", "## 数据接口规划"])
        for plan in api_plan[:8]:
            api_name = plan.get("api_name")
            row_count = dynamic_data.get(api_name, {}).get("row_count")
            suffix = f"，返回 {row_count} 行" if row_count is not None else ""
            lines.append(
                f"- {api_name}：{plan.get('title', api_name)}，"
                f"{plan.get('reason', '用于补充分析')}{suffix}"
            )

    if matches:
        lines.append("- 当前走势最类似的历史片段：")
        for match in matches[:5]:
            stock_label = f"{match.get('name') or match['ts_code']} ({match['ts_code']})"
            industry = f"，行业 {match.get('industry')}" if match.get("industry") else ""
            hierarchy = format_hierarchy_segments(match)
            lines.append(
                "  - "
                f"{stock_label}{industry}，"
                f"{match['start_date']}~{match['end_date']}，"
                f"{match.get('window', 'N/A')} 个交易日，"
                f"切片 {match.get('chunk_type', 'fixed')}，"
                f"相似度 {match['similarity']:.4f}；"
                f"{hierarchy}"
                f"{match.get('similarity_reason', '相似原因未记录')}"
            )

    lines.extend(["", "## 次日开高低收估计"])
    next_day = stats.get("next_day") or {}
    if not next_day:
        lines.append("- 暂无足够历史窗口计算次日开高低收。")
    else:
        current_close = summary.get("last_close")
        labels = {
            "open": "开盘",
            "high": "最高",
            "low": "最低",
            "close": "收盘",
        }
        for field, label in labels.items():
            move = next_day.get(field) or {}
            center_move = move.get("median") if move.get("median") is not None else move.get("mean")
            interval = bounded_price_interval(
                current_close=current_close,
                center_move=center_move,
                low_move=move.get("p10"),
                high_move=move.get("p90"),
                max_width=MAX_OHLC_INTERVAL_WIDTH,
            )
            lines.append(
                f"- 次日{label}：估计区间 {interval}，"
                f"中位数 {format_estimated_price(current_close, move.get('median'))}，"
                f"均值 {format_estimated_price(current_close, move.get('mean'))}，"
                f"样本变化均值 {format_pct(move.get('mean'))}"
            )
        lines.append(
            "- 次日收盘高于当前收盘的样本比例："
            f"{format_pct(next_day.get('close_up_probability'))}"
        )
        lines.append("- 价格区间展示约束：每个 OHLC 区间宽度最多 0.03 元。")

    lines.extend(
        [
            "",
            "## 研究解读",
            build_interpretation(summary, stats),
        ]
    )
    return "\n".join(lines)


def build_error_report(errors: list[str]) -> str:
    """把错误列表格式化为失败报告。"""

    lines = [
        "# StockPatternAgent 运行失败",
        "",
        "以下问题阻止了本次分析完成：",
    ]
    for error in errors:
        lines.append(f"- {error}")
    return "\n".join(lines)


def build_interpretation(summary: dict[str, Any], stats: dict[str, Any]) -> str:
    """根据当前窗口摘要和统计结果生成简短模板解读。"""

    total_return = summary.get("total_return")
    volatility = summary.get("volatility")
    sample_count = stats.get("sample_count", 0)
    if not sample_count:
        return "当前数据不足以形成可靠的历史相似样本统计。"

    trend_text = "偏强" if total_return is not None and total_return > 0 else "偏弱或震荡"
    vol_text = "波动较高" if volatility is not None and volatility > 0.02 else "波动温和"
    return (
        f"当前窗口呈现{trend_text}结构，{vol_text}。"
        "历史相似片段的统计结果应重点看分布而不是单点均值："
        "次日开高低收的均值、中位数和分位数可以刻画同类形态的典型波动范围；"
        "如果高低价分位跨度很大，说明样本离散度高，单点估计的可信度会下降。"
    )


def format_pct(value: float | int | None) -> str:
    """把小数格式化成百分比文本。"""

    if value is None:
        return "N/A"
    return f"{float(value):.2%}"


def format_number(value: float | int | None) -> str:
    """把数值格式化为四位小数文本。"""

    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


def format_price(value: float | int | None) -> str:
    """格式化价格。"""

    if value is None:
        return "N/A"
    return f"{float(value):.2f}"


def format_tool_context(tool_results: dict[str, Any]) -> list[str]:
    """把工具结果格式化进报告。"""

    if not tool_results:
        return ["- 工具结果：N/A"]
    current_time = tool_results.get("current_time") or {}
    calculator = tool_results.get("calculator") or {}
    return [
        (
            "- 本地时间："
            f"{current_time.get('local_time', 'N/A')} "
            f"({current_time.get('local_timezone', 'N/A')}, "
            f"UTC{format_utc_offset(current_time.get('local_utc_offset'))})"
        ),
        (
            "- 北京时间："
            f"{current_time.get('beijing_time', 'N/A')} "
            f"({current_time.get('beijing_timezone', 'Asia/Shanghai')}, "
            f"UTC{format_utc_offset(current_time.get('beijing_utc_offset'))})"
        ),
        (
            "- 计算器："
            f"{calculator.get('expression', 'N/A')} = "
            f"{format_number(calculator.get('result'))}"
        ),
    ]


def format_utc_offset(value: str | None) -> str:
    """把 +0300 格式化为 +03:00。"""

    if not value:
        return "N/A"
    if len(value) == 5:
        return f"{value[:3]}:{value[3:]}"
    return value


def format_estimated_price(
    current_close: float | int | None,
    move: float | int | None,
) -> str:
    """把次日相对变化换算为当前股票价格。"""

    if current_close is None or move is None:
        return "N/A"
    return f"{float(current_close) * (1 + float(move)):.2f}"


def bounded_price_interval(
    current_close: float | int | None,
    center_move: float | int | None,
    low_move: float | int | None,
    high_move: float | int | None,
    max_width: float = MAX_OHLC_INTERVAL_WIDTH,
) -> str:
    """把历史分位换算为受控价格区间，宽度最多 max_width。"""

    if current_close is None:
        return "N/A"
    base = float(current_close)
    center = price_from_move(base, center_move)
    if center is None:
        return "N/A"
    raw_low = price_from_move(base, low_move)
    raw_high = price_from_move(base, high_move)
    if raw_low is None or raw_high is None:
        low = center - max_width / 2
        high = center + max_width / 2
    else:
        low = min(raw_low, raw_high)
        high = max(raw_low, raw_high)
        if high - low > max_width:
            low = center - max_width / 2
            high = center + max_width / 2
    low_display = round(max(low, 0.0), 2)
    high_display = round(max(high, 0.0), 2)
    if high_display - low_display > max_width:
        center_display = round(max(center, 0.0), 2)
        low_display = round(max(center_display - 0.01, 0.0), 2)
        high_display = round(center_display + 0.01, 2)
    return f"{low_display:.2f}~{high_display:.2f}"


def price_from_move(base: float, move: float | int | None) -> float | None:
    """把相对变化换算成价格。"""

    if move is None:
        return None
    return base * (1 + float(move))


def format_hierarchy_segments(match: dict[str, Any]) -> str:
    """格式化层级窗口片段摘要。"""

    segments = match.get("hierarchy_segments") or {}
    if not segments:
        return ""
    parts = []
    for window in sorted((int(item) for item in segments.keys()), reverse=True):
        segment = segments[str(window)]
        parts.append(
            f"{window}日{segment.get('start_date')}~{segment.get('end_date')}"
            f"({float(segment.get('similarity', 0.0)):.4f})"
        )
    return "层级窗口 " + " / ".join(parts) + "；"
