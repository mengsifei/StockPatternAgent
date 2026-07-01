"""Optional LLM report enhancement."""

from __future__ import annotations

import os
from typing import Any

from stock_pattern_agent.config import Settings
from stock_pattern_agent.tracing import trace_event, trace_text


def maybe_generate_llm_report(state: dict[str, Any], settings: Settings) -> str | None:
    """在配置 OPENAI_API_KEY 时调用兼容 OpenAI 的模型生成研究报告。"""

    if not os.getenv("OPENAI_API_KEY"):
        return None

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        return None

    model = ChatOpenAI(model=settings.llm_model, temperature=0.2)
    prompt = build_llm_prompt(state)
    trace_text(state, "llm_prompt.txt", prompt)
    trace_event(
        state,
        step="generate_report.llm",
        message="已构建并写出给 LLM 的 prompt",
        payload={
            "model": settings.llm_model,
            "prompt_chars": len(prompt),
            "prompt_artifact": "llm_prompt.txt",
        },
        files=[
            "src/stock_pattern_agent/llm.py",
            "src/stock_pattern_agent/graph.py",
        ],
    )
    response = model.invoke(
        [
            (
                "system",
                "你是谨慎的股票研究助手。只做历史样本统计解释，不给买卖建议。",
            ),
            ("user", prompt),
        ]
    )
    return str(response.content)


def build_llm_prompt(state: dict[str, Any]) -> str:
    """把结构化 state 压缩为 LLM 报告生成提示词。"""

    selected = state.get("selected_stocks") or []
    target = selected[0] if selected else {"ts_code": state.get("ts_code")}
    return f"""
请基于以下结构化数据生成中文股票相似走势研究报告。

要求：
1. 解释当前走势与历史相似片段的共同点和差异。
2. 明确列出最相似片段对应的股票、结束日，以及 9/5/3/1 等层级窗口的相似分数和原因。
3. 只基于历史相似样本估计次日开盘、最高、最低、收盘价格区间。
4. 每个 OHLC 价格区间宽度最多 0.03 元；如果历史分位跨度更大，
   只能写受控展示区间，并说明这是展示约束。
5. 不输出确定性买入、卖出、持有、仓位建议。
6. 明确说明这是研究分析，不代表未来预测。

目标股票：
{target}

Tushare 接口规划：
{state.get("tushare_catalog_summary", [])}

动态补充数据摘要：
{summarize_dynamic_data(state)}

工具结果：
{state.get("tool_results", {})}

当前窗口特征：
{state.get("query_feature", {}).get("summary", {})}

层级窗口：
{state.get("hierarchy_windows", [])}

相似片段 Top 10：
{state.get("similar_patterns", [])[:10]}

次日开高低收统计：
{state.get("performance_stats", {})}
    """.strip()


def summarize_dynamic_data(state: dict[str, Any]) -> dict[str, Any]:
    """提取动态 Tushare 数据的行数和列名，避免把完整表塞进 prompt。"""

    if state.get("dynamic_data_summary"):
        return state["dynamic_data_summary"]
    dynamic = (state.get("market_data") or {}).get("dynamic") or {}
    return {
        api_name: {
            "row_count": payload.get("row_count"),
            "columns": payload.get("columns", []),
        }
        for api_name, payload in dynamic.items()
    }
