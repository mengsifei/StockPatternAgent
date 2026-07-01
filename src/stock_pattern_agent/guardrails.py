"""Research-only guardrails."""

from __future__ import annotations

from typing import Any

RISK_NOTES = [
    "本报告仅用于研究分析，不构成投资建议或收益承诺。",
    "历史相似走势不代表未来会重复，需结合市场环境、行业变化、流动性和事件风险判断。",
    "系统不会给出确定性买入、卖出、持有或仓位指令。",
]

BLOCKED_PHRASES = [
    "必须买入",
    "立即买入",
    "满仓",
    " guaranteed ",
    "sure profit",
]


def apply_risk_guardrail(
    report: str,
    extra_notes: list[str] | None = None,
) -> tuple[str, list[str]]:
    """给报告追加风险提示，并标记过度确定性的买卖措辞。"""

    notes = [*RISK_NOTES, *(extra_notes or [])]
    guarded_report = report
    if any(phrase in report for phrase in BLOCKED_PHRASES):
        guarded_report += (
            "\n\n## 风险修正\n"
            "原始分析中包含过度确定性的表达，已按研究用途处理。"
            "请只把统计结果视为历史样本观察。"
        )

    guarded_report += "\n\n## 风险提示\n"
    guarded_report += "\n".join(f"- {note}" for note in notes)
    return guarded_report, notes


def guardrail_node_payload(state: dict[str, Any]) -> dict[str, Any]:
    """从 LangGraph state 读取报告并返回风控后的节点输出。"""

    final_report, notes = apply_risk_guardrail(
        state.get("analysis_report") or "",
        state.get("guardrail_notes"),
    )
    return {"final_report": final_report, "guardrail_notes": notes}
