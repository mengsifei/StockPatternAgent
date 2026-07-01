"""Agent 内置工具：时间和安全计算器。"""

from __future__ import annotations

import ast
import operator
import os
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

BEIJING_TZ = "Asia/Shanghai"


def current_time_tool(local_tz: str | None = None) -> dict[str, Any]:
    """返回当前本地时间、北京时间、UTC 时间和时区偏移。"""

    requested_local_tz = local_tz or os.getenv("SPA_LOCAL_TIMEZONE") or os.getenv("TZ")
    beijing_zone = ZoneInfo(BEIJING_TZ)
    now_utc = datetime.now(ZoneInfo("UTC"))
    if requested_local_tz:
        try:
            local_zone = ZoneInfo(requested_local_tz)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown timezone: {requested_local_tz}") from exc
        local_now = now_utc.astimezone(local_zone)
        resolved_local_tz = requested_local_tz
    else:
        local_now = now_utc.astimezone()
        resolved_local_tz = getattr(local_now.tzinfo, "key", None) or local_now.tzname()
        resolved_local_tz = resolved_local_tz or "local"
    beijing_now = now_utc.astimezone(beijing_zone)
    return {
        "local_timezone": resolved_local_tz,
        "local_time": local_now.isoformat(timespec="seconds"),
        "local_utc_offset": local_now.strftime("%z"),
        "beijing_timezone": BEIJING_TZ,
        "beijing_time": beijing_now.isoformat(timespec="seconds"),
        "beijing_utc_offset": beijing_now.strftime("%z"),
        "utc_time": now_utc.isoformat(timespec="seconds"),
    }


def calculator_tool(expression: str) -> dict[str, Any]:
    """安全计算一个只包含数字和基础四则运算的表达式。"""

    result = evaluate_expression(expression)
    return {
        "expression": expression,
        "result": result,
    }


def default_tool_results() -> dict[str, Any]:
    """运行每次分析都需要的基础工具。"""

    return {
        "current_time": current_time_tool(),
        "calculator": calculator_tool("0.03 / 2"),
        "ohlc_price_interval_rule": {
            "max_width": 0.03,
            "half_width": 0.015,
            "unit": "元",
            "description": "次日 OHLC 展示区间宽度最多 0.03 元。",
        },
    }


def evaluate_expression(expression: str) -> float:
    """用 AST 白名单执行安全算术表达式。"""

    tree = ast.parse(expression, mode="eval")
    return float(_eval_node(tree.body))


def _eval_node(node: ast.AST) -> float:
    """递归求值 AST 节点，仅允许基础数字运算。"""

    binary_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
    }
    unary_ops = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
        return float(binary_ops[type(node.op)](_eval_node(node.left), _eval_node(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
        return float(unary_ops[type(node.op)](_eval_node(node.operand)))
    raise ValueError(f"Unsupported calculator expression: {ast.dump(node)}")
