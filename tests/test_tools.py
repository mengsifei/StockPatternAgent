from __future__ import annotations

import pytest

from stock_pattern_agent.tools import calculator_tool, current_time_tool


def test_current_time_tool_returns_local_and_beijing_time() -> None:
    result = current_time_tool("Europe/Moscow")

    assert result["local_timezone"] == "Europe/Moscow"
    assert result["beijing_timezone"] == "Asia/Shanghai"
    assert result["local_time"]
    assert result["beijing_time"]


def test_calculator_tool_evaluates_basic_math() -> None:
    result = calculator_tool("0.03 / 2")

    assert result["result"] == pytest.approx(0.015)


def test_calculator_tool_rejects_names() -> None:
    with pytest.raises(ValueError):
        calculator_tool("__import__('os').system('echo unsafe')")
