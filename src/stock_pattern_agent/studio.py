"""LangGraph Studio entrypoint."""

from __future__ import annotations

from dotenv import load_dotenv

from stock_pattern_agent.graph import StockPatternAgent

load_dotenv()

graph = StockPatternAgent.from_env().compile()
