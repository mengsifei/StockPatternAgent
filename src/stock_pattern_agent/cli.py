"""Command line interface."""

from __future__ import annotations

import json
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console

from stock_pattern_agent.graph import StockPatternAgent
from stock_pattern_agent.state import MetricName

app = typer.Typer(help="StockPatternAgent: LangGraph 股票相似走势研究 Agent")
console = Console()


@app.command()
def analyze(
    query: Annotated[str, typer.Option("--query", "-q", help="用户查询或选股规则")] = "",
    ts_code: Annotated[str | None, typer.Option("--ts-code", help="股票代码，如 000001.SZ")] = None,
    start_date: Annotated[
        str | None,
        typer.Option("--start-date", help="开始日期 YYYYMMDD"),
    ] = None,
    end_date: Annotated[str | None, typer.Option("--end-date", help="结束日期 YYYYMMDD")] = None,
    lookback_window: Annotated[
        int | None,
        typer.Option("--lookback-window", help="当前走势窗口"),
    ] = None,
    history_window: Annotated[int | None, typer.Option("--history-window", help="历史窗口")] = None,
    top_k: Annotated[int | None, typer.Option("--top-k", help="相似片段数量")] = None,
    metric: Annotated[
        MetricName,
        typer.Option("--metric", help="cosine 或 correlation"),
    ] = "cosine",
    json_output: Annotated[bool, typer.Option("--json", help="输出 JSON 摘要")] = False,
    trace: Annotated[
        bool,
        typer.Option("--trace/--no-trace", help="写出 logs/run-* 流程日志"),
    ] = True,
    trace_dir: Annotated[str, typer.Option("--trace-dir", help="trace 日志根目录")] = "logs",
    trace_stdout: Annotated[
        bool,
        typer.Option("--trace-stdout/--no-trace-stdout", help="是否在终端打印每一步"),
    ] = True,
) -> None:
    """运行股票相似走势分析，并输出 Markdown 报告或 JSON 摘要。"""

    load_dotenv()
    agent = StockPatternAgent.from_env()
    result = agent.run(
        query=query,
        ts_code=ts_code,
        start_date=start_date,
        end_date=end_date,
        lookback_window=lookback_window,
        history_window=history_window,
        top_k=top_k,
        metric=metric,
        trace=trace,
        trace_dir=trace_dir,
        trace_stdout=trace_stdout,
    )
    if json_output:
        console.print_json(
            json.dumps(
                {
                    "trace_dir": result.get("trace_dir", ""),
                    "tool_results": result.get("tool_results", {}),
                    "selected_stocks": result.get("selected_stocks", []),
                    "tushare_api_plan": result.get("tushare_catalog_summary", []),
                    "dynamic_data_summary": result.get("dynamic_data_summary", {}),
                    "performance_stats": result.get("performance_stats", {}),
                    "errors": result.get("errors", []),
                    "final_report": result.get("final_report", ""),
                },
                ensure_ascii=False,
            )
        )
        return
    if result.get("trace_dir"):
        console.print(f"[trace] logs: {result['trace_dir']}")
    console.print(result.get("final_report") or result.get("analysis_report") or "")


if __name__ == "__main__":
    app()
