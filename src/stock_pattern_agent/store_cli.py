"""离线历史走势窗口库管理命令。"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console

from stock_pattern_agent.config import Settings
from stock_pattern_agent.data.tushare_client import TushareClient
from stock_pattern_agent.graph import normalize_date
from stock_pattern_agent.pattern_store import PatternStore, build_pattern_store

app = typer.Typer(help="构建和查看 StockPatternAgent 离线走势库")
console = Console()


@app.command()
def build(
    start_date: Annotated[str, typer.Option("--start-date", help="开始日期 YYYYMMDD")],
    end_date: Annotated[str, typer.Option("--end-date", help="结束日期 YYYYMMDD")],
    store_path: Annotated[
        Path | None,
        typer.Option("--store-path", help="SQLite 离线库路径"),
    ] = None,
    windows: Annotated[
        str | None,
        typer.Option("--windows", help="逗号分隔窗口，例如 1,3,5,6,9"),
    ] = None,
    stock_limit: Annotated[
        int | None,
        typer.Option("--stock-limit", help="只处理前 N 只股票，调试用；正式构建不要设置"),
    ] = None,
    chunk_mode: Annotated[
        str | None,
        typer.Option("--chunk-mode", help="fixed 或 czsc"),
    ] = None,
    reset: Annotated[
        bool,
        typer.Option("--reset/--append", help="构建前是否清空旧库"),
    ] = True,
) -> None:
    """拉取全市场历史数据，生成离线相似走势检索库。"""

    load_dotenv()
    settings = Settings.from_env()
    output = store_path or Path(settings.pattern_store_path)
    parsed_windows = parse_windows(windows) if windows else settings.pattern_windows
    mode = chunk_mode or settings.pattern_chunk_mode
    stats = build_pattern_store(
        data_client=TushareClient.from_settings(settings),
        store_path=output,
        start_date=normalize_date(start_date),
        end_date=normalize_date(end_date),
        windows=parsed_windows,
        stock_limit=stock_limit,
        chunk_mode=mode,
        reset=reset,
    )
    console.print_json(data=stats)


@app.command()
def stats(
    store_path: Annotated[
        Path | None,
        typer.Option("--store-path", help="SQLite 离线库路径"),
    ] = None,
) -> None:
    """查看离线走势库规模。"""

    load_dotenv()
    settings = Settings.from_env()
    path = store_path or Path(settings.pattern_store_path)
    console.print_json(data=PatternStore(path).stats())


@app.command()
def sample(
    store_path: Annotated[
        Path | None,
        typer.Option("--store-path", help="SQLite 离线库路径"),
    ] = None,
    window: Annotated[int | None, typer.Option("--window", help="只看指定窗口")] = None,
    limit: Annotated[int, typer.Option("--limit", help="返回样本数")] = 5,
) -> None:
    """查看 patterns 表中的少量样本记录。"""

    load_dotenv()
    settings = Settings.from_env()
    path = store_path or Path(settings.pattern_store_path)
    console.print_json(data=PatternStore(path).sample(limit=limit, window=window))


def parse_windows(value: str) -> tuple[int, ...]:
    """解析命令行窗口参数。"""

    windows = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not windows:
        raise typer.BadParameter("windows cannot be empty")
    invalid = [window for window in windows if window < 1]
    if invalid:
        raise typer.BadParameter(f"windows must be >= 1: {invalid}")
    return windows


if __name__ == "__main__":
    app()
