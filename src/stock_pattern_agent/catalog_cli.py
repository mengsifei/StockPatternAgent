"""Tushare catalog 管理命令。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console

from stock_pattern_agent.config import Settings
from stock_pattern_agent.data.tushare_catalog import (
    DEFAULT_TUSHARE_SKILL_INDEX_URL,
    TushareCatalog,
    build_embedding_provider,
    default_catalog_path,
    refresh_catalog_from_skill_markdown,
    refresh_catalog_from_url,
)
from stock_pattern_agent.planning import plan_tushare_apis, summarize_api_plan

app = typer.Typer(help="管理 Tushare API catalog")
console = Console()


@app.command()
def refresh(
    source_url: Annotated[
        str | None,
        typer.Option("--source-url", help="包含 apis 列表的 JSON URL 或 file URL"),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option("--output-path", help="保存 catalog 的路径"),
    ] = None,
) -> None:
    """刷新 Tushare API catalog；无 URL 时保存内置 seed catalog。"""

    path = output_path or default_catalog_path()
    if source_url:
        try:
            catalog = refresh_catalog_from_url(source_url, path)
        except Exception as exc:
            console.print(f"刷新失败：{exc}")
            raise typer.Exit(1) from exc
        console.print(f"已从 {source_url} 刷新 {len(catalog.apis)} 个接口到 {path}")
        return

    catalog = TushareCatalog.built_in()
    catalog.save(path)
    console.print(f"已保存内置 seed catalog：{len(catalog.apis)} 个接口到 {path}")


@app.command("refresh-from-skill")
def refresh_from_skill(
    index_url: Annotated[
        str,
        typer.Option("--index-url", help="tushare-data references/数据接口.md 的 URL"),
    ] = DEFAULT_TUSHARE_SKILL_INDEX_URL,
    output_path: Annotated[
        Path | None,
        typer.Option("--output-path", help="保存 catalog 的路径"),
    ] = None,
    include_docs: Annotated[
        bool,
        typer.Option("--include-docs/--index-only", help="是否继续读取每个接口文档补字段"),
    ] = True,
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="只导入前 N 个接口，调试时使用"),
    ] = None,
) -> None:
    """从 waditu/tushare-data 的 Markdown Skill 文档刷新 catalog。"""

    path = output_path or default_catalog_path()
    try:
        catalog = refresh_catalog_from_skill_markdown(
            index_url=index_url,
            output_path=path,
            include_docs=include_docs,
            limit=limit,
        )
    except Exception as exc:
        console.print(f"刷新失败：{exc}")
        raise typer.Exit(1) from exc
    mode = "索引+接口文档" if include_docs else "仅索引"
    console.print(f"已从 Tushare Skill Markdown 刷新 {len(catalog.apis)} 个接口到 {path} ({mode})")


@app.command()
def search(
    query: str,
    top_k: int = 8,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="keyword、embedding 或 hybrid"),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="输出 JSON")] = False,
) -> None:
    """在本地 Tushare catalog 中检索接口。"""

    load_dotenv()
    settings = Settings.from_env()
    catalog = TushareCatalog.load()
    resolved_mode = mode or settings.api_retrieval_mode
    provider, embedding_status = build_embedding_provider(
        resolved_mode,
        settings.api_embedding_model,
        local_files_only=settings.api_embedding_local_files_only,
    )
    results = catalog.search_with_scores(
        query,
        top_k=top_k,
        mode=resolved_mode,
        embedding_provider=provider,
        keyword_weight=settings.api_keyword_weight,
        embedding_weight=settings.api_embedding_weight,
        embedding_candidate_count=settings.api_embedding_candidate_count,
    )
    payload = {
        "query": query,
        "mode": resolved_mode,
        "embedding_status": embedding_status,
        "results": [result.to_summary() for result in results],
    }
    if json_output:
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return
    console.print(f"mode={resolved_mode} embedding={embedding_status}")
    for result in results:
        spec = result.spec
        console.print(
            f"{spec.api_name} - {spec.title} | "
            f"hybrid={result.hybrid_score:.4f} "
            f"keyword={result.keyword_score:.4f} "
            f"embedding={format_optional_score(result.embedding_score)}"
        )
        console.print(f"  {spec.description}")


@app.command()
def plan(
    query: Annotated[str, typer.Option("--query", "-q", help="用户查询或分析意图")],
    ts_code: Annotated[str | None, typer.Option("--ts-code", help="股票代码")] = None,
    start_date: Annotated[str, typer.Option("--start-date", help="开始日期 YYYYMMDD")] = "20240101",
    end_date: Annotated[str, typer.Option("--end-date", help="结束日期 YYYYMMDD")] = "20260626",
    top_k: Annotated[int, typer.Option("--top-k", help="动态 API 候选数量")] = 8,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="keyword、embedding 或 hybrid"),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="输出 JSON")] = False,
) -> None:
    """只执行 API 选择和调用计划生成，用于 debug 选 API。"""

    load_dotenv()
    settings = Settings.from_env()
    catalog = TushareCatalog.load()
    resolved_mode = mode or settings.api_retrieval_mode
    plans = plan_tushare_apis(
        query,
        catalog=catalog,
        ts_code=ts_code,
        start_date=start_date,
        end_date=end_date,
        top_k=top_k,
        retrieval_mode=resolved_mode,
        embedding_model=settings.api_embedding_model,
        keyword_weight=settings.api_keyword_weight,
        embedding_weight=settings.api_embedding_weight,
        embedding_local_files_only=settings.api_embedding_local_files_only,
        embedding_candidate_count=settings.api_embedding_candidate_count,
    )
    payload = {
        "query": query,
        "mode": resolved_mode,
        "ts_code": ts_code,
        "start_date": start_date,
        "end_date": end_date,
        "plans": summarize_api_plan(plans),
    }
    if json_output:
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return
    for item in payload["plans"]:
        retrieval = item.get("retrieval") or {}
        console.print(f"{item['api_name']} - {item['title']}")
        console.print(f"  reason: {item['reason']}")
        if retrieval:
            console.print(
                "  score: "
                f"hybrid={retrieval.get('hybrid_score'):.4f} "
                f"keyword={retrieval.get('keyword_score'):.4f} "
                f"embedding={format_optional_score(retrieval.get('embedding_score'))}"
            )
        console.print(f"  fields: {', '.join(item.get('fields') or [])}")


def format_optional_score(value: float | None) -> str:
    """格式化可选分数。"""

    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


if __name__ == "__main__":
    app()
