"""基于 Tushare catalog 的数据接口规划。"""

from __future__ import annotations

from typing import Any

from stock_pattern_agent.data.tushare_catalog import (
    EmbeddingProvider,
    TushareApiSpec,
    TushareCatalog,
    build_embedding_provider,
)

CORE_APIS = ("daily", "daily_basic")


def plan_tushare_apis(
    user_query: str,
    catalog: TushareCatalog,
    ts_code: str | None,
    start_date: str,
    end_date: str,
    top_k: int = 8,
    retrieval_mode: str = "hybrid",
    embedding_model: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    keyword_weight: float = 0.55,
    embedding_weight: float = 0.45,
    embedding_local_files_only: bool = True,
    embedding_candidate_count: int = 16,
) -> list[dict[str, Any]]:
    """根据用户问题和 catalog 选择需要调用的 Tushare API。"""

    planned: dict[str, dict[str, Any]] = {}
    for api_name in CORE_APIS:
        spec = catalog.get(api_name)
        if spec is not None:
            plan = make_api_plan(
                spec,
                ts_code=ts_code,
                start_date=start_date,
                end_date=end_date,
                reason="核心价格形态分析需要日线行情和每日指标。",
            )
            if plan is not None:
                planned[api_name] = plan

    provider = embedding_provider
    embedding_status: dict[str, Any] = {}
    if provider is None:
        provider, embedding_status = build_embedding_provider(
            retrieval_mode,
            embedding_model,
            local_files_only=embedding_local_files_only,
        )

    for result in catalog.search_with_scores(
        user_query,
        top_k=top_k,
        mode=retrieval_mode,
        embedding_provider=provider,
        keyword_weight=keyword_weight,
        embedding_weight=embedding_weight,
        embedding_candidate_count=embedding_candidate_count,
    ):
        spec = result.spec
        if spec.api_name in planned:
            continue
        plan = make_api_plan(
            spec,
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date,
            reason=f"API catalog 检索命中「{spec.title}」：{result.reason()}",
        )
        if plan is not None:
            plan["retrieval"] = {
                **result.to_summary(),
                "embedding_status": embedding_status,
            }
            planned[spec.api_name] = plan

    return list(planned.values())


def make_api_plan(
    spec: TushareApiSpec,
    ts_code: str | None,
    start_date: str,
    end_date: str,
    reason: str,
) -> dict[str, Any] | None:
    """为单个 API 生成可执行参数和字段列表。"""

    params: dict[str, Any] = {}
    if "ts_code" in spec.params:
        if spec.api_name in {"index_daily", "index_dailybasic"}:
            params["ts_code"] = "000001.SH"
        elif ts_code:
            params["ts_code"] = ts_code
    if "start_date" in spec.params:
        params["start_date"] = start_date
    if "end_date" in spec.params:
        params["end_date"] = end_date
    if "exchange" in spec.params and spec.api_name in {"stock_basic", "trade_cal"}:
        params["exchange"] = ""
    if "list_status" in spec.params:
        params["list_status"] = "L"
    if "is_new" in spec.params:
        params["is_new"] = "Y"

    missing_required = [
        param
        for param in spec.required_params
        if param not in params or params[param] in ("", None)
    ]
    if missing_required:
        return None

    fields = choose_fields(spec)
    return {
        "api_name": spec.api_name,
        "title": spec.title,
        "reason": reason,
        "params": params,
        "fields": fields,
    }


def choose_fields(spec: TushareApiSpec, max_fields: int = 24) -> list[str]:
    """选择字段白名单，避免动态接口默认返回过宽数据。"""

    names = spec.field_names
    if not names:
        return []
    priority = [
        "ts_code",
        "trade_date",
        "ann_date",
        "end_date",
        "name",
        "industry",
        "open",
        "high",
        "low",
        "close",
        "pct_chg",
        "vol",
        "amount",
    ]
    selected = [name for name in priority if name in names]
    for name in names:
        if name not in selected:
            selected.append(name)
        if len(selected) >= max_fields:
            break
    return selected


def summarize_api_plan(plans: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    """生成可放入报告或 JSON 输出的精简 API 计划摘要。"""

    summary = []
    for plan in plans:
        if not plan or "api_name" not in plan:
            continue
        summary.append(
            {
                "api_name": plan["api_name"],
                "title": plan.get("title", plan["api_name"]),
                "reason": plan.get("reason", ""),
                "fields": plan.get("fields", []),
                "retrieval": plan.get("retrieval", {}),
            }
        )
    return summary
