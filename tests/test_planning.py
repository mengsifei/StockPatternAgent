from __future__ import annotations

from stock_pattern_agent.data.tushare_catalog import TushareCatalog
from stock_pattern_agent.planning import plan_tushare_apis, summarize_api_plan


def test_plan_tushare_apis_selects_dynamic_api() -> None:
    catalog = TushareCatalog.built_in()

    plans = plan_tushare_apis(
        "分析资金流向和财务质量",
        catalog=catalog,
        ts_code="000001.SZ",
        start_date="20260101",
        end_date="20260331",
        retrieval_mode="keyword",
    )

    api_names = {plan["api_name"] for plan in plans}
    assert "daily" in api_names
    assert "daily_basic" in api_names
    assert "moneyflow" in api_names
    assert "fina_indicator" in api_names


def test_plan_tushare_apis_skips_unready_api_without_ts_code() -> None:
    catalog = TushareCatalog.built_in()

    plans = plan_tushare_apis(
        "找最近走势类似、成交额较高、换手活跃的股票",
        catalog=catalog,
        ts_code=None,
        start_date="20240101",
        end_date="20260626",
        retrieval_mode="keyword",
    )
    summary = summarize_api_plan([*plans, None])

    assert all(plan is not None for plan in plans)
    assert all(item["api_name"] for item in summary)


def test_plan_tushare_apis_includes_retrieval_scores() -> None:
    catalog = TushareCatalog.built_in()

    plans = plan_tushare_apis(
        "分析资金流向",
        catalog=catalog,
        ts_code="000001.SZ",
        start_date="20260101",
        end_date="20260331",
        retrieval_mode="keyword",
    )

    moneyflow = next(plan for plan in plans if plan["api_name"] == "moneyflow")
    assert moneyflow["retrieval"]["keyword_score"] > 0
    assert moneyflow["retrieval"]["retrieval_mode"] == "keyword"
