"""LangGraph workflow for StockPatternAgent."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from stock_pattern_agent.config import Settings
from stock_pattern_agent.data.tushare_catalog import TushareCatalog, default_catalog_path
from stock_pattern_agent.data.tushare_client import TushareClient
from stock_pattern_agent.features import (
    build_historical_windows,
    build_query_feature,
    compute_next_day_ohlc,
    prepare_price_frame,
)
from stock_pattern_agent.guardrails import guardrail_node_payload
from stock_pattern_agent.llm import maybe_generate_llm_report
from stock_pattern_agent.pattern_store import PatternStore
from stock_pattern_agent.planning import plan_tushare_apis, summarize_api_plan
from stock_pattern_agent.reporting import build_template_report
from stock_pattern_agent.retrieval import retrieve_hierarchical_patterns
from stock_pattern_agent.screening import (
    parse_screening_rule,
    select_stocks_from_market_snapshot,
)
from stock_pattern_agent.state import AgentState, MetricName
from stock_pattern_agent.statistics import summarize_performance
from stock_pattern_agent.tools import default_tool_results
from stock_pattern_agent.tracing import (
    create_trace_run,
    trace_dataframe_summary,
    trace_event,
    trace_graph_artifacts,
    trace_text,
)


@dataclass
class StockPatternAgent:
    """股票相似走势分析 Agent，负责组装并执行 LangGraph 工作流。"""

    settings: Settings
    data_client: TushareClient

    @classmethod
    def from_env(cls) -> StockPatternAgent:
        """从环境变量创建 Agent。"""

        settings = Settings.from_env()
        return cls(settings=settings, data_client=TushareClient.from_settings(settings))

    def compile(self):
        """编译 LangGraph 状态流。"""

        from langgraph.graph import END, StateGraph

        workflow = StateGraph(AgentState)
        workflow.add_node("parse_intent", self.parse_intent_node)
        workflow.add_node("run_tools", self.run_tools_node)
        workflow.add_node("plan_tushare_apis", self.plan_tushare_apis_node)
        workflow.add_node("select_stocks", self.select_stocks_node)
        workflow.add_node("fetch_data", self.fetch_data_node)
        workflow.add_node("parse_dynamic_data", self.parse_dynamic_data_node)
        workflow.add_node("build_features", self.build_features_node)
        workflow.add_node("retrieve_patterns", self.retrieve_patterns_node)
        workflow.add_node("compute_statistics", self.compute_statistics_node)
        workflow.add_node("generate_report", self.generate_report_node)
        workflow.add_node("risk_guardrail", self.risk_guardrail_node)

        workflow.set_entry_point("parse_intent")
        workflow.add_edge("parse_intent", "run_tools")
        workflow.add_edge("run_tools", "plan_tushare_apis")
        workflow.add_edge("plan_tushare_apis", "select_stocks")
        workflow.add_edge("select_stocks", "fetch_data")
        workflow.add_edge("fetch_data", "parse_dynamic_data")
        workflow.add_edge("parse_dynamic_data", "build_features")
        workflow.add_edge("build_features", "retrieve_patterns")
        workflow.add_edge("retrieve_patterns", "compute_statistics")
        workflow.add_edge("compute_statistics", "generate_report")
        workflow.add_edge("generate_report", "risk_guardrail")
        workflow.add_edge("risk_guardrail", END)
        return workflow.compile()

    def run(
        self,
        query: str = "",
        ts_code: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        lookback_window: int | None = None,
        history_window: int | None = None,
        top_k: int | None = None,
        metric: MetricName = "cosine",
        trace: bool = False,
        trace_dir: str = "logs",
        trace_stdout: bool = False,
    ) -> AgentState:
        """执行一次股票研究流程，并返回最终 state。"""

        app = self.compile()
        today = date.today()
        trace_run_dir = None
        if trace:
            trace_run_dir = create_trace_run(
                trace_dir,
                {
                    "query": query,
                    "ts_code": normalize_ts_code(ts_code) if ts_code else None,
                    "start_date": start_date,
                    "end_date": end_date,
                    "lookback_window": lookback_window or self.settings.lookback_window,
                    "history_window": history_window or self.settings.history_window,
                    "top_k": top_k or self.settings.top_k,
                    "metric": metric,
                    "pattern_store_path": self.settings.pattern_store_path,
                },
            )
        state: AgentState = {
            "trace_dir": trace_run_dir or "",
            "trace_stdout": trace_stdout,
            "lookback_window_user_provided": lookback_window is not None,
            "history_window_user_provided": history_window is not None,
            "user_query": query,
            "ts_code": normalize_ts_code(ts_code) if ts_code else None,
            "start_date": normalize_date(
                start_date or (today - timedelta(days=730)).strftime("%Y%m%d")
            ),
            "end_date": normalize_date(end_date or today.strftime("%Y%m%d")),
            "lookback_window": lookback_window or self.settings.lookback_window,
            "history_window": history_window or self.settings.history_window,
            "top_k": top_k or self.settings.top_k,
            "metric": metric,
            "errors": [],
        }
        trace_event(
            state,
            step="run",
            message="初始化 LangGraph state",
            payload=state,
            files=["src/stock_pattern_agent/graph.py", "src/stock_pattern_agent/cli.py"],
        )
        trace_graph_artifacts(state, app)
        return app.invoke(state)

    def parse_intent_node(self, state: AgentState) -> dict[str, Any]:
        """解析用户意图和基础参数，并生成规则选股条件。"""

        errors = list(state.get("errors") or [])
        parsed_query_window = parse_recent_window(state.get("user_query", ""))
        lookback = int(state.get("lookback_window") or self.settings.lookback_window)
        if parsed_query_window and not state.get("lookback_window_user_provided"):
            lookback = parsed_query_window
        history = int(state.get("history_window") or self.settings.history_window)
        if not state.get("history_window_user_provided"):
            history = lookback
        if lookback != history:
            errors.append(
                "初版要求 lookback_window 与 history_window 相同，"
                f"当前为 {lookback} 与 {history}。"
            )
        if lookback < 1:
            errors.append("lookback_window must be at least 1.")

        rule = parse_screening_rule(
            state.get("user_query", ""),
            int(self.settings.screen_limit),
            min_amount=self.settings.screen_min_amount,
            min_turnover_rate=self.settings.screen_min_turnover_rate,
            min_abs_pct_chg=self.settings.screen_min_abs_pct_chg,
        )
        if state.get("ts_code"):
            rule["ts_codes"] = [state["ts_code"]]
        trace_event(
            state,
            step="parse_intent",
            message="解析用户输入、校验窗口参数并生成筛选规则",
            payload={
                "query": state.get("user_query", ""),
                "ts_code": state.get("ts_code"),
                "lookback_window": lookback,
                "history_window": history,
                "parsed_query_window": parsed_query_window,
                "screening_rule": rule,
                "errors": errors,
            },
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/screening.py",
                "src/stock_pattern_agent/config.py",
            ],
        )
        return {
            "screening_rule": rule,
            "lookback_window": lookback,
            "history_window": history,
            "top_k": int(state.get("top_k") or self.settings.top_k),
            "errors": errors,
        }

    def plan_tushare_apis_node(self, state: AgentState) -> dict[str, Any]:
        """从 Tushare catalog 检索并规划本次分析可能需要的接口。"""

        if state.get("errors"):
            trace_event(
                state,
                step="plan_tushare_apis",
                message="存在前置错误，跳过 Tushare API 规划",
                payload={"errors": state.get("errors", [])},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {}
        catalog_path = default_catalog_path()
        catalog = TushareCatalog.load()
        plans = plan_tushare_apis(
            state.get("user_query", ""),
            catalog=catalog,
            ts_code=state.get("ts_code"),
            start_date=state["start_date"],
            end_date=state["end_date"],
            top_k=8,
            retrieval_mode=self.settings.api_retrieval_mode,
            embedding_model=self.settings.api_embedding_model,
            keyword_weight=self.settings.api_keyword_weight,
            embedding_weight=self.settings.api_embedding_weight,
            embedding_local_files_only=self.settings.api_embedding_local_files_only,
            embedding_candidate_count=self.settings.api_embedding_candidate_count,
        )
        trace_event(
            state,
            step="plan_tushare_apis",
            message="从 catalog 检索并生成 Tushare API 调用计划",
            payload={
                "catalog_path": str(catalog_path),
                "catalog_file_exists": catalog_path.exists(),
                "catalog_api_count": len(catalog.apis),
                "retrieval_mode": self.settings.api_retrieval_mode,
                "embedding_model": self.settings.api_embedding_model,
                "embedding_local_files_only": self.settings.api_embedding_local_files_only,
                "embedding_candidate_count": self.settings.api_embedding_candidate_count,
                "keyword_weight": self.settings.api_keyword_weight,
                "embedding_weight": self.settings.api_embedding_weight,
                "plans": summarize_api_plan(plans),
            },
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/data/tushare_catalog.py",
                "src/stock_pattern_agent/planning.py",
            ],
        )
        return {
            "tushare_api_plan": plans,
            "tushare_catalog_summary": summarize_api_plan(plans),
        }

    def run_tools_node(self, state: AgentState) -> dict[str, Any]:
        """调用内置工具：当前时间和计算器。"""

        tool_results = default_tool_results()
        trace_event(
            state,
            step="run_tools",
            message="已调用内置工具：当前时间和计算器",
            payload=tool_results,
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/tools.py",
            ],
        )
        return {"tool_results": tool_results}

    def select_stocks_node(self, state: AgentState) -> dict[str, Any]:
        """确定本次分析的股票；用户指定代码时跳过规则选股。"""

        if state.get("errors"):
            trace_event(
                state,
                step="select_stocks",
                message="存在前置错误，跳过选股",
                payload={"errors": state.get("errors", [])},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {}
        ts_code = state.get("ts_code")
        if ts_code:
            trace_event(
                state,
                step="select_stocks",
                message="用户已指定股票，跳过全市场初筛",
                payload={"ts_code": ts_code},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {
                "selected_stocks": [
                    {
                        "ts_code": ts_code,
                        "name": ts_code,
                        "industry": None,
                        "score": 1.0,
                        "reason": "用户指定股票",
                    }
                ]
            }

        rule = state["screening_rule"]
        limit = int(rule.get("limit", self.settings.screen_limit))
        try:
            stock_info = self.data_client.stock_basic()
            trade_dates = self.data_client.open_trade_dates(
                start_date=state["start_date"],
                end_date=state["end_date"],
            )
            if not trade_dates:
                screen_date = self.data_client.latest_open_trade_date(
                    start_date=offset_yyyymmdd(state["end_date"], days=-45),
                    end_date=state["end_date"],
                )
                trade_dates = [screen_date]
            else:
                screen_date = trade_dates[-1]
            daily_snapshot = self.data_client.daily_all(screen_date)
            basic_snapshot = self.data_client.daily_basic_all(screen_date)
            if basic_snapshot.empty or "ts_code" not in basic_snapshot.columns:
                snapshot = daily_snapshot
            else:
                snapshot = daily_snapshot.merge(
                    basic_snapshot.drop(columns=["trade_date"], errors="ignore"),
                    on="ts_code",
                    how="left",
                )
            pool_limit = max(self.settings.screen_pool_limit, limit)
            rule_for_pool = dict(rule)
            rule_for_pool["limit"] = pool_limit
            selected_pool = select_stocks_from_market_snapshot(
                snapshot=snapshot,
                stock_info=stock_info,
                rule=rule_for_pool,
            )
            min_history_rows = int(state["lookback_window"]) + 10
            eligible_pool, skipped_short_history = filter_candidates_by_min_trade_history(
                selected_pool,
                stock_info=stock_info,
                trade_dates=trade_dates,
                min_rows=min_history_rows,
            )
            selected = eligible_pool[:limit]
            trace_event(
                state,
                step="select_stocks",
                message="使用全市场最新交易日快照完成初筛",
                payload={
                    "screen_date": screen_date,
                    "stock_basic_rows": len(stock_info),
                    "daily_snapshot_rows": len(daily_snapshot),
                    "daily_basic_snapshot_rows": len(basic_snapshot),
                    "screen_pool_limit": pool_limit,
                    "min_history_rows": min_history_rows,
                    "skipped_short_history": skipped_short_history[:20],
                    "skipped_short_history_count": len(skipped_short_history),
                    "selected": selected,
                    "screening_rule": rule,
                },
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/data/tushare_client.py",
                    "src/stock_pattern_agent/screening.py",
                ],
            )
        except Exception as exc:
            trace_event(
                state,
                step="select_stocks",
                message="全市场初筛失败",
                payload={"error": str(exc), "screening_rule": rule},
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/data/tushare_client.py",
                    "src/stock_pattern_agent/screening.py",
                ],
            )
            return {"errors": [*state.get("errors", []), f"选股失败：{exc}"]}
        if not selected:
            return {"errors": [*state.get("errors", []), "规则选股未找到满足条件的股票。"]}
        return {"selected_stocks": selected}

    def fetch_data_node(self, state: AgentState) -> dict[str, Any]:
        """获取核心行情数据，并按 API 规划补充动态 Tushare 数据。"""

        if state.get("errors"):
            trace_event(
                state,
                step="fetch_data",
                message="存在前置错误，跳过行情获取",
                payload={"errors": state.get("errors", [])},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {}
        selected = state.get("selected_stocks") or []
        ts_codes = [item["ts_code"] for item in selected]
        if not ts_codes:
            return {"errors": [*state.get("errors", []), "没有可分析的股票。"]}
        try:
            frames = self.data_client.load_stock_frames(
                ts_codes,
                state["start_date"],
                state["end_date"],
                include_basic=True,
            )
        except Exception as exc:
            trace_event(
                state,
                step="fetch_data",
                message="核心行情数据获取失败",
                payload={"ts_codes": ts_codes, "error": str(exc)},
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/data/tushare_client.py",
                ],
            )
            return {"errors": [*state.get("errors", []), f"数据获取失败：{exc}"]}

        dynamic_data, dynamic_errors = self.execute_dynamic_tushare_plan(state, ts_codes[0])
        trace_dataframe_summary(
            state,
            step="fetch_data",
            message="已获取核心日线数据，并执行动态 Tushare 计划",
            frames=frames,
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/data/tushare_client.py",
            ],
        )
        trace_event(
            state,
            step="fetch_data",
            message="动态 Tushare 接口执行摘要",
            payload={"dynamic_data": dynamic_data, "dynamic_errors": dynamic_errors},
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/data/tushare_catalog.py",
                "src/stock_pattern_agent/data/tushare_client.py",
            ],
        )
        market_data = {
            "daily": frames,
            "dynamic": dynamic_data,
            "api_plan": state.get("tushare_api_plan", []),
        }
        payload: dict[str, Any] = {"market_data": market_data}
        if dynamic_errors:
            payload["guardrail_notes"] = [
                *state.get("guardrail_notes", []),
                *dynamic_errors,
            ]
        return payload

    def parse_dynamic_data_node(self, state: AgentState) -> dict[str, Any]:
        """解析动态 Tushare 返回数据，生成可调试、可放入 prompt 的摘要。"""

        if state.get("errors"):
            trace_event(
                state,
                step="parse_dynamic_data",
                message="存在前置错误，跳过动态数据解析",
                payload={"errors": state.get("errors", [])},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {}
        dynamic_data = (state.get("market_data") or {}).get("dynamic") or {}
        summary = summarize_dynamic_data_payload(dynamic_data)
        trace_event(
            state,
            step="parse_dynamic_data",
            message="已解析动态 Tushare 数据摘要",
            payload={
                "dynamic_api_count": len(dynamic_data),
                "summary": summary,
            },
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/data/tushare_client.py",
            ],
        )
        return {"dynamic_data_summary": summary}

    def build_features_node(self, state: AgentState) -> dict[str, Any]:
        """把目标股票行情转成 query 特征和历史滑动窗口特征。"""

        if state.get("errors"):
            trace_event(
                state,
                step="build_features",
                message="存在前置错误，跳过特征构建",
                payload={"errors": state.get("errors", [])},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {}
        frames = state.get("market_data", {}).get("daily", {})
        selected = state.get("selected_stocks") or []
        if not selected:
            return {"errors": [*state.get("errors", []), "没有选中的目标股票。"]}
        target_code = selected[0]["ts_code"]
        reordered_selected = selected
        guardrail_notes = list(state.get("guardrail_notes", []))
        try:
            lookback = int(state["lookback_window"])
            target_stock, query_feature, skipped_targets = choose_target_with_enough_history(
                selected=selected,
                frames=frames,
                lookback=lookback,
                min_rows=lookback + 10 if not state.get("ts_code") else lookback,
            )
            target_code = target_stock["ts_code"]
            reordered_selected = reorder_selected_stocks(selected, target_code)
            hierarchy_windows = build_hierarchy_windows(lookback)
            target_frame = frames[target_code]
            query_features = build_query_features(target_frame, target_code, hierarchy_windows)
            query_feature = query_features[lookback]
            if skipped_targets:
                guardrail_notes.append(
                    "已跳过历史数据不足的候选股票："
                    + "；".join(
                        f"{item['ts_code']}({item['rows']}行，需要{item['min_rows']}行)"
                        for item in skipped_targets[:5]
                    )
                )
            store = PatternStore(self.settings.pattern_store_path)
            store_has_hierarchy = all(store.has_window(window) for window in hierarchy_windows)
            if store_has_hierarchy:
                trace_event(
                    state,
                    step="build_features",
                    message="已构建层级 query 特征；离线库存在全部层级窗口，将使用离线库检索",
                    payload={
                        "target_code": target_code,
                        "query_start_date": query_feature.get("start_date"),
                        "query_end_date": query_feature.get("end_date"),
                        "lookback_window": lookback,
                        "hierarchy_windows": hierarchy_windows,
                        "pattern_store_path": str(store.path),
                        "pattern_store_stats": store.stats(),
                        "query_summary": query_feature.get("summary", {}),
                        "skipped_targets": skipped_targets,
                    },
                    files=[
                        "src/stock_pattern_agent/graph.py",
                        "src/stock_pattern_agent/features.py",
                        "src/stock_pattern_agent/pattern_store.py",
                    ],
                )
                return {
                    "selected_stocks": reordered_selected,
                    "guardrail_notes": guardrail_notes,
                    "query_feature": query_feature,
                    "query_features": query_features,
                    "hierarchy_windows": hierarchy_windows,
                    "retrieval_source": f"offline_hierarchy_store:{store.path}",
                }
            historical_windows = []
            for window in hierarchy_windows:
                historical_windows.extend(
                    build_historical_windows(
                        frames,
                        window=window,
                        exclude_tail=lookback,
                    )
                )
            trace_event(
                state,
                step="build_features",
                message="离线库层级窗口不完整，已在本次行情数据中临时构建层级历史窗口",
                payload={
                    "target_code": target_code,
                    "query_start_date": query_feature.get("start_date"),
                    "query_end_date": query_feature.get("end_date"),
                    "lookback_window": lookback,
                    "hierarchy_windows": hierarchy_windows,
                    "pattern_store_path": str(store.path),
                    "pattern_store_exists": store.exists,
                    "missing_store_windows": [
                        window for window in hierarchy_windows if not store.has_window(window)
                    ],
                    "historical_window_count": len(historical_windows),
                    "query_summary": query_feature.get("summary", {}),
                    "skipped_targets": skipped_targets,
                },
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/features.py",
                    "src/stock_pattern_agent/pattern_store.py",
                ],
            )
        except Exception as exc:
            trace_event(
                state,
                step="build_features",
                message="特征构建失败",
                payload={"error": str(exc), "target_code": target_code},
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/features.py",
                    "src/stock_pattern_agent/pattern_store.py",
                ],
            )
            return {"errors": [*state.get("errors", []), f"特征构建失败：{exc}"]}
        if not historical_windows:
            trace_event(
                state,
                step="build_features",
                message="没有可用于检索的历史窗口",
                payload={
                    "target_code": target_code,
                    "lookback_window": state.get("lookback_window"),
                    "history_window": state.get("history_window"),
                },
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/features.py",
                ],
            )
            return {
                "query_feature": query_feature,
                "selected_stocks": reordered_selected,
                "guardrail_notes": guardrail_notes,
                "errors": [
                    *state.get("errors", []),
                    "历史窗口数量为 0，请扩大 start_date/end_date 范围或降低窗口长度。",
                ],
            }
        return {
            "selected_stocks": reordered_selected,
            "guardrail_notes": guardrail_notes,
            "query_feature": query_feature,
            "query_features": query_features,
            "hierarchy_windows": hierarchy_windows,
            "historical_windows": historical_windows,
        }

    def retrieve_patterns_node(self, state: AgentState) -> dict[str, Any]:
        """基于 query 特征在历史窗口中检索相似走势片段。"""

        if state.get("errors"):
            trace_event(
                state,
                step="retrieve_patterns",
                message="存在前置错误，跳过相似片段检索",
                payload={"errors": state.get("errors", [])},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {}
        try:
            store = PatternStore(self.settings.pattern_store_path)
            selected = state.get("selected_stocks") or []
            target_code = selected[0]["ts_code"] if selected else None
            query_feature = state["query_feature"]
            query_features = normalize_query_features(state.get("query_features") or {})
            hierarchy_windows = [
                int(window) for window in state.get("hierarchy_windows", [state["lookback_window"]])
            ]
            if all(store.has_window(window) for window in hierarchy_windows):
                matches = store.retrieve_hierarchical(
                    query_features=query_features,
                    hierarchy_windows=hierarchy_windows,
                    top_k=int(state["top_k"]),
                    metric=state.get("metric", "cosine"),
                    exclude_ts_code=target_code,
                    exclude_start_date=query_feature.get("start_date"),
                )
                matches, ohlc_notes = self.enrich_missing_next_day_ohlc(matches)
                matches = enrich_similarity_reasons(
                    matches,
                    query_feature=query_feature,
                    target_industry=selected[0].get("industry"),
                )
                trace_event(
                    state,
                    step="retrieve_patterns",
                    message="正在搜索离线历史走势数据库",
                    payload={
                        "database_path": str(store.path),
                        "hierarchy_windows": hierarchy_windows,
                        "metric": state.get("metric", "cosine"),
                        "top_k": int(state["top_k"]),
                        "next_day_ohlc_notes": ohlc_notes,
                        "matches": summarize_matches(matches),
                    },
                    files=[
                        "src/stock_pattern_agent/graph.py",
                        "src/stock_pattern_agent/pattern_store.py",
                        "src/stock_pattern_agent/retrieval.py",
                    ],
                )
                payload: dict[str, Any] = {
                    "similar_patterns": matches,
                    "retrieval_source": f"offline_hierarchy_store:{store.path}",
                }
                if ohlc_notes:
                    payload["guardrail_notes"] = [
                        *state.get("guardrail_notes", []),
                        *ohlc_notes[:5],
                    ]
                return payload
            matches = retrieve_hierarchical_patterns(
                query_features,
                state.get("historical_windows", []),
                hierarchy_windows=hierarchy_windows,
                top_k=int(state["top_k"]),
                metric=state.get("metric", "cosine"),
            )
            matches = enrich_similarity_reasons(
                matches,
                query_feature=query_feature,
                target_industry=selected[0].get("industry"),
            )
            trace_event(
                state,
                step="retrieve_patterns",
                message="离线库不可用，正在搜索本次内存历史窗口",
                payload={
                    "historical_window_count": len(state.get("historical_windows", [])),
                    "hierarchy_windows": hierarchy_windows,
                    "metric": state.get("metric", "cosine"),
                    "top_k": int(state["top_k"]),
                    "matches": summarize_matches(matches),
                },
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/retrieval.py",
                ],
            )
        except Exception as exc:
            trace_event(
                state,
                step="retrieve_patterns",
                message="相似片段检索失败",
                payload={"error": str(exc)},
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/retrieval.py",
                    "src/stock_pattern_agent/pattern_store.py",
                ],
            )
            return {"errors": [*state.get("errors", []), f"相似片段检索失败：{exc}"]}
        return {
            "similar_patterns": matches,
            "retrieval_source": state.get("retrieval_source", "in_memory"),
        }

    def compute_statistics_node(self, state: AgentState) -> dict[str, Any]:
        """统计相似走势片段次日开高低收的相对变化。"""

        if state.get("errors"):
            trace_event(
                state,
                step="compute_statistics",
                message="存在前置错误，跳过表现统计",
                payload={"errors": state.get("errors", [])},
                files=["src/stock_pattern_agent/graph.py"],
            )
            return {}
        try:
            stats = summarize_performance(state.get("similar_patterns", []))
        except Exception as exc:
            trace_event(
                state,
                step="compute_statistics",
                message="表现统计失败",
                payload={"error": str(exc)},
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/statistics.py",
                ],
            )
            return {"errors": [*state.get("errors", []), f"表现统计失败：{exc}"]}
        trace_event(
            state,
            step="compute_statistics",
            message="已统计相似样本次日开高低收变化",
            payload=stats,
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/statistics.py",
            ],
        )
        return {"performance_stats": stats}

    def enrich_missing_next_day_ohlc(
        self,
        matches: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """旧离线库缺少次日 OHLC 标签时，尝试对 Top-K 片段临时补齐。"""

        if not hasattr(self.data_client, "daily"):
            return matches, []

        notes = []
        enriched = []
        for match in matches:
            if match.get("next_day_ohlc"):
                enriched.append(match)
                continue
            try:
                frame = self.data_client.daily(
                    match["ts_code"],
                    start_date=match["end_date"],
                    end_date=offset_yyyymmdd(match["end_date"], days=20),
                )
                clean = prepare_price_frame(frame)
                anchor_indexes = clean.index[
                    clean["trade_date"].astype(str) == str(match["end_date"])
                ].tolist()
                if not anchor_indexes:
                    raise ValueError("未找到片段结束日行情")
                label = compute_next_day_ohlc(clean, int(anchor_indexes[0]))
                if label.get("open_return") is None:
                    raise ValueError("未找到片段后下一交易日行情")
                match = {**match, "next_day_ohlc": label}
            except Exception as exc:
                notes.append(
                    f"{match.get('ts_code')} {match.get('end_date')} 次日OHLC补齐失败：{exc}"
                )
            enriched.append(match)
        return enriched, notes

    def generate_report_node(self, state: AgentState) -> dict[str, Any]:
        """优先调用 LLM 生成报告，失败或未配置时回退到模板报告。"""

        llm_report = None
        notes = list(state.get("guardrail_notes") or [])
        if not state.get("errors"):
            try:
                llm_report = maybe_generate_llm_report(state, self.settings)
            except Exception as exc:
                notes.append(f"LLM 报告生成失败，已回退到模板报告：{exc}")
                trace_event(
                    state,
                    step="generate_report",
                    message="LLM 报告生成失败，回退模板报告",
                    payload={"error": str(exc)},
                    files=[
                        "src/stock_pattern_agent/graph.py",
                        "src/stock_pattern_agent/llm.py",
                        "src/stock_pattern_agent/reporting.py",
                    ],
                )
        report = llm_report or build_template_report(state)
        trace_event(
            state,
            step="generate_report",
            message="已生成研究报告",
            payload={
                "used_llm": llm_report is not None,
                "used_template": llm_report is None,
                "report_chars": len(report),
            },
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/llm.py",
                "src/stock_pattern_agent/reporting.py",
            ],
        )
        return {
            "analysis_report": report,
            "guardrail_notes": notes,
        }

    def risk_guardrail_node(self, state: AgentState) -> dict[str, Any]:
        """给最终报告追加研究用途风险约束。"""

        payload = guardrail_node_payload(state)
        trace_text(state, "final_report.md", payload.get("final_report", ""))
        trace_event(
            state,
            step="risk_guardrail",
            message="已追加风险提示并写出最终报告 artifact",
            payload={
                "guardrail_notes": payload.get("guardrail_notes", []),
                "final_report_chars": len(payload.get("final_report", "")),
            },
            files=[
                "src/stock_pattern_agent/graph.py",
                "src/stock_pattern_agent/guardrails.py",
            ],
        )
        return payload

    def execute_dynamic_tushare_plan(
        self,
        state: AgentState,
        target_ts_code: str,
    ) -> tuple[dict[str, Any], list[str]]:
        """执行非核心 Tushare API 计划，失败接口降级为风险说明。"""

        catalog = TushareCatalog.load()
        dynamic_data: dict[str, Any] = {}
        notes: list[str] = []
        for raw_plan in state.get("tushare_api_plan", []):
            api_name = raw_plan["api_name"]
            if api_name in {"daily", "daily_basic"}:
                continue
            params = dict(raw_plan.get("params") or {})
            spec = catalog.get(api_name)
            if spec and "ts_code" in spec.params and "ts_code" not in params:
                params["ts_code"] = target_ts_code
            fields = list(raw_plan.get("fields") or [])
            try:
                catalog.validate_call(api_name, params=params, fields=fields)
                frame = self.data_client.query(api_name, params=params, fields=fields)
            except Exception as exc:
                notes.append(f"Tushare 动态接口 {api_name} 调用失败，已跳过：{exc}")
                trace_event(
                    state,
                    step="fetch_data.dynamic_api",
                    message=f"动态接口 {api_name} 调用失败",
                    payload={
                        "api_name": api_name,
                        "params": params,
                        "fields": fields,
                        "error": str(exc),
                    },
                    files=[
                        "src/stock_pattern_agent/graph.py",
                        "src/stock_pattern_agent/data/tushare_client.py",
                        "src/stock_pattern_agent/data/tushare_catalog.py",
                    ],
                )
                continue
            trace_event(
                state,
                step="fetch_data.dynamic_api",
                message=f"动态接口 {api_name} 调用成功",
                payload={
                    "api_name": api_name,
                    "params": params,
                    "fields": fields,
                    "row_count": int(len(frame)),
                    "columns": list(frame.columns),
                },
                files=[
                    "src/stock_pattern_agent/graph.py",
                    "src/stock_pattern_agent/data/tushare_client.py",
                    "src/stock_pattern_agent/data/tushare_catalog.py",
                ],
            )
            dynamic_data[api_name] = {
                "title": raw_plan.get("title", api_name),
                "reason": raw_plan.get("reason", ""),
                "params": params,
                "fields": fields,
                "row_count": int(len(frame)),
                "columns": list(frame.columns),
                "preview": frame.head(5).to_dict(orient="records"),
            }
        return dynamic_data, notes


def filter_candidates_by_min_trade_history(
    candidates: list[dict[str, Any]],
    stock_info: Any,
    trade_dates: list[str],
    min_rows: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按上市日期过滤候选股票，确保自动选股目标有足够交易日历史。"""

    list_dates = build_list_date_map(stock_info)
    if not list_dates or not trade_dates:
        return candidates, []

    eligible = []
    skipped = []
    for candidate in candidates:
        ts_code = str(candidate.get("ts_code", ""))
        list_date = list_dates.get(ts_code)
        if not list_date:
            eligible.append(candidate)
            continue
        available_rows = sum(1 for trade_date in trade_dates if trade_date >= list_date)
        if available_rows >= min_rows:
            eligible.append(candidate)
            continue
        skipped.append(
            {
                "ts_code": ts_code,
                "name": candidate.get("name", ts_code),
                "list_date": list_date,
                "available_rows": available_rows,
                "min_rows": min_rows,
            }
        )
    return eligible, skipped


def parse_recent_window(query: str) -> int | None:
    """从“最近5天/近5天”这类查询中解析走势窗口长度。"""

    import re

    matches = re.findall(r"(?:最近|近)\s*(\d{1,3})\s*天", query or "")
    if not matches:
        return None
    return int(matches[-1])


def build_hierarchy_windows(lookback: int) -> list[int]:
    """生成层级检索窗口，例如 9 -> [9, 5, 3, 1]，5 -> [5, 3, 1]。"""

    base = [9, 5, 3, 1]
    windows = [int(lookback)]
    windows.extend(window for window in base if window < int(lookback))
    return sorted(set(windows), reverse=True)


def build_query_features(
    frame: Any,
    ts_code: str,
    hierarchy_windows: list[int],
) -> dict[int, dict[str, Any]]:
    """为多个层级窗口分别构建 query 特征。"""

    return {
        int(window): build_query_feature(frame, ts_code, int(window))
        for window in hierarchy_windows
    }


def normalize_query_features(raw: dict[Any, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """把 state 中可能被序列化成字符串的窗口 key 规范成 int。"""

    return {int(window): feature for window, feature in raw.items()}


def build_list_date_map(stock_info: Any) -> dict[str, str]:
    """从 stock_basic 结果中提取股票上市日期映射。"""

    if stock_info is None or stock_info.empty:
        return {}
    if "ts_code" not in stock_info.columns or "list_date" not in stock_info.columns:
        return {}

    result = {}
    for _, row in stock_info.iterrows():
        ts_code = str(row.get("ts_code", ""))
        list_date = normalize_optional_date(row.get("list_date"))
        if ts_code and list_date:
            result[ts_code] = list_date
    return result


def normalize_optional_date(value: Any) -> str | None:
    """把可能为空的日期值规范成 YYYYMMDD，无法识别时返回 None。"""

    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        return normalize_date(text)
    except ValueError:
        return None


def choose_target_with_enough_history(
    selected: list[dict[str, Any]],
    frames: dict[str, Any],
    lookback: int,
    min_rows: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """从候选股票中选择第一只有足够历史数据的目标，并返回 query 特征。"""

    skipped = []
    for stock in selected:
        ts_code = stock["ts_code"]
        frame = frames.get(ts_code)
        if frame is None:
            skipped.append(
                {
                    "ts_code": ts_code,
                    "rows": 0,
                    "min_rows": min_rows,
                    "reason": "缺少行情数据",
                }
            )
            continue
        try:
            rows = len(prepare_price_frame(frame))
        except Exception as exc:
            skipped.append(
                {
                    "ts_code": ts_code,
                    "rows": 0,
                    "min_rows": min_rows,
                    "reason": str(exc),
                }
            )
            continue
        if rows < min_rows:
            skipped.append(
                {
                    "ts_code": ts_code,
                    "rows": rows,
                    "min_rows": min_rows,
                    "reason": "历史交易日不足",
                }
            )
            continue
        return stock, build_query_feature(frame, ts_code, lookback), skipped

    detail = "；".join(
        f"{item['ts_code']}({item['rows']}行，需要{item['min_rows']}行)"
        for item in skipped[:5]
    )
    if detail:
        raise ValueError(f"候选股票历史数据不足，无法构建走势特征：{detail}")
    raise ValueError("候选股票历史数据不足，无法构建走势特征。")


def reorder_selected_stocks(
    selected: list[dict[str, Any]],
    target_code: str,
) -> list[dict[str, Any]]:
    """把最终用于分析的股票移动到 selected_stocks 第一位。"""

    target = [item for item in selected if item["ts_code"] == target_code]
    others = [item for item in selected if item["ts_code"] != target_code]
    return [*target, *others]


def enrich_similarity_reasons(
    matches: list[dict[str, Any]],
    query_feature: dict[str, Any],
    target_industry: str | None,
) -> list[dict[str, Any]]:
    """为相似片段补充可读解释：收益、波动、振幅、量能和行业是否接近。"""

    query_summary = query_feature.get("summary") or {}
    enriched = []
    for match in matches:
        match_summary = match.get("feature_summary") or {}
        diffs = {
            "total_return_diff": abs_diff(
                query_summary.get("total_return"),
                match_summary.get("total_return"),
            ),
            "volatility_diff": abs_diff(
                query_summary.get("volatility"),
                match_summary.get("volatility"),
            ),
            "amplitude_diff": abs_diff(
                query_summary.get("mean_amplitude"),
                match_summary.get("mean_amplitude"),
            ),
            "volume_change_diff": abs_diff(
                query_summary.get("mean_volume_change"),
                match_summary.get("mean_volume_change"),
            ),
        }
        same_industry = bool(
            target_industry
            and match.get("industry")
            and str(target_industry) == str(match.get("industry"))
        )
        reason_parts = []
        if match.get("hierarchy_scores"):
            reason_parts.append(
                "层级相似 "
                + " / ".join(
                    f"{window}日 {score:.4f}"
                    for window, score in match["hierarchy_scores"].items()
                )
            )
        reason_parts.extend(
            [
                f"收益差 {format_pct_points(diffs['total_return_diff'])}",
                f"波动率差 {format_pct_points(diffs['volatility_diff'])}",
                f"振幅差 {format_pct_points(diffs['amplitude_diff'])}",
                f"量能变化差 {format_pct_points(diffs['volume_change_diff'])}",
                "同行业" if same_industry else "不同行业或行业未知",
            ]
        )
        enriched.append(
            {
                **match,
                "same_industry": same_industry,
                "similarity_diffs": diffs,
                "similarity_reason": "；".join(reason_parts),
            }
        )
    return enriched


def abs_diff(left: Any, right: Any) -> float | None:
    """计算两个可选数字的绝对差，缺失时返回 None。"""

    if left is None or right is None:
        return None
    return abs(float(left) - float(right))


def format_pct_points(value: float | None) -> str:
    """把小数差异格式化为百分点。"""

    if value is None:
        return "N/A"
    return f"{value * 100:.2f}个百分点"


def normalize_date(value: str) -> str:
    """把 YYYY-MM-DD、YYYY/MM/DD 或 YYYYMMDD 规范成 YYYYMMDD。"""

    normalized = value.replace("-", "").replace("/", "")
    if len(normalized) != 8 or not normalized.isdigit():
        raise ValueError(f"Date must be YYYYMMDD or YYYY-MM-DD, got {value!r}")
    return normalized


def offset_yyyymmdd(value: str, days: int) -> str:
    """对 YYYYMMDD 日期做自然日偏移，主要用于查找最近交易日。"""

    dt = datetime.strptime(normalize_date(value), "%Y%m%d")
    return (dt + timedelta(days=days)).strftime("%Y%m%d")


def summarize_matches(matches: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    """为 trace 日志压缩相似片段结果。"""

    return [
        {
            "ts_code": match.get("ts_code"),
            "name": match.get("name"),
            "industry": match.get("industry"),
            "start_date": match.get("start_date"),
            "end_date": match.get("end_date"),
            "window": match.get("window"),
            "chunk_type": match.get("chunk_type"),
            "similarity": match.get("similarity"),
            "hierarchy_windows": match.get("hierarchy_windows"),
            "hierarchy_scores": match.get("hierarchy_scores"),
            "similarity_reason": match.get("similarity_reason"),
            "next_day_ohlc": match.get("next_day_ohlc"),
        }
        for match in matches[:limit]
    ]


def summarize_dynamic_data_payload(dynamic_data: dict[str, Any]) -> dict[str, Any]:
    """把动态 Tushare 返回数据压缩成便于 debug 和 prompt 使用的摘要。"""

    summary = {}
    for api_name, payload in dynamic_data.items():
        preview = payload.get("preview") or []
        row_count = int(payload.get("row_count") or 0)
        summary[api_name] = {
            "title": payload.get("title", api_name),
            "reason": payload.get("reason", ""),
            "params": payload.get("params", {}),
            "fields": payload.get("fields", []),
            "row_count": row_count,
            "columns": payload.get("columns", []),
            "is_empty": row_count == 0,
            "preview_rows": len(preview),
            "preview": preview[:3],
        }
    return summary


def normalize_ts_code(value: str | None) -> str | None:
    """把 6 位 A 股代码补全为 Tushare ts_code 格式。"""

    if value is None:
        return None
    normalized = value.strip().upper()
    if "." not in normalized and len(normalized) == 6:
        if normalized.startswith(("0", "3")):
            return f"{normalized}.SZ"
        if normalized.startswith(("6", "9")):
            return f"{normalized}.SH"
    return normalized
