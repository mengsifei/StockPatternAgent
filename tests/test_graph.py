from __future__ import annotations

from dataclasses import replace

import pandas as pd

from stock_pattern_agent.config import Settings
from stock_pattern_agent.data.tushare_client import TushareClient
from stock_pattern_agent.graph import StockPatternAgent
from stock_pattern_agent.pattern_store import PatternStore, build_pattern_records_for_stock


def make_settings(pattern_store_path: str = "/tmp/nonexistent_pattern_store.sqlite") -> Settings:
    return Settings(
        tushare_token=None,
        tushare_http_url="https://tushare.data.godscode.com.cn",
        llm_model="test-model",
        lookback_window=9,
        history_window=9,
        top_k=5,
        screen_limit=1,
        screen_pool_limit=10,
        screen_min_amount=0.0,
        screen_min_turnover_rate=0.0,
        screen_min_abs_pct_chg=0.0,
        pattern_store_path=pattern_store_path,
        pattern_windows=(1, 3, 5, 9),
        pattern_chunk_mode="fixed",
        api_retrieval_mode="keyword",
        api_embedding_model="Qwen/Qwen3-Embedding-0.6B",
        api_keyword_weight=0.55,
        api_embedding_weight=0.45,
        api_embedding_local_files_only=True,
        api_embedding_candidate_count=16,
    )


class FakeTushareClient:
    def __init__(self) -> None:
        self.queries: list[tuple[str, dict[str, object], list[str] | str | None]] = []

    def stock_basic(self, limit: int | None = None) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "ts_code": "000001.SZ",
                    "symbol": "000001",
                    "name": "平安银行",
                    "industry": "银行",
                }
            ]
        )

    def load_stock_frames(
        self,
        ts_codes: list[str],
        start_date: str,
        end_date: str,
        include_basic: bool = True,
    ) -> dict[str, pd.DataFrame]:
        return {ts_code: sample_frame(ts_code) for ts_code in ts_codes}

    def query(
        self,
        api_name: str,
        params: dict[str, object] | None = None,
        fields: list[str] | str | None = None,
    ) -> pd.DataFrame:
        self.queries.append((api_name, params or {}, fields))
        return pd.DataFrame(
            {
                "ts_code": [params.get("ts_code", "000001.SZ") if params else "000001.SZ"],
                "trade_date": ["20260331"],
                "net_mf_amount": [123.4],
            }
        )


class FakeMarketScreeningClient(FakeTushareClient):
    def __init__(self, include_list_date: bool = True) -> None:
        super().__init__()
        self.include_list_date = include_list_date

    def stock_basic(self, limit: int | None = None) -> pd.DataFrame:
        data = [
            {
                "ts_code": "001399.SZ",
                "symbol": "001399",
                "name": "C惠科股份",
                "industry": "元器件",
                "list_date": "20260330",
            },
            {
                "ts_code": "300088.SZ",
                "symbol": "300088",
                "name": "长信科技",
                "industry": "元器件",
                "list_date": "20100526",
            },
        ]
        frame = pd.DataFrame(data)
        if not self.include_list_date:
            frame = frame.drop(columns=["list_date"])
        return frame

    def open_trade_dates(
        self,
        start_date: str,
        end_date: str,
        exchange: str = "SSE",
    ) -> list[str]:
        return pd.bdate_range(start_date, end_date).strftime("%Y%m%d").tolist()

    def latest_open_trade_date(self, start_date: str, end_date: str) -> str:
        return self.open_trade_dates(start_date, end_date)[-1]

    def daily_all(self, trade_date: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ts_code": ["001399.SZ", "300088.SZ"],
                "trade_date": [trade_date, trade_date],
                "open": [10.0, 20.0],
                "high": [42.0, 22.0],
                "low": [9.9, 19.5],
                "close": [42.0, 21.0],
                "pct_chg": [315.02, 13.41],
                "vol": [1000000, 800000],
                "amount": [13_030_995, 7_181_242],
            }
        )

    def daily_basic_all(self, trade_date: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ts_code": ["001399.SZ", "300088.SZ"],
                "trade_date": [trade_date, trade_date],
                "turnover_rate": [65.92, 24.88],
                "turnover_rate_f": [65.92, 24.88],
                "volume_ratio": [5.0, 3.0],
                "pe": [30.0, 20.0],
                "pb": [5.0, 3.0],
                "total_mv": [500000, 800000],
                "circ_mv": [100000, 700000],
            }
        )

    def load_stock_frames(
        self,
        ts_codes: list[str],
        start_date: str,
        end_date: str,
        include_basic: bool = True,
    ) -> dict[str, pd.DataFrame]:
        frames = {}
        for ts_code in ts_codes:
            frames[ts_code] = sample_frame(ts_code, rows=1 if ts_code == "001399.SZ" else 45)
        return frames


def sample_frame(ts_code: str, rows: int = 45) -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-01", periods=rows).strftime("%Y%m%d")
    return pd.DataFrame(
        {
            "ts_code": [ts_code] * rows,
            "trade_date": dates,
            "open": [10 + i * 0.08 for i in range(rows)],
            "high": [10.2 + i * 0.08 for i in range(rows)],
            "low": [9.8 + i * 0.08 for i in range(rows)],
            "close": [10 + i * 0.08 for i in range(rows)],
            "vol": [1000 + i * 20 for i in range(rows)],
            "turnover_rate": [1.2] * rows,
        }
    )


def test_agent_graph_runs_with_fake_client(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = make_settings()
    agent = StockPatternAgent(settings=settings, data_client=FakeTushareClient())

    result = agent.run(ts_code="000001.SZ", start_date="20260101", end_date="20260331")

    assert not result["errors"]
    assert result["similar_patterns"]
    assert result["tool_results"]["current_time"]["beijing_time"]
    assert "北京时间" in result["final_report"]
    assert "风险提示" in result["final_report"]


def test_agent_graph_executes_dynamic_tushare_plan(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = make_settings()
    fake_client = FakeTushareClient()
    agent = StockPatternAgent(settings=settings, data_client=fake_client)

    result = agent.run(
        query="分析资金流向",
        ts_code="000001.SZ",
        start_date="20260101",
        end_date="20260331",
    )

    assert any(api_name == "moneyflow" for api_name, _, _ in fake_client.queries)
    assert "moneyflow" in result["market_data"]["dynamic"]
    assert result["dynamic_data_summary"]["moneyflow"]["row_count"] == 1
    assert "数据接口规划" in result["final_report"]


def test_agent_parses_recent_days_window_from_query(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = make_settings()
    agent = StockPatternAgent(settings=settings, data_client=FakeTushareClient())

    result = agent.run(
        query="最近5天有至少2天在回调",
        ts_code="000001.SZ",
        start_date="20260101",
        end_date="20260331",
    )

    assert not result["errors"]
    assert result["lookback_window"] == 5
    assert result["query_feature"]["end_date"] == "20260304"


def test_agent_graph_uses_offline_pattern_store(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    frame = sample_frame("000001.SZ")
    records = build_pattern_records_for_stock(
        frame=frame,
        ts_code="000001.SZ",
        name="平安银行",
        industry="银行",
        trade_dates=frame["trade_date"].tolist(),
        windows=(1, 3, 5, 9),
        horizons=(1, 3, 5, 10),
        chunk_mode="fixed",
    )
    store_path = tmp_path / "patterns.sqlite"
    PatternStore(store_path).insert_patterns(records)
    settings = make_settings(pattern_store_path=str(store_path))
    agent = StockPatternAgent(settings=settings, data_client=FakeTushareClient())

    result = agent.run(ts_code="000001.SZ", start_date="20260101", end_date="20260331")

    assert result["retrieval_source"].startswith("offline_hierarchy_store:")
    assert result["similar_patterns"]
    assert result["similar_patterns"][0]["hierarchy_windows"] == [9, 5, 3, 1]
    assert "当前走势最类似的历史片段" in result["final_report"]


def test_agent_graph_writes_trace_logs(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = make_settings(pattern_store_path=str(tmp_path / "missing.sqlite"))
    agent = StockPatternAgent(settings=settings, data_client=FakeTushareClient())

    result = agent.run(
        ts_code="000001.SZ",
        start_date="20260101",
        end_date="20260331",
        trace=True,
        trace_dir=str(tmp_path / "logs"),
        trace_stdout=False,
    )

    trace_dir = result["trace_dir"]
    assert trace_dir
    assert (tmp_path / "logs").exists()
    assert (tmp_path / "logs").joinpath(trace_dir.split("/")[-1], "events.jsonl").exists()
    assert (tmp_path / "logs").joinpath(trace_dir.split("/")[-1], "final_report.md").exists()
    assert (tmp_path / "logs").joinpath(trace_dir.split("/")[-1], "graph.mmd").exists()
    assert (tmp_path / "logs").joinpath(trace_dir.split("/")[-1], "graph.json").exists()
    assert (tmp_path / "logs").joinpath(trace_dir.split("/")[-1], "graph.html").exists()
    assert (tmp_path / "logs").joinpath(trace_dir.split("/")[-1], "langgraph_studio.md").exists()


def test_agent_filters_new_stock_during_auto_screening(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = make_settings()
    agent = StockPatternAgent(
        settings=settings,
        data_client=FakeMarketScreeningClient(include_list_date=True),
    )

    result = agent.run(
        query="找最近走势类似、成交额较高、换手活跃的股票",
        start_date="20260101",
        end_date="20260331",
    )

    assert not result["errors"]
    assert result["selected_stocks"][0]["ts_code"] == "300088.SZ"


def test_agent_falls_back_when_top_candidate_has_short_history(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = replace(make_settings(), screen_limit=2)
    agent = StockPatternAgent(
        settings=settings,
        data_client=FakeMarketScreeningClient(include_list_date=False),
    )

    result = agent.run(
        query="找最近走势类似、成交额较高、换手活跃的股票",
        start_date="20260101",
        end_date="20260331",
    )

    assert not result["errors"]
    assert result["selected_stocks"][0]["ts_code"] == "300088.SZ"
    assert "已跳过历史数据不足" in " ".join(result["guardrail_notes"])


def test_agent_graph_returns_error_report_without_tushare_token(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = make_settings()
    agent = StockPatternAgent(
        settings=settings,
        data_client=TushareClient.from_settings(settings),
    )

    result = agent.run(ts_code="000001.SZ", start_date="20260101", end_date="20260331")

    assert result["errors"]
    assert "TUSHARE_TOKEN" in result["final_report"]
    assert "风险提示" in result["final_report"]
