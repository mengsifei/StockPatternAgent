from __future__ import annotations

import pandas as pd

from stock_pattern_agent.features import build_query_feature
from stock_pattern_agent.pattern_store import (
    PatternStore,
    build_pattern_records_for_stock,
)


def sample_frame(ts_code: str = "000001.SZ", rows: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-01", periods=rows).strftime("%Y%m%d").tolist()
    return pd.DataFrame(
        {
            "ts_code": [ts_code] * rows,
            "trade_date": dates,
            "open": [10 + i * 0.1 for i in range(rows)],
            "high": [10.2 + i * 0.1 for i in range(rows)],
            "low": [9.8 + i * 0.1 for i in range(rows)],
            "close": [10 + i * 0.1 for i in range(rows)],
            "vol": [1000 + i * 10 for i in range(rows)],
            "amount": [10000 + i * 100 for i in range(rows)],
        }
    )


def test_pattern_store_retrieves_similar_window(tmp_path) -> None:
    frame = sample_frame("600000.SH")
    trade_dates = frame["trade_date"].tolist()
    records = build_pattern_records_for_stock(
        frame=frame,
        ts_code="600000.SH",
        name="浦发银行",
        industry="银行",
        trade_dates=trade_dates,
        windows=(3, 6, 9),
        horizons=(1, 3, 5, 10),
        chunk_mode="fixed",
    )
    store = PatternStore(tmp_path / "patterns.sqlite")
    store.insert_patterns(records)
    query_feature = build_query_feature(frame.tail(20), "600000.SH", 9)

    matches = store.retrieve_similar(
        query_feature=query_feature,
        window=9,
        top_k=3,
        metric="cosine",
    )

    assert matches
    assert matches[0]["name"] == "浦发银行"
    assert matches[0]["window"] == 9
    assert matches[0]["start_date"] < matches[0]["end_date"]
    assert matches[0]["next_day_ohlc"]["open_return"] is not None


def test_pattern_store_retrieves_hierarchical_anchor(tmp_path) -> None:
    frame = sample_frame("600000.SH")
    trade_dates = frame["trade_date"].tolist()
    records = build_pattern_records_for_stock(
        frame=frame,
        ts_code="600000.SH",
        name="浦发银行",
        industry="银行",
        trade_dates=trade_dates,
        windows=(1, 3, 5, 9),
        chunk_mode="fixed",
    )
    store = PatternStore(tmp_path / "patterns.sqlite")
    store.insert_patterns(records)
    query_features = {
        window: build_query_feature(frame.tail(20), "600000.SH", window)
        for window in (9, 5, 3, 1)
    }

    matches = store.retrieve_hierarchical(
        query_features=query_features,
        hierarchy_windows=[9, 5, 3, 1],
        top_k=3,
        metric="cosine",
    )

    assert matches
    assert matches[0]["chunk_type"] == "hierarchical"
    assert matches[0]["hierarchy_windows"] == [9, 5, 3, 1]
    assert set(matches[0]["hierarchy_scores"]) == {"9", "5", "3", "1"}


def test_pattern_store_stats(tmp_path) -> None:
    store = PatternStore(tmp_path / "patterns.sqlite")

    assert store.stats()["exists"] is False

    store.ensure_schema()
    stats = store.stats()

    assert stats["exists"] is True
    assert stats["patterns"] == 0


def test_pattern_store_sample_returns_decoded_json(tmp_path) -> None:
    frame = sample_frame("600000.SH")
    records = build_pattern_records_for_stock(
        frame=frame,
        ts_code="600000.SH",
        name="浦发银行",
        industry="银行",
        trade_dates=frame["trade_date"].tolist(),
        windows=(5,),
        chunk_mode="fixed",
    )
    store = PatternStore(tmp_path / "patterns.sqlite")
    store.insert_patterns(records)

    sample = store.sample(window=5, limit=1)

    assert sample
    assert sample[0]["window"] == 5
    assert sample[0]["next_day_ohlc"]["close_return"] is not None
