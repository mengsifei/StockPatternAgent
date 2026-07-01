from __future__ import annotations

import pandas as pd

from stock_pattern_agent.features import (
    build_historical_windows,
    build_query_feature,
    compute_future_returns,
    compute_next_day_ohlc,
)


def sample_frame(rows: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * rows,
            "trade_date": [f"202601{i + 1:02d}" for i in range(rows)],
            "open": [10 + i * 0.1 for i in range(rows)],
            "high": [10.2 + i * 0.1 for i in range(rows)],
            "low": [9.8 + i * 0.1 for i in range(rows)],
            "close": [10 + i * 0.1 for i in range(rows)],
            "vol": [1000 + i * 10 for i in range(rows)],
        }
    )


def test_build_query_feature_has_vector_and_summary() -> None:
    feature = build_query_feature(sample_frame(), "000001.SZ", 10)

    assert feature["ts_code"] == "000001.SZ"
    assert feature["start_date"] == "20260121"
    assert feature["end_date"] == "20260130"
    assert feature["vector"].shape[0] > 10
    assert feature["summary"]["total_return"] > 0


def test_build_historical_windows_adds_next_day_ohlc() -> None:
    windows = build_historical_windows({"000001.SZ": sample_frame()}, window=10)

    assert windows
    assert "open_return" in windows[0]["next_day_ohlc"]
    assert windows[0]["next_day_ohlc"]["trade_date"] == "20260111"


def test_compute_future_returns_handles_missing_horizon() -> None:
    returns = compute_future_returns(sample_frame(5), anchor_index=3, horizons=(1, 3))

    assert returns["1d"] is not None
    assert returns["3d"] is None


def test_compute_next_day_ohlc_returns_relative_moves() -> None:
    label = compute_next_day_ohlc(sample_frame(5), anchor_index=3)

    assert label["trade_date"] == "20260105"
    assert label["open_return"] is not None
    assert label["high_return"] is not None
    assert label["low_return"] is not None
    assert label["close_return"] is not None
