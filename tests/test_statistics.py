from __future__ import annotations

from stock_pattern_agent.reporting import bounded_price_interval
from stock_pattern_agent.statistics import summarize_performance, win_rate


def test_win_rate_ignores_none() -> None:
    assert win_rate([0.1, -0.1, None, 0.2]) == 2 / 3


def test_summarize_performance_by_next_day_ohlc() -> None:
    stats = summarize_performance(
        [
            {
                "similarity": 0.9,
                "next_day_ohlc": {
                    "open_return": 0.01,
                    "high_return": 0.03,
                    "low_return": -0.01,
                    "close_return": 0.02,
                },
            },
            {
                "similarity": 0.8,
                "next_day_ohlc": {
                    "open_return": -0.01,
                    "high_return": 0.01,
                    "low_return": -0.03,
                    "close_return": -0.02,
                },
            },
        ]
    )

    assert stats["sample_count"] == 2
    assert stats["next_day"]["open"]["count"] == 2
    assert stats["next_day"]["close_up_probability"] == 0.5


def test_bounded_price_interval_is_at_most_three_cents() -> None:
    interval = bounded_price_interval(
        current_close=10.0,
        center_move=0.0,
        low_move=-0.10,
        high_move=0.10,
    )
    low, high = [float(item) for item in interval.split("~")]

    assert high - low <= 0.03
