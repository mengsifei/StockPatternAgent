from __future__ import annotations

import pandas as pd

from stock_pattern_agent.screening import (
    parse_screening_rule,
    select_stocks_from_market_snapshot,
)


def test_parse_screening_rule_reads_market_thresholds() -> None:
    rule = parse_screening_rule("筛选成交额10亿以上 换手率3% 涨幅5%以上", limit=5)

    assert rule["min_amount"] == 1_000_000
    assert rule["min_turnover_rate"] == 3.0
    assert rule["min_abs_pct_chg"] == 5.0
    assert rule["pct_chg_direction"] == 1


def test_select_stocks_from_market_snapshot_scores_full_market() -> None:
    snapshot = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "600000.SH", "300001.SZ"],
            "amount": [100_000, 900_000, 300_000],
            "pct_chg": [1.0, 4.0, -6.0],
            "turnover_rate": [1.0, 5.0, 2.0],
        }
    )
    stock_info = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "600000.SH", "300001.SZ"],
            "name": ["平安银行", "浦发银行", "特锐德"],
            "industry": ["银行", "银行", "电气设备"],
        }
    )
    rule = parse_screening_rule("筛选成交额20万以上", limit=2)

    selected = select_stocks_from_market_snapshot(snapshot, stock_info, rule)

    assert [item["ts_code"] for item in selected] == ["600000.SH", "300001.SZ"]
