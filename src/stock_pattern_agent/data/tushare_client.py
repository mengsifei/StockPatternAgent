"""Tushare client wrapper."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from stock_pattern_agent.config import Settings


class TushareNotConfiguredError(RuntimeError):
    """当需要实时访问 Tushare 但没有配置 token 时抛出。"""


@dataclass
class TushareClient:
    """封装 Tushare Pro 初始化、固定接口和动态接口调用。"""

    token: str | None
    http_url: str

    @classmethod
    def from_settings(cls, settings: Settings) -> TushareClient:
        """从运行配置创建 Tushare 客户端。"""

        return cls(token=settings.tushare_token, http_url=settings.tushare_http_url)

    def __post_init__(self) -> None:
        """延迟初始化底层 pro client，避免无 token 的测试路径直接失败。"""

        self._pro = None

    @property
    def pro(self):
        """返回底层 Tushare Pro client，并按项目要求设置自定义网关。"""

        if self._pro is None:
            if not self.token:
                raise TushareNotConfiguredError(
                    "TUSHARE_TOKEN is required for live data access."
                )
            import tushare as ts

            ts.set_token(self.token)
            pro = ts.pro_api()
            pro._DataApi__http_url = self.http_url
            self._pro = pro
        return self._pro

    def stock_basic(self, limit: int | None = None) -> pd.DataFrame:
        """获取 A 股股票基础信息，主要用于股票池和行业字段。"""

        fields = "ts_code,symbol,name,area,industry,market,list_date"
        df = self.pro.stock_basic(exchange="", list_status="L", fields=fields)
        if limit is not None:
            return df.head(limit).copy()
        return df

    def trade_cal(self, start_date: str, end_date: str, exchange: str = "SSE") -> pd.DataFrame:
        """获取交易日历，用于确保窗口长度按真实交易日计算。"""

        fields = "exchange,cal_date,is_open,pretrade_date"
        df = self.pro.trade_cal(
            exchange=exchange,
            start_date=start_date,
            end_date=end_date,
            fields=fields,
        )
        if df is None or df.empty:
            return pd.DataFrame()
        normalized = df.copy()
        normalized["cal_date"] = normalized["cal_date"].astype(str)
        normalized["is_open"] = pd.to_numeric(normalized["is_open"], errors="coerce")
        return normalized.sort_values("cal_date").reset_index(drop=True)

    def open_trade_dates(
        self,
        start_date: str,
        end_date: str,
        exchange: str = "SSE",
    ) -> list[str]:
        """返回指定区间内的开市交易日列表。"""

        calendar = self.trade_cal(start_date=start_date, end_date=end_date, exchange=exchange)
        if calendar.empty:
            return []
        open_days = calendar[calendar["is_open"] == 1]
        return open_days["cal_date"].astype(str).tolist()

    def latest_open_trade_date(self, start_date: str, end_date: str) -> str:
        """返回区间内最后一个开市交易日。"""

        open_days = self.open_trade_dates(start_date=start_date, end_date=end_date)
        if not open_days:
            raise ValueError(f"No open trading day between {start_date} and {end_date}.")
        return open_days[-1]

    def daily(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取单只股票日线行情，并规范日期顺序和数值列。"""

        df = self.pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        return normalize_daily_frame(df)

    def daily_all(self, trade_date: str) -> pd.DataFrame:
        """获取某个交易日全市场日线行情快照。"""

        df = self.pro.daily(trade_date=trade_date)
        return normalize_daily_frame(df)

    def daily_basic(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取单只股票每日基础指标，如换手率、量比和估值。"""

        fields = (
            "ts_code,trade_date,turnover_rate,turnover_rate_f,volume_ratio,"
            "pe,pb,total_mv,circ_mv"
        )
        df = self.pro.daily_basic(
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date,
            fields=fields,
        )
        return normalize_trade_date_frame(df)

    def daily_basic_all(self, trade_date: str) -> pd.DataFrame:
        """获取某个交易日全市场每日基础指标快照。"""

        fields = (
            "ts_code,trade_date,turnover_rate,turnover_rate_f,volume_ratio,"
            "pe,pb,total_mv,circ_mv"
        )
        df = self.pro.daily_basic(trade_date=trade_date, fields=fields)
        return normalize_trade_date_frame(df)

    def query(
        self,
        api_name: str,
        params: dict[str, object] | None = None,
        fields: list[str] | str | None = None,
    ) -> pd.DataFrame:
        """通过 Tushare Pro 通用 query 动态调用任意 catalog 白名单接口。"""

        params = params or {}
        field_text = ",".join(fields) if isinstance(fields, list) else fields or ""
        df = self.pro.query(api_name, fields=field_text, **params)
        return normalize_trade_date_frame(df)

    def load_stock_frames(
        self,
        ts_codes: Iterable[str],
        start_date: str,
        end_date: str,
        include_basic: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """批量获取股票日线和可选每日指标，并按交易日合并。"""

        frames: dict[str, pd.DataFrame] = {}
        for ts_code in ts_codes:
            daily = self.daily(ts_code, start_date, end_date)
            if include_basic:
                basic = self.daily_basic(ts_code, start_date, end_date)
                if not basic.empty:
                    daily = daily.merge(
                        basic.drop(columns=["ts_code"], errors="ignore"),
                        on="trade_date",
                        how="left",
                    )
            frames[ts_code] = daily
        return frames


def normalize_daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    """规范日线行情的日期顺序，并把价格成交列转成数值。"""

    df = normalize_trade_date_frame(df)
    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change",
        "pct_chg",
        "vol",
        "amount",
    ]
    return _coerce_numeric(df, numeric_cols)


def normalize_trade_date_frame(df: pd.DataFrame) -> pd.DataFrame:
    """按 trade_date 升序整理 DataFrame；空数据保持为空表。"""

    if df is None or df.empty:
        return pd.DataFrame()
    normalized = df.copy()
    if "trade_date" in normalized.columns:
        normalized["trade_date"] = normalized["trade_date"].astype(str)
        normalized = normalized.sort_values("trade_date").reset_index(drop=True)
    return normalized


def _coerce_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """把指定列安全转换为数值类型，无法转换的值置为 NaN。"""

    normalized = df.copy()
    for column in columns:
        if column in normalized.columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized
