"""离线历史走势窗口库，用于全市场相似片段检索。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stock_pattern_agent.chunking import generate_window_slices
from stock_pattern_agent.data.tushare_client import TushareClient
from stock_pattern_agent.features import (
    build_window_feature,
    compute_next_day_ohlc,
    prepare_price_frame,
)
from stock_pattern_agent.retrieval import build_hierarchical_match, similarity


class PatternStore:
    """基于 SQLite 的历史走势窗口库。"""

    def __init__(self, path: str | Path) -> None:
        """创建 store 句柄；数据库文件可不存在。"""

        self.path = Path(path).expanduser()

    @property
    def exists(self) -> bool:
        """判断 SQLite 文件是否存在。"""

        return self.path.exists()

    def connect(self) -> sqlite3.Connection:
        """打开 SQLite 连接，并设置 Row factory。"""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_schema(self) -> None:
        """创建离线库表结构和索引。"""

        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stock_info (
                    ts_code TEXT PRIMARY KEY,
                    name TEXT,
                    industry TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_code TEXT NOT NULL,
                    name TEXT,
                    industry TEXT,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    window INTEGER NOT NULL,
                    chunk_type TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    vector_norm REAL NOT NULL,
                    summary_json TEXT NOT NULL,
                    future_returns_json TEXT NOT NULL,
                    max_drawdowns_json TEXT NOT NULL,
                    next_day_ohlc_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            ensure_column(
                conn,
                table="patterns",
                column="next_day_ohlc_json",
                definition="TEXT NOT NULL DEFAULT '{}'",
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_patterns_window ON patterns(window)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_patterns_code ON patterns(ts_code)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_patterns_dates ON patterns(start_date, end_date)"
            )

    def clear(self) -> None:
        """清空离线库中的股票信息和窗口记录。"""

        self.ensure_schema()
        with self.connect() as conn:
            conn.execute("DELETE FROM patterns")
            conn.execute("DELETE FROM stock_info")

    def upsert_stock_info(self, stock_info: pd.DataFrame) -> None:
        """把股票名称和行业写入库。"""

        if stock_info is None or stock_info.empty:
            return
        self.ensure_schema()
        rows = []
        for _, row in stock_info.iterrows():
            rows.append(
                (
                    str(row.get("ts_code", "")),
                    str(row.get("name", "") or row.get("ts_code", "")),
                    none_if_nan(row.get("industry")),
                )
            )
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO stock_info (ts_code, name, industry)
                VALUES (?, ?, ?)
                """,
                rows,
            )

    def insert_patterns(self, records: Iterable[dict[str, Any]]) -> int:
        """批量写入历史窗口记录，返回写入数量。"""

        self.ensure_schema()
        rows = []
        for record in records:
            vector = np.asarray(record["vector"], dtype=np.float32)
            rows.append(
                (
                    record["ts_code"],
                    record.get("name"),
                    record.get("industry"),
                    record["start_date"],
                    record["end_date"],
                    int(record["window"]),
                    record.get("chunk_type", "fixed"),
                    vector.tobytes(),
                    float(np.linalg.norm(vector)),
                    dumps_json(record.get("summary", {})),
                    dumps_json(record.get("future_returns", {})),
                    dumps_json(record.get("max_drawdowns", {})),
                    dumps_json(record.get("next_day_ohlc", {})),
                )
            )
        if not rows:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO patterns (
                    ts_code, name, industry, start_date, end_date, window, chunk_type,
                    vector, vector_norm, summary_json, future_returns_json,
                    max_drawdowns_json, next_day_ohlc_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def has_window(self, window: int) -> bool:
        """判断库中是否有指定交易日窗口的数据。"""

        if not self.exists:
            return False
        self.ensure_schema()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM patterns WHERE window = ? LIMIT 1",
                (int(window),),
            ).fetchone()
        return row is not None

    def retrieve_similar(
        self,
        query_feature: dict[str, Any],
        window: int,
        top_k: int,
        metric: str,
        exclude_ts_code: str | None = None,
        exclude_start_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """在离线库中按窗口长度检索最相似的历史片段。"""

        self.ensure_schema()
        query_vector = np.asarray(query_feature["vector"], dtype=float)
        scored: list[dict[str, Any]] = []
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM patterns
                WHERE window = ?
                """,
                (int(window),),
            ).fetchall()
        for row in rows:
            if exclude_ts_code and row["ts_code"] == exclude_ts_code:
                if exclude_start_date is None or row["end_date"] >= exclude_start_date:
                    continue
            vector = np.frombuffer(row["vector"], dtype=np.float32).astype(float)
            if vector.shape != query_vector.shape:
                continue
            score = similarity(query_vector, vector, metric)  # type: ignore[arg-type]
            row_columns = set(row.keys())
            next_day_ohlc = (
                json.loads(row["next_day_ohlc_json"])
                if "next_day_ohlc_json" in row_columns
                else {}
            )
            scored.append(
                {
                    "ts_code": row["ts_code"],
                    "name": row["name"] or row["ts_code"],
                    "industry": row["industry"],
                    "start_date": row["start_date"],
                    "end_date": row["end_date"],
                    "window": int(row["window"]),
                    "chunk_type": row["chunk_type"],
                    "similarity": score,
                    "future_returns": json.loads(row["future_returns_json"]),
                    "max_drawdowns": json.loads(row["max_drawdowns_json"]),
                    "next_day_ohlc": next_day_ohlc,
                    "feature_summary": json.loads(row["summary_json"]),
                }
            )
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:top_k]

    def retrieve_hierarchical(
        self,
        query_features: dict[int, dict[str, Any]],
        hierarchy_windows: list[int],
        top_k: int,
        metric: str,
        exclude_ts_code: str | None = None,
        exclude_start_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """在离线库中检索同一结束日下多个窗口都相似的历史锚点。"""

        self.ensure_schema()
        requested = [
            int(window)
            for window in hierarchy_windows
            if int(window) in query_features and self.has_window(int(window))
        ]
        if not requested or len(requested) != len(hierarchy_windows):
            return []

        placeholders = ",".join("?" for _ in requested)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM patterns
                WHERE window IN ({placeholders})
                """,
                tuple(requested),
            ).fetchall()

        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            if exclude_ts_code and row["ts_code"] == exclude_ts_code:
                if exclude_start_date is None or row["end_date"] >= exclude_start_date:
                    continue
            window = int(row["window"])
            query_vector = np.asarray(query_features[window]["vector"], dtype=float)
            vector = np.frombuffer(row["vector"], dtype=np.float32).astype(float)
            if vector.shape != query_vector.shape:
                continue
            score = similarity(query_vector, vector, metric)  # type: ignore[arg-type]
            key = (row["ts_code"], row["end_date"])
            group = grouped.setdefault(
                key,
                {
                    "ts_code": row["ts_code"],
                    "name": row["name"] or row["ts_code"],
                    "industry": row["industry"],
                    "end_date": row["end_date"],
                    "windows": {},
                },
            )
            group["windows"][window] = {
                "start_date": row["start_date"],
                "end_date": row["end_date"],
                "window": window,
                "chunk_type": row["chunk_type"],
                "similarity": score,
                "feature_summary": json.loads(row["summary_json"]),
                "next_day_ohlc": json.loads(row["next_day_ohlc_json"]),
            }

        matches = [
            build_hierarchical_match(group, requested)
            for group in grouped.values()
            if all(window in group["windows"] for window in requested)
        ]
        matches.sort(key=lambda item: item["similarity"], reverse=True)
        return matches[:top_k]

    def stats(self) -> dict[str, Any]:
        """返回离线库的窗口数量、股票数量和窗口长度分布。"""

        if not self.exists:
            return {"exists": False, "patterns": 0, "stocks": 0, "windows": {}}
        self.ensure_schema()
        with self.connect() as conn:
            patterns = conn.execute("SELECT COUNT(*) AS n FROM patterns").fetchone()["n"]
            stocks = conn.execute("SELECT COUNT(*) AS n FROM stock_info").fetchone()["n"]
            rows = conn.execute(
                "SELECT window, COUNT(*) AS n FROM patterns GROUP BY window ORDER BY window"
            ).fetchall()
        return {
            "exists": True,
            "path": str(self.path),
            "patterns": int(patterns),
            "stocks": int(stocks),
            "windows": {str(row["window"]): int(row["n"]) for row in rows},
        }

    def sample(self, limit: int = 5, window: int | None = None) -> list[dict[str, Any]]:
        """返回 patterns 表中的少量样本，便于查看 SQLite 内容。"""

        if not self.exists:
            return []
        self.ensure_schema()
        sql = """
            SELECT ts_code, name, industry, start_date, end_date, window, chunk_type,
                   summary_json, next_day_ohlc_json
            FROM patterns
        """
        params: tuple[Any, ...] = ()
        if window is not None:
            sql += " WHERE window = ?"
            params = (int(window),)
        sql += " ORDER BY id LIMIT ?"
        params = (*params, int(limit))
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "ts_code": row["ts_code"],
                "name": row["name"],
                "industry": row["industry"],
                "start_date": row["start_date"],
                "end_date": row["end_date"],
                "window": row["window"],
                "chunk_type": row["chunk_type"],
                "summary": json.loads(row["summary_json"]),
                "next_day_ohlc": json.loads(row["next_day_ohlc_json"]),
            }
            for row in rows
        ]


def build_pattern_store(
    data_client: TushareClient,
    store_path: str | Path,
    start_date: str,
    end_date: str,
    windows: tuple[int, ...] = (1, 3, 5, 9),
    horizons: tuple[int, ...] = (1,),
    stock_limit: int | None = None,
    chunk_mode: str = "fixed",
    reset: bool = True,
) -> dict[str, Any]:
    """全市场拉取历史行情，按交易日窗口预处理并写入离线库。"""

    store = PatternStore(store_path)
    store.ensure_schema()
    if reset:
        store.clear()

    stock_info = data_client.stock_basic(limit=stock_limit)
    store.upsert_stock_info(stock_info)
    trade_dates = data_client.open_trade_dates(start_date=start_date, end_date=end_date)
    inserted = 0
    failed: list[dict[str, str]] = []
    for _, stock in stock_info.iterrows():
        ts_code = str(stock["ts_code"])
        try:
            frame = data_client.load_stock_frames(
                [ts_code],
                start_date=start_date,
                end_date=end_date,
                include_basic=True,
            )[ts_code]
            records = build_pattern_records_for_stock(
                frame=frame,
                ts_code=ts_code,
                name=str(stock.get("name", ts_code)),
                industry=none_if_nan(stock.get("industry")),
                trade_dates=trade_dates,
                windows=windows,
                chunk_mode=chunk_mode,
            )
            inserted += store.insert_patterns(records)
        except Exception as exc:
            failed.append({"ts_code": ts_code, "error": str(exc)})
    stats = store.stats()
    stats.update({"inserted": inserted, "failed": failed[:20], "failed_count": len(failed)})
    return stats


def build_pattern_records_for_stock(
    frame: pd.DataFrame,
    ts_code: str,
    name: str,
    industry: str | None,
    trade_dates: list[str],
    windows: tuple[int, ...],
    horizons: tuple[int, ...] = (1,),
    chunk_mode: str = "fixed",
) -> list[dict[str, Any]]:
    """为单只股票生成全部待入库历史窗口记录。"""

    clean = prepare_price_frame(frame)
    if clean.empty:
        return []
    records: list[dict[str, Any]] = []
    slices = generate_window_slices(clean, trade_dates, windows, chunk_mode=chunk_mode)
    for window_slice in slices:
        anchor_index = window_slice.end - 1
        if anchor_index + 1 >= len(clean):
            continue
        feature = build_window_feature(clean.iloc[window_slice.start : window_slice.end], ts_code)
        record = feature.to_record()
        record.update(
            {
                "name": name,
                "industry": industry,
                "window": window_slice.window,
                "chunk_type": window_slice.chunk_type,
                "next_day_ohlc": compute_next_day_ohlc(clean, anchor_index),
                "future_returns": {},
                "max_drawdowns": {},
            }
        )
        records.append(record)
    return records


def dumps_json(value: Any) -> str:
    """把包含 numpy 标量的对象安全转成 JSON。"""

    return json.dumps(value, ensure_ascii=False, default=to_json_scalar)


def ensure_column(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    definition: str,
) -> None:
    """SQLite 轻量迁移：缺列时追加列。"""

    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def to_json_scalar(value: Any) -> Any:
    """把 numpy 标量转换为 Python 标量。"""

    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def none_if_nan(value: Any) -> str | None:
    """把 pandas NaN 转换为 None，其余值转字符串。"""

    if value is None:
        return None
    if pd.isna(value):
        return None
    return str(value)
