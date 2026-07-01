"""Runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """集中保存 Agent 运行所需的环境变量配置。"""

    tushare_token: str | None
    tushare_http_url: str
    llm_model: str
    lookback_window: int
    history_window: int
    top_k: int
    screen_limit: int
    screen_pool_limit: int
    screen_min_amount: float
    screen_min_turnover_rate: float
    screen_min_abs_pct_chg: float
    pattern_store_path: str
    pattern_windows: tuple[int, ...]
    pattern_chunk_mode: str
    api_retrieval_mode: str
    api_embedding_model: str
    api_keyword_weight: float
    api_embedding_weight: float
    api_embedding_local_files_only: bool
    api_embedding_candidate_count: int

    @classmethod
    def from_env(cls) -> Settings:
        """从环境变量读取配置，并填充合理默认值。"""

        return cls(
            tushare_token=os.getenv("TUSHARE_TOKEN"),
            tushare_http_url=os.getenv(
                "TUSHARE_HTTP_URL", "https://tushare.data.godscode.com.cn"
            ),
            llm_model=os.getenv("SPA_LLM_MODEL", "gpt-4.1-mini"),
            lookback_window=_int_env("SPA_LOOKBACK_WINDOW", 9),
            history_window=_int_env("SPA_HISTORY_WINDOW", 9),
            top_k=_int_env("SPA_TOP_K", 20),
            screen_limit=_int_env("SPA_SCREEN_LIMIT", 5),
            screen_pool_limit=_int_env("SPA_SCREEN_POOL_LIMIT", 200),
            screen_min_amount=_float_env("SPA_SCREEN_MIN_AMOUNT", 0.0),
            screen_min_turnover_rate=_float_env("SPA_SCREEN_MIN_TURNOVER_RATE", 0.0),
            screen_min_abs_pct_chg=_float_env("SPA_SCREEN_MIN_ABS_PCT_CHG", 0.0),
            pattern_store_path=os.getenv(
                "SPA_PATTERN_STORE_PATH",
                ".cache/pattern_store.sqlite",
            ),
            pattern_windows=_int_tuple_env("SPA_PATTERN_WINDOWS", (1, 3, 5, 9)),
            pattern_chunk_mode=os.getenv("SPA_PATTERN_CHUNK_MODE", "fixed"),
            api_retrieval_mode=os.getenv("SPA_API_RETRIEVAL_MODE", "hybrid"),
            api_embedding_model=os.getenv(
                "SPA_API_EMBEDDING_MODEL",
                "Qwen/Qwen3-Embedding-0.6B",
            ),
            api_keyword_weight=_float_env("SPA_API_KEYWORD_WEIGHT", 0.55),
            api_embedding_weight=_float_env("SPA_API_EMBEDDING_WEIGHT", 0.45),
            api_embedding_local_files_only=_bool_env(
                "SPA_API_EMBEDDING_LOCAL_FILES_ONLY",
                True,
            ),
            api_embedding_candidate_count=_int_env("SPA_API_EMBEDDING_CANDIDATE_COUNT", 16),
        )


def _int_env(name: str, default: int) -> int:
    """读取整数环境变量，空值使用默认值，非法值抛错。"""

    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _float_env(name: str, default: float) -> float:
    """读取浮点数环境变量，空值使用默认值，非法值抛错。"""

    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _int_tuple_env(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """读取逗号分隔整数环境变量，例如 3,6,9。"""

    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be comma separated integers, got {value!r}") from exc
    if not parsed:
        return default
    return parsed


def _bool_env(name: str, default: bool) -> bool:
    """读取布尔环境变量，支持 1/true/yes/on 和 0/false/no/off。"""

    value = os.getenv(name)
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")
