"""Historical pattern retrieval."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

MetricName = Literal["cosine", "correlation"]


def retrieve_similar_patterns(
    query_feature: dict[str, Any],
    historical_windows: list[dict[str, Any]],
    top_k: int = 20,
    metric: MetricName = "cosine",
) -> list[dict[str, Any]]:
    """计算 query 与历史窗口相似度，并返回 Top-K 片段。"""

    query_vector = np.asarray(query_feature["vector"], dtype=float)
    scored: list[dict[str, Any]] = []
    for window in historical_windows:
        candidate = np.asarray(window["vector"], dtype=float)
        score = similarity(query_vector, candidate, metric)
        record = {
            "ts_code": window["ts_code"],
            "start_date": window["start_date"],
            "end_date": window["end_date"],
            "similarity": score,
            "future_returns": window.get("future_returns", {}),
            "max_drawdowns": window.get("max_drawdowns", {}),
            "next_day_ohlc": window.get("next_day_ohlc", {}),
            "feature_summary": window.get("summary", {}),
        }
        scored.append(record)

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    return scored[:top_k]


def retrieve_hierarchical_patterns(
    query_features: dict[int, dict[str, Any]],
    historical_windows: list[dict[str, Any]],
    hierarchy_windows: list[int],
    top_k: int = 20,
    metric: MetricName = "cosine",
) -> list[dict[str, Any]]:
    """按同一股票和同一结束日聚合多窗口相似度，返回层级相似片段。"""

    requested = [int(window) for window in hierarchy_windows if int(window) in query_features]
    if not requested:
        return []

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for window in historical_windows:
        window_size = int(window.get("window") or 0)
        if window_size not in requested:
            continue
        query_vector = np.asarray(query_features[window_size]["vector"], dtype=float)
        candidate = np.asarray(window["vector"], dtype=float)
        if candidate.shape != query_vector.shape:
            continue
        score = similarity(query_vector, candidate, metric)
        key = (str(window["ts_code"]), str(window["end_date"]))
        group = grouped.setdefault(
            key,
            {
                "ts_code": window["ts_code"],
                "name": window.get("name") or window["ts_code"],
                "industry": window.get("industry"),
                "end_date": window["end_date"],
                "windows": {},
            },
        )
        group["windows"][window_size] = {
            "start_date": window["start_date"],
            "end_date": window["end_date"],
            "window": window_size,
            "chunk_type": window.get("chunk_type", "fixed"),
            "similarity": score,
            "feature_summary": window.get("summary", {}),
            "next_day_ohlc": window.get("next_day_ohlc", {}),
        }

    ranked = []
    for group in grouped.values():
        if any(window not in group["windows"] for window in requested):
            continue
        ranked.append(build_hierarchical_match(group, requested))

    ranked.sort(key=lambda item: item["similarity"], reverse=True)
    return ranked[:top_k]


def build_hierarchical_match(group: dict[str, Any], hierarchy_windows: list[int]) -> dict[str, Any]:
    """把同一锚点的多个窗口合成为一个层级匹配结果。"""

    weights = {window: float(window) for window in hierarchy_windows}
    weight_sum = sum(weights.values()) or 1.0
    score = sum(
        group["windows"][window]["similarity"] * weights[window]
        for window in hierarchy_windows
    ) / weight_sum
    main_window = max(hierarchy_windows)
    main = group["windows"][main_window]
    return {
        "ts_code": group["ts_code"],
        "name": group.get("name") or group["ts_code"],
        "industry": group.get("industry"),
        "start_date": main["start_date"],
        "end_date": group["end_date"],
        "window": main_window,
        "chunk_type": "hierarchical",
        "similarity": float(score),
        "hierarchy_windows": hierarchy_windows,
        "hierarchy_scores": {
            str(window): float(group["windows"][window]["similarity"])
            for window in hierarchy_windows
        },
        "hierarchy_segments": {
            str(window): {
                "start_date": group["windows"][window]["start_date"],
                "end_date": group["windows"][window]["end_date"],
                "similarity": float(group["windows"][window]["similarity"]),
            }
            for window in hierarchy_windows
        },
        "next_day_ohlc": main.get("next_day_ohlc", {}),
        "feature_summary": main.get("feature_summary", {}),
        "future_returns": {},
        "max_drawdowns": {},
    }


def similarity(left: np.ndarray, right: np.ndarray, metric: MetricName = "cosine") -> float:
    """按指定算法计算两个等长特征向量的相似度。"""

    left = np.nan_to_num(left.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    right = np.nan_to_num(right.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    if left.shape != right.shape:
        raise ValueError(f"Vector shapes do not match: {left.shape} vs {right.shape}")
    if metric == "cosine":
        return cosine_similarity(left, right)
    if metric == "correlation":
        return correlation_similarity(left, right)
    raise ValueError(f"Unsupported metric: {metric}")


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """计算余弦相似度，零向量返回 0。"""

    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def correlation_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """计算 Pearson 相关系数，常数向量返回 0。"""

    if np.nanstd(left) == 0.0 or np.nanstd(right) == 0.0:
        return 0.0
    value = np.corrcoef(left, right)[0, 1]
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return float(value)
