from __future__ import annotations

import numpy as np

from stock_pattern_agent.retrieval import (
    retrieve_hierarchical_patterns,
    retrieve_similar_patterns,
    similarity,
)


def test_cosine_similarity_prefers_same_direction() -> None:
    query = {"vector": np.array([1.0, 2.0, 3.0])}
    windows = [
        {
            "ts_code": "A",
            "start_date": "1",
            "end_date": "2",
            "vector": np.array([1.0, 2.0, 3.0]),
        },
        {
            "ts_code": "B",
            "start_date": "1",
            "end_date": "2",
            "vector": np.array([-1.0, -2.0, -3.0]),
        },
    ]

    matches = retrieve_similar_patterns(query, windows, top_k=1)

    assert matches[0]["ts_code"] == "A"
    assert matches[0]["similarity"] > 0.99


def test_correlation_similarity() -> None:
    score = similarity(
        np.array([1.0, 2.0, 3.0]),
        np.array([2.0, 4.0, 6.0]),
        metric="correlation",
    )

    assert score > 0.99


def test_retrieve_hierarchical_patterns_requires_same_anchor() -> None:
    query_features = {
        3: {"vector": np.array([1.0, 0.0])},
        1: {"vector": np.array([0.5])},
    }
    windows = [
        {
            "ts_code": "000001.SZ",
            "start_date": "20260101",
            "end_date": "20260103",
            "window": 3,
            "vector": np.array([1.0, 0.0]),
            "summary": {"total_return": 0.1},
        },
        {
            "ts_code": "000001.SZ",
            "start_date": "20260103",
            "end_date": "20260103",
            "window": 1,
            "vector": np.array([0.5]),
            "summary": {"total_return": 0.0},
        },
        {
            "ts_code": "000002.SZ",
            "start_date": "20260101",
            "end_date": "20260103",
            "window": 3,
            "vector": np.array([1.0, 0.0]),
            "summary": {"total_return": 0.1},
        },
    ]

    matches = retrieve_hierarchical_patterns(query_features, windows, [3, 1], top_k=5)

    assert len(matches) == 1
    assert matches[0]["ts_code"] == "000001.SZ"
    assert matches[0]["hierarchy_windows"] == [3, 1]
