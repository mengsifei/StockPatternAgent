from __future__ import annotations

import json

import numpy as np

from stock_pattern_agent.data.tushare_catalog import (
    TushareCatalog,
    build_embedding_provider,
    enrich_spec_from_doc_markdown,
    parse_skill_index_markdown,
    refresh_catalog_from_skill_markdown,
    refresh_catalog_from_url,
)


class FakeEmbeddingProvider:
    model_name = "fake-embedding"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            if "聪明钱动作" in text or "moneyflow" in text or "资金流向" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=float)


def test_built_in_catalog_searches_moneyflow() -> None:
    catalog = TushareCatalog.built_in()

    results = catalog.search("资金流向", top_k=3)

    assert any(spec.api_name == "moneyflow" for spec in results)


def test_hybrid_catalog_search_uses_embedding_provider() -> None:
    catalog = TushareCatalog.built_in()

    results = catalog.search_with_scores(
        "聪明钱动作",
        top_k=3,
        mode="hybrid",
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert results[0].spec.api_name == "moneyflow"
    assert results[0].embedding_score is not None
    assert results[0].embedding_score > 0.9
    assert results[0].retrieval_mode == "hybrid"


def test_build_embedding_provider_falls_back_on_include_prompt(monkeypatch) -> None:
    import stock_pattern_agent.data.tushare_catalog as catalog_module

    class BrokenSentenceTransformerProvider:
        def __init__(self, model_name: str, local_files_only: bool = True) -> None:
            raise TypeError(
                "Pooling.__init__() got an unexpected keyword argument 'include_prompt'"
            )

    class FallbackProvider:
        model_name = "fake-model:transformers"

        def __init__(self, model_name: str, local_files_only: bool = True) -> None:
            self.model_name = f"{model_name}:transformers"

        def embed_texts(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 2), dtype=float)

    monkeypatch.setattr(
        catalog_module,
        "SentenceTransformerEmbeddingProvider",
        BrokenSentenceTransformerProvider,
    )
    monkeypatch.setattr(
        catalog_module,
        "TransformersEmbeddingProvider",
        FallbackProvider,
    )

    provider, status = build_embedding_provider(
        "hybrid",
        "fake-model",
        local_files_only=False,
    )

    assert provider is not None
    assert status["available"] is True
    assert status["provider"] == "transformers"


def test_catalog_validates_fields() -> None:
    catalog = TushareCatalog.built_in()

    catalog.validate_call(
        "daily",
        params={"ts_code": "000001.SZ", "start_date": "20260101", "end_date": "20260131"},
        fields=["ts_code", "trade_date", "close"],
    )


def test_refresh_catalog_from_file_url(tmp_path) -> None:
    source = tmp_path / "catalog.json"
    output = tmp_path / "out.json"
    source.write_text(
        json.dumps(
            {
                "apis": [
                    {
                        "api_name": "custom_api",
                        "title": "自定义接口",
                        "description": "测试接口",
                        "params": ["ts_code"],
                        "fields": ["ts_code", "value"],
                        "tags": ["测试"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    catalog = refresh_catalog_from_url(source.as_uri(), output)

    assert catalog.get("custom_api") is not None
    assert output.exists()


def test_parse_skill_index_markdown() -> None:
    markdown = "\n".join(
        [
            "# 接口列表",
            "",
            "| 接口 | 标题 | 分类 | 描述 |",
            "| :--- | :--- | :--- | :--- |",
            (
                "| [daily](https://tushare.pro/wctapi/documents/27.md) "
                "| 历史日线 | 股票数据,行情数据 | 获取股票行情数据 |"
            ),
            (
                "| [moneyflow](https://tushare.pro/wctapi/documents/170.md) "
                "| 个股资金流向 | 股票数据,资金流向数据 | 获取资金流向 |"
            ),
        ]
    )

    specs = parse_skill_index_markdown(markdown)

    assert [spec.api_name for spec in specs] == ["daily", "moneyflow"]
    assert specs[0].title == "历史日线"
    assert specs[0].tags == ["股票数据", "行情数据"]
    assert specs[1].doc_url == "https://tushare.pro/wctapi/documents/170.md"


def test_enrich_spec_from_doc_markdown() -> None:
    spec = parse_skill_index_markdown(
        "| [daily](https://tushare.pro/wctapi/documents/27.md) "
        "| 历史日线 | 股票数据,行情数据 | 获取股票行情数据 |"
    )[0]
    doc_markdown = """
## A股日线行情

接口：daily
描述：获取股票行情数据

**输入参数**

名称 | 类型 | 必选 | 描述
---- | ---- | ---- | ----
ts_code | str | N | 股票代码
trade_date | str | N | 交易日期
start_date | str | N | 开始日期
end_date | str | N | 结束日期

**输出参数**

名称 | 类型 | 描述
--- | ---- | ----
ts_code | str | 股票代码
trade_date | str | 交易日期
close | float | 收盘价
"""

    enriched = enrich_spec_from_doc_markdown(spec, doc_markdown)

    assert enriched.params == ["ts_code", "trade_date", "start_date", "end_date"]
    assert enriched.required_params == []
    assert enriched.field_names == ["ts_code", "trade_date", "close"]
    assert enriched.fields[-1].description == "收盘价"


def test_refresh_catalog_from_skill_markdown_file_url(tmp_path) -> None:
    doc = tmp_path / "daily.md"
    index = tmp_path / "数据接口.md"
    output = tmp_path / "catalog.json"
    doc.write_text(
        """
## A股日线行情

描述：获取股票行情数据

**输入参数**

名称 | 类型 | 必选 | 描述
---- | ---- | ---- | ----
ts_code | str | Y | 股票代码
start_date | str | N | 开始日期
end_date | str | N | 结束日期

**输出参数**

名称 | 类型 | 描述
--- | ---- | ----
ts_code | str | 股票代码
close | float | 收盘价
""",
        encoding="utf-8",
    )
    index.write_text(
        f"""
| 接口 | 标题 | 分类 | 描述 |
| :--- | :--- | :--- | :--- |
| [daily]({doc.as_uri()}) | 历史日线 | 股票数据,行情数据 | 获取股票行情数据 |
""",
        encoding="utf-8",
    )

    catalog = refresh_catalog_from_skill_markdown(
        index_url=index.as_uri(),
        output_path=output,
        include_docs=True,
    )

    daily = catalog.get("daily")
    assert daily is not None
    assert daily.params == ["ts_code", "start_date", "end_date"]
    assert daily.required_params == ["ts_code"]
    assert daily.field_names == ["ts_code", "close"]
    assert output.exists()
