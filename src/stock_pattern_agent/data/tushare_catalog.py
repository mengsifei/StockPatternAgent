"""Tushare 接口目录和字段字典。"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from html import unescape
from pathlib import Path
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class TushareFieldSpec:
    """描述一个 Tushare 输出字段。"""

    name: str
    description: str = ""
    dtype: str = ""


@dataclass(frozen=True)
class TushareApiSpec:
    """描述一个 Tushare Pro API 的用途、参数和字段。"""

    api_name: str
    title: str
    description: str
    params: list[str] = field(default_factory=list)
    required_params: list[str] = field(default_factory=list)
    fields: list[TushareFieldSpec] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    doc_url: str | None = None

    @property
    def field_names(self) -> list[str]:
        """返回该接口已知输出字段名。"""

        return [field_spec.name for field_spec in self.fields]

    def to_record(self) -> dict[str, Any]:
        """把接口说明转成可 JSON 序列化的字典。"""

        return asdict(self)

    def summary_text(self) -> str:
        """生成用于本地检索的文本摘要。"""

        field_text = " ".join(
            " ".join(
                part
                for part in (field_spec.name, field_spec.description, field_spec.dtype)
                if part
            )
            for field_spec in self.fields
        )
        parts = [
            self.api_name,
            self.title,
            self.description,
            " ".join(self.tags),
            " ".join(self.params),
            field_text,
        ]
        return " ".join(part for part in parts if part).lower()


class EmbeddingProvider(Protocol):
    """用于 catalog 语义检索的 embedding provider。"""

    model_name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """把文本批量转为二维向量。"""


@dataclass(frozen=True)
class TushareSearchResult:
    """Tushare API 检索结果，包含关键词、embedding 和融合分。"""

    spec: TushareApiSpec
    keyword_score: float
    embedding_score: float | None
    hybrid_score: float
    matched_tokens: list[str]
    retrieval_mode: str
    embedding_model: str | None = None
    embedding_available: bool = False

    def reason(self) -> str:
        """生成适合写入 plan 的检索原因。"""

        parts = [
            f"hybrid={self.hybrid_score:.4f}",
            f"keyword={self.keyword_score:.4f}",
        ]
        if self.embedding_score is not None:
            parts.append(f"embedding={self.embedding_score:.4f}")
        if self.matched_tokens:
            parts.append(f"matched={','.join(self.matched_tokens[:8])}")
        if self.embedding_model and self.embedding_available:
            parts.append(f"model={self.embedding_model}")
        return "；".join(parts)

    def to_summary(self) -> dict[str, Any]:
        """转换为可写入日志或 JSON 的摘要。"""

        return {
            "api_name": self.spec.api_name,
            "title": self.spec.title,
            "description": self.spec.description,
            "hybrid_score": self.hybrid_score,
            "keyword_score": self.keyword_score,
            "embedding_score": self.embedding_score,
            "matched_tokens": self.matched_tokens,
            "retrieval_mode": self.retrieval_mode,
            "embedding_model": self.embedding_model,
            "embedding_available": self.embedding_available,
        }


class SentenceTransformerEmbeddingProvider:
    """基于 sentence-transformers 的本地 embedding provider。"""

    def __init__(self, model_name: str, local_files_only: bool = True) -> None:
        """延迟加载指定 embedding 模型。"""

        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        resolved_model = resolve_model_path(model_name, local_files_only)
        try:
            self._model = SentenceTransformer(
                resolved_model,
                local_files_only=local_files_only,
            )
        except TypeError as exc:
            if "local_files_only" not in str(exc):
                raise
            with huggingface_offline(local_files_only):
                self._model = SentenceTransformer(resolved_model)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """调用 sentence-transformers encode，并返回 float ndarray。"""

        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=float)


class TransformersEmbeddingProvider:
    """兼容 sentence-transformers 配置不匹配时的 transformers fallback。"""

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        local_files_only: bool = True,
    ) -> None:
        """加载 Hugging Face tokenizer 和 model。"""

        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = f"{model_name}:transformers"
        self.max_length = max_length
        self._torch = torch
        resolved_model = resolve_model_path(model_name, local_files_only)
        self._tokenizer = AutoTokenizer.from_pretrained(
            resolved_model,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self._model = AutoModel.from_pretrained(
            resolved_model,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self._model.eval()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """用 attention mask mean pooling 生成归一化文本向量。"""

        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            outputs = self._model(**inputs)
        hidden = outputs.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vectors = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
        return vectors.cpu().numpy().astype(float)


@dataclass
class TushareCatalog:
    """保存和检索 Tushare API 字典。"""

    apis: dict[str, TushareApiSpec]

    @classmethod
    def built_in(cls) -> TushareCatalog:
        """加载项目内置的核心 Tushare API 字典。"""

        return cls({spec.api_name: spec for spec in built_in_api_specs()})

    @classmethod
    def from_records(cls, records: list[dict[str, Any]]) -> TushareCatalog:
        """从 JSON 记录构造 catalog。"""

        specs = [api_spec_from_record(record) for record in records]
        return cls({spec.api_name: spec for spec in specs})

    @classmethod
    def load(cls, path: Path | None = None) -> TushareCatalog:
        """优先读取本地 catalog 文件，不存在时回退到内置字典。"""

        catalog_path = path or default_catalog_path()
        if catalog_path.exists():
            return cls.from_records(read_catalog_records(catalog_path))
        return cls.built_in()

    def save(self, path: Path | None = None) -> Path:
        """把 catalog 保存为 JSON 文件并返回路径。"""

        catalog_path = path or default_catalog_path()
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        sorted_specs = sorted(self.apis.values(), key=lambda item: item.api_name)
        records = [spec.to_record() for spec in sorted_specs]
        catalog_path.write_text(
            json.dumps({"apis": records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return catalog_path

    def merged(self, other: TushareCatalog) -> TushareCatalog:
        """合并两个 catalog，后者同名接口覆盖前者。"""

        merged = dict(self.apis)
        merged.update(other.apis)
        return TushareCatalog(merged)

    def get(self, api_name: str) -> TushareApiSpec | None:
        """按接口名获取接口说明。"""

        return self.apis.get(api_name)

    def search(self, query: str, top_k: int = 8) -> list[TushareApiSpec]:
        """按关键词在接口名、说明、参数和字段里检索相关 API。"""

        return [result.spec for result in self.search_with_scores(query, top_k=top_k)]

    def search_with_scores(
        self,
        query: str,
        top_k: int = 8,
        mode: str = "keyword",
        embedding_provider: EmbeddingProvider | None = None,
        keyword_weight: float = 0.55,
        embedding_weight: float = 0.45,
        embedding_candidate_count: int = 16,
    ) -> list[TushareSearchResult]:
        """按关键词、embedding 或 hybrid 策略检索相关 API。"""

        normalized_mode = normalize_retrieval_mode(mode)
        tokens = tokenize_query(query)
        keyword_rows: list[tuple[float, list[str], TushareApiSpec]] = []
        for spec in self.apis.values():
            score, matched_tokens = keyword_score_for_spec(spec, tokens)
            keyword_rows.append((score, matched_tokens, spec))

        max_keyword = max((score for score, _, _ in keyword_rows), default=0.0) or 1.0
        embedding_candidate_indices = select_embedding_candidate_indices(
            keyword_rows,
            mode=normalized_mode,
            candidate_count=embedding_candidate_count,
        )
        embedding_scores = self._embedding_scores(
            query=query,
            specs=[keyword_rows[index][2] for index in embedding_candidate_indices],
            mode=normalized_mode,
            embedding_provider=embedding_provider,
        )
        embedding_score_by_index = (
            dict(zip(embedding_candidate_indices, embedding_scores, strict=True))
            if embedding_scores is not None
            else {}
        )
        embedding_available = bool(embedding_score_by_index)
        provider_name = getattr(embedding_provider, "model_name", None)

        results = []
        for index, (raw_keyword_score, matched_tokens, spec) in enumerate(keyword_rows):
            keyword_score = raw_keyword_score / max_keyword
            embedding_score = embedding_score_by_index.get(index)
            hybrid_score = combine_scores(
                mode=normalized_mode,
                keyword_score=keyword_score,
                embedding_score=embedding_score,
                keyword_weight=keyword_weight,
                embedding_weight=embedding_weight,
            )
            if hybrid_score <= 0:
                continue
            results.append(
                TushareSearchResult(
                    spec=spec,
                    keyword_score=float(keyword_score),
                    embedding_score=embedding_score,
                    hybrid_score=float(hybrid_score),
                    matched_tokens=matched_tokens,
                    retrieval_mode=normalized_mode,
                    embedding_model=provider_name,
                    embedding_available=embedding_available,
                )
            )
        results.sort(
            key=lambda item: (
                item.hybrid_score,
                item.keyword_score,
                item.spec.api_name,
            ),
            reverse=True,
        )
        return results[:top_k]

    def _embedding_scores(
        self,
        query: str,
        specs: list[TushareApiSpec],
        mode: str,
        embedding_provider: EmbeddingProvider | None,
    ) -> list[float] | None:
        """计算 query 与每个 API 摘要的 embedding 相似度。"""

        if mode not in {"embedding", "hybrid"} or embedding_provider is None:
            return None
        texts = [query, *[spec.summary_text() for spec in specs]]
        vectors = embedding_provider.embed_texts(texts)
        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise ValueError("Embedding provider must return one vector per input text.")
        query_vector = vectors[0]
        scores = []
        for candidate_vector in vectors[1:]:
            cosine = cosine_similarity(query_vector, candidate_vector)
            scores.append((cosine + 1.0) / 2.0)
        return scores

    def validate_call(
        self,
        api_name: str,
        params: dict[str, Any],
        fields: list[str] | None = None,
    ) -> None:
        """检查动态调用是否命中已知接口、必填参数和字段白名单。"""

        spec = self.get(api_name)
        if spec is None:
            raise ValueError(f"Unknown Tushare api: {api_name}")
        missing = [name for name in spec.required_params if not params.get(name)]
        if missing:
            raise ValueError(f"{api_name} missing required params: {missing}")
        if fields and spec.field_names:
            unknown_fields = sorted(set(fields).difference(spec.field_names))
            if unknown_fields:
                raise ValueError(f"{api_name} unknown fields: {unknown_fields}")


DEFAULT_TUSHARE_SKILL_INDEX_URL = (
    "https://raw.githubusercontent.com/waditu/tushare-data/master/"
    "tushare/references/%E6%95%B0%E6%8D%AE%E6%8E%A5%E5%8F%A3.md"
)
DEFAULT_API_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def normalize_retrieval_mode(mode: str) -> str:
    """规范 API catalog 检索模式。"""

    normalized = (mode or "keyword").strip().lower()
    if normalized not in {"keyword", "embedding", "hybrid"}:
        raise ValueError(f"Unsupported catalog retrieval mode: {mode!r}")
    return normalized


def combine_scores(
    mode: str,
    keyword_score: float,
    embedding_score: float | None,
    keyword_weight: float,
    embedding_weight: float,
) -> float:
    """按检索模式融合关键词分和 embedding 分。"""

    normalized_mode = normalize_retrieval_mode(mode)
    if normalized_mode == "keyword":
        return keyword_score
    if normalized_mode == "embedding":
        return float(embedding_score or 0.0)
    if embedding_score is None:
        return keyword_score
    weight_sum = keyword_weight + embedding_weight
    if weight_sum <= 0:
        return keyword_score
    return (
        keyword_score * keyword_weight
        + float(embedding_score) * embedding_weight
    ) / weight_sum


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """计算两个向量的余弦相似度，零向量返回 0。"""

    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


@contextmanager
def huggingface_offline(enabled: bool) -> Iterator[None]:
    """临时开启 Hugging Face offline 模式，避免本地缓存读取时触发网络重试。"""

    if not enabled:
        yield
        return

    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    old_values = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        yield
    finally:
        for name, old_value in old_values.items():
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


def resolve_model_path(model_name: str, local_files_only: bool) -> str:
    """本地优先时把 Hugging Face repo id 解析为本地 snapshot 路径。"""

    if not local_files_only or "/" not in model_name:
        return model_name
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id=model_name,
            local_files_only=True,
        )
    except Exception:
        return model_name


def build_embedding_provider(
    mode: str,
    model_name: str | None = None,
    local_files_only: bool = True,
) -> tuple[EmbeddingProvider | None, dict[str, Any]]:
    """按检索模式尝试加载 embedding provider，失败时返回状态说明。"""

    normalized_mode = normalize_retrieval_mode(mode)
    resolved_model = model_name or os.getenv(
        "SPA_API_EMBEDDING_MODEL",
        DEFAULT_API_EMBEDDING_MODEL,
    )
    if normalized_mode == "keyword":
        return None, {
            "enabled": False,
            "available": False,
            "model": resolved_model,
            "local_files_only": local_files_only,
            "reason": "keyword mode",
        }
    if local_files_only:
        try:
            provider = TransformersEmbeddingProvider(
                resolved_model,
                local_files_only=True,
            )
        except Exception as exc:
            return None, {
                "enabled": True,
                "available": False,
                "model": resolved_model,
                "local_files_only": True,
                "provider": "transformers",
                "reason": str(exc),
            }
        return provider, {
            "enabled": True,
            "available": True,
            "model": resolved_model,
            "local_files_only": True,
            "provider": "transformers",
            "reason": "local_files_only transformers provider",
        }
    try:
        provider = SentenceTransformerEmbeddingProvider(
            resolved_model,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        if "include_prompt" in str(exc):
            try:
                provider = TransformersEmbeddingProvider(
                    resolved_model,
                    local_files_only=local_files_only,
                )
            except Exception as fallback_exc:
                return None, {
                    "enabled": True,
                    "available": False,
                    "model": resolved_model,
                    "local_files_only": local_files_only,
                    "reason": (
                        "sentence-transformers failed with include_prompt; "
                        f"transformers fallback failed: {fallback_exc}"
                    ),
                }
            return provider, {
                "enabled": True,
                "available": True,
                "model": resolved_model,
                "local_files_only": local_files_only,
                "provider": "transformers",
                "reason": "sentence-transformers include_prompt fallback",
            }
        return None, {
            "enabled": True,
            "available": False,
            "model": resolved_model,
            "local_files_only": local_files_only,
            "provider": "sentence-transformers",
            "reason": str(exc),
        }
    return provider, {
        "enabled": True,
        "available": True,
        "model": resolved_model,
        "local_files_only": local_files_only,
        "provider": "sentence-transformers",
        "reason": "",
    }


def keyword_score_for_spec(
    spec_item: TushareApiSpec,
    tokens: list[str],
) -> tuple[float, list[str]]:
    """按字段权重计算关键词分，避免长文档靠重复词刷高分。"""

    weighted_fields = [
        (spec_item.api_name, 4.0),
        (spec_item.title, 5.0),
        (spec_item.description, 2.0),
        (" ".join(spec_item.tags), 3.0),
        (" ".join(spec_item.params), 0.8),
        (
            " ".join(
                " ".join(
                    part
                    for part in (field_spec.name, field_spec.description, field_spec.dtype)
                    if part
                )
                for field_spec in spec_item.fields
            ),
            0.6,
        ),
    ]
    score = 0.0
    matched_tokens = []
    for token in tokens:
        token_score = 0.0
        for raw_text, weight in weighted_fields:
            text = raw_text.lower()
            count = text.count(token)
            if count:
                token_score += weight * min(count, 2)
        if token_score > 0:
            matched_tokens.append(token)
            score += token_score
    return score, matched_tokens


def select_embedding_candidate_indices(
    keyword_rows: list[tuple[float, list[str], TushareApiSpec]],
    mode: str,
    candidate_count: int,
) -> list[int]:
    """选择需要进入 embedding 重排的 catalog 候选。"""

    normalized_mode = normalize_retrieval_mode(mode)
    if normalized_mode == "keyword":
        return []
    if normalized_mode == "embedding":
        return list(range(len(keyword_rows)))

    limit = max(int(candidate_count), 1)
    ranked = sorted(
        range(len(keyword_rows)),
        key=lambda index: (
            keyword_rows[index][0],
            keyword_rows[index][2].api_name,
        ),
        reverse=True,
    )
    positive = [index for index in ranked if keyword_rows[index][0] > 0]
    return (positive or ranked)[:limit]


def default_catalog_path() -> Path:
    """返回默认 catalog 缓存路径。"""

    configured = os.getenv("SPA_TUSHARE_CATALOG_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path.cwd() / ".cache" / "tushare_catalog.json"


def refresh_catalog_from_url(source_url: str, output_path: Path | None = None) -> TushareCatalog:
    """从 JSON URL 或 file URL 下载接口字典并保存到本地。"""

    with urllib.request.urlopen(source_url, timeout=30) as response:
        payload = response.read().decode("utf-8")
    data = json.loads(payload)
    records = extract_catalog_records(data)
    catalog = TushareCatalog.built_in().merged(TushareCatalog.from_records(records))
    catalog.save(output_path)
    return catalog


def refresh_catalog_from_skill_markdown(
    index_url: str = DEFAULT_TUSHARE_SKILL_INDEX_URL,
    output_path: Path | None = None,
    include_docs: bool = True,
    limit: int | None = None,
) -> TushareCatalog:
    """从 waditu/tushare-data 的 Markdown 文档生成并保存 catalog。"""

    index_markdown = read_text_from_url(index_url)
    specs = parse_skill_index_markdown(index_markdown)
    if limit is not None:
        specs = specs[:limit]
    if include_docs:
        specs = enrich_specs_from_remote_docs(specs)
    catalog = TushareCatalog.built_in().merged(
        TushareCatalog({spec.api_name: spec for spec in specs})
    )
    catalog.save(output_path)
    return catalog


def parse_skill_index_markdown(markdown: str) -> list[TushareApiSpec]:
    """解析 tushare-data/references/数据接口.md 的接口索引表。"""

    specs: list[TushareApiSpec] = []
    seen: set[str] = set()
    row_pattern = re.compile(
        r"^\|\s*\[([^\]]+)\]\(([^)]+)\)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(.*?)\s*\|$"
    )
    for line in markdown.splitlines():
        matched = row_pattern.match(line.strip())
        if not matched:
            continue
        api_name, doc_url, title, category, description = matched.groups()
        api_name = clean_markdown_text(api_name)
        if not api_name or api_name in seen:
            continue
        seen.add(api_name)
        tags = split_tags(clean_markdown_text(category))
        specs.append(
            TushareApiSpec(
                api_name=api_name,
                title=clean_markdown_text(title),
                description=clean_markdown_text(description),
                tags=tags,
                doc_url=doc_url.strip(),
            )
        )
    return specs


def enrich_specs_from_remote_docs(specs: list[TushareApiSpec]) -> list[TushareApiSpec]:
    """逐个读取接口文档 Markdown，并补充输入参数和输出字段。"""

    enriched: list[TushareApiSpec] = []
    for spec_item in specs:
        if not spec_item.doc_url:
            enriched.append(spec_item)
            continue
        try:
            doc_markdown = read_text_from_url(spec_item.doc_url)
            enriched.append(enrich_spec_from_doc_markdown(spec_item, doc_markdown))
        except Exception:
            enriched.append(spec_item)
    return enriched


def enrich_spec_from_doc_markdown(spec_item: TushareApiSpec, markdown: str) -> TushareApiSpec:
    """从单个 wctapi Markdown 文档补充接口参数、必填项和输出字段。"""

    params, required_params = parse_input_params(markdown)
    fields = parse_output_fields(markdown)
    description = spec_item.description
    doc_description = parse_doc_description(markdown)
    if doc_description:
        description = doc_description
    return TushareApiSpec(
        api_name=spec_item.api_name,
        title=spec_item.title,
        description=description,
        params=params or spec_item.params,
        required_params=required_params or spec_item.required_params,
        fields=fields or spec_item.fields,
        tags=spec_item.tags,
        doc_url=spec_item.doc_url,
    )


def parse_doc_description(markdown: str) -> str:
    """从接口文档中提取“描述：”后的说明文本。"""

    for line in markdown.splitlines():
        stripped = clean_markdown_text(line)
        if stripped.startswith("描述："):
            return stripped.removeprefix("描述：").strip()
        if stripped.startswith("数据说明："):
            return stripped.removeprefix("数据说明：").strip()
    return ""


def parse_input_params(markdown: str) -> tuple[list[str], list[str]]:
    """解析接口文档的输入参数表。"""

    rows = extract_markdown_table_after_marker(markdown, "输入参数")
    params: list[str] = []
    required_params: list[str] = []
    for row in rows:
        if len(row) < 3:
            continue
        name = clean_markdown_text(row[0])
        required = clean_markdown_text(row[2]).upper()
        if not name or name == "名称":
            continue
        params.append(name)
        if required == "Y":
            required_params.append(name)
    return params, required_params


def parse_output_fields(markdown: str) -> list[TushareFieldSpec]:
    """解析接口文档的输出参数表。"""

    rows = extract_markdown_table_after_marker(markdown, "输出参数")
    fields: list[TushareFieldSpec] = []
    for row in rows:
        if len(row) < 3:
            continue
        name = clean_markdown_text(row[0])
        dtype = clean_markdown_text(row[1])
        description = clean_markdown_text(row[-1])
        if not name or name == "名称":
            continue
        fields.append(TushareFieldSpec(name=name, dtype=dtype, description=description))
    return fields


def extract_markdown_table_after_marker(markdown: str, marker: str) -> list[list[str]]:
    """提取某个小节标题后紧跟的 Markdown 表格。"""

    lines = markdown.splitlines()
    marker_index = next(
        (index for index, line in enumerate(lines) if marker in line),
        None,
    )
    if marker_index is None:
        return []

    table_lines: list[str] = []
    for line in lines[marker_index + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("<br"):
            if table_lines:
                break
            continue
        if "|" not in stripped:
            if table_lines:
                break
            continue
        table_lines.append(stripped)

    rows: list[list[str]] = []
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells or all(is_markdown_separator(cell) for cell in cells):
            continue
        rows.append(cells)
    if rows and rows[0] and clean_markdown_text(rows[0][0]) == "名称":
        return rows[1:]
    return rows


def is_markdown_separator(cell: str) -> bool:
    """判断 Markdown 表格单元格是否是 --- 分隔符。"""

    return bool(re.fullmatch(r":?-{2,}:?", cell.strip()))


def read_text_from_url(source_url: str) -> str:
    """读取 http(s) 或 file URL 文本。"""

    with urllib.request.urlopen(source_url, timeout=30) as response:
        return response.read().decode("utf-8")


def clean_markdown_text(value: str) -> str:
    """清理 Markdown/HTML 残留标记，得到适合 catalog 检索的纯文本。"""

    text = unescape(value or "")
    text = text.replace("\\~", "~")
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_tags(category: str) -> list[str]:
    """把接口分类字段拆成 tags。"""

    return [item.strip() for item in re.split(r"[,，/]", category) if item.strip()]


def read_catalog_records(path: Path) -> list[dict[str, Any]]:
    """读取本地 JSON catalog 记录。"""

    data = json.loads(path.read_text(encoding="utf-8"))
    return extract_catalog_records(data)


def extract_catalog_records(data: Any) -> list[dict[str, Any]]:
    """从多种 JSON 形态中提取接口记录列表。"""

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("apis", "data", "items", "results"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise ValueError("Catalog JSON must be a list or contain an apis/data/items list.")


def api_spec_from_record(record: dict[str, Any]) -> TushareApiSpec:
    """把外部 JSON 记录规范化为 TushareApiSpec。"""

    api_name = str(record.get("api_name") or record.get("name") or "").strip()
    if not api_name:
        raise ValueError(f"Missing api_name in catalog record: {record}")

    raw_fields = record.get("fields") or record.get("outputs") or []
    fields = [field_spec_from_record(item) for item in normalize_field_records(raw_fields)]
    return TushareApiSpec(
        api_name=api_name,
        title=str(record.get("title") or record.get("name_cn") or api_name),
        description=str(record.get("description") or record.get("desc") or ""),
        params=list(record.get("params") or record.get("inputs") or []),
        required_params=list(record.get("required_params") or record.get("required") or []),
        fields=fields,
        tags=list(record.get("tags") or []),
        doc_url=record.get("doc_url"),
    )


def field_spec_from_record(record: dict[str, Any]) -> TushareFieldSpec:
    """把字段记录规范化为 TushareFieldSpec。"""

    return TushareFieldSpec(
        name=str(record.get("name") or record.get("field") or "").strip(),
        description=str(record.get("description") or record.get("desc") or ""),
        dtype=str(record.get("dtype") or record.get("type") or ""),
    )


def normalize_field_records(raw_fields: Any) -> list[dict[str, Any]]:
    """把字符串、列表、字典等字段表示统一成字段记录列表。"""

    if isinstance(raw_fields, str):
        return [{"name": item.strip()} for item in raw_fields.split(",") if item.strip()]
    if isinstance(raw_fields, dict):
        return [
            {"name": name, "description": desc}
            for name, desc in raw_fields.items()
        ]
    if isinstance(raw_fields, list):
        normalized = []
        for item in raw_fields:
            if isinstance(item, str):
                normalized.append({"name": item})
            elif isinstance(item, dict):
                normalized.append(item)
        return normalized
    return []


def tokenize_query(query: str) -> list[str]:
    """把中文/英文查询拆成 catalog 检索用关键词。"""

    normalized = query.lower().replace("_", " ")
    tokens = [token for token in normalized.split() if token]
    keyword_map = {
        "行情": ["daily", "价格", "开盘", "收盘", "成交"],
        "走势": ["daily", "价格", "收益"],
        "成交量": ["vol", "volume", "成交量"],
        "放量": ["vol", "volume", "成交量"],
        "换手": ["turnover", "换手"],
        "资金": ["moneyflow", "资金流向"],
        "流向": ["moneyflow", "资金流向"],
        "主力": ["moneyflow", "资金流向", "net_mf"],
        "净流入": ["moneyflow", "资金流向", "net_mf"],
        "聪明钱": ["moneyflow", "资金流向"],
        "指数": ["index", "指数"],
        "大盘": ["index", "指数"],
        "行业": ["industry", "行业", "index_classify"],
        "概念": ["concept", "概念"],
        "财务": ["fina", "income", "balancesheet", "cashflow", "财务"],
        "业绩": ["fina", "forecast", "express", "income", "业绩"],
        "涨停": ["limit", "涨跌停"],
        "跌停": ["limit", "涨跌停"],
        "分红": ["dividend", "分红"],
        "股东": ["holder", "股东"],
        "停复牌": ["suspend", "停复牌"],
    }
    for key, mapped in keyword_map.items():
        if key in normalized:
            tokens.extend(mapped)
    return list(dict.fromkeys(tokens)) or ["daily"]


def built_in_api_specs() -> list[TushareApiSpec]:
    """返回内置核心 API 字典，作为无法在线下载时的保底 catalog。"""

    return [
        spec(
            "stock_basic",
            "股票列表",
            "获取基础信息数据，包括股票代码、名称、地域、行业、上市日期等。",
            params=["exchange", "list_status", "fields"],
            fields="ts_code,symbol,name,area,industry,market,list_date",
            tags=["股票", "基础信息", "行业"],
        ),
        spec(
            "trade_cal",
            "交易日历",
            "获取各交易所交易日历，用于判断交易日和补齐日期范围。",
            params=["exchange", "start_date", "end_date", "is_open", "fields"],
            fields="exchange,cal_date,is_open,pretrade_date",
            tags=["日历", "交易日"],
        ),
        spec(
            "daily",
            "A股日线行情",
            "获取股票日线 OHLCV、涨跌幅和成交额。",
            params=["ts_code", "trade_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
            tags=["股票", "行情", "走势", "价格", "成交量"],
        ),
        spec(
            "weekly",
            "A股周线行情",
            "获取股票周线行情。",
            params=["ts_code", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
            tags=["股票", "行情", "周线"],
        ),
        spec(
            "monthly",
            "A股月线行情",
            "获取股票月线行情。",
            params=["ts_code", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
            tags=["股票", "行情", "月线"],
        ),
        spec(
            "daily_basic",
            "每日指标",
            "获取换手率、量比、市盈率、市净率、市值等每日基础指标。",
            params=["ts_code", "trade_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,turnover_rate,turnover_rate_f,volume_ratio,pe,pe_ttm,pb,total_mv,circ_mv",
            tags=["股票", "指标", "换手", "量比", "估值"],
        ),
        spec(
            "adj_factor",
            "复权因子",
            "获取股票复权因子，用于前复权或后复权价格调整。",
            params=["ts_code", "trade_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,adj_factor",
            tags=["股票", "复权"],
        ),
        spec(
            "moneyflow",
            "个股资金流向",
            "获取个股大单、小单、主力净流入等资金流向数据。",
            params=["ts_code", "trade_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,buy_sm_vol,buy_sm_amount,sell_sm_vol,sell_sm_amount,buy_lg_vol,buy_lg_amount,sell_lg_vol,sell_lg_amount,net_mf_vol,net_mf_amount",
            tags=["资金", "资金流向", "主力"],
        ),
        spec(
            "stk_limit",
            "每日涨跌停价格",
            "获取股票每日涨停价和跌停价。",
            params=["ts_code", "trade_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,pre_close,up_limit,down_limit",
            tags=["涨停", "跌停", "价格限制"],
        ),
        spec(
            "limit_list_d",
            "涨跌停股票列表",
            "获取单日涨停、跌停、炸板等股票列表。",
            params=[
                "trade_date",
                "ts_code",
                "limit_type",
                "exchange",
                "start_date",
                "end_date",
                "fields",
            ],
            fields="trade_date,ts_code,name,close,pct_chg,amp,fc_ratio,fl_ratio,fd_amount,first_time,last_time,open_times,strth,limit",
            tags=["涨停", "跌停", "市场情绪"],
        ),
        spec(
            "suspend_d",
            "每日停复牌信息",
            "获取股票每日停复牌状态。",
            params=["ts_code", "trade_date", "start_date", "end_date", "suspend_type", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,suspend_timing,suspend_type",
            tags=["停复牌", "风险"],
        ),
        spec(
            "index_basic",
            "指数基础信息",
            "获取指数代码、名称、市场和发布方信息。",
            params=["market", "publisher", "category", "fields"],
            fields="ts_code,name,fullname,market,publisher,index_type,category,base_date,base_point,list_date",
            tags=["指数", "基础信息", "大盘"],
        ),
        spec(
            "index_daily",
            "指数日线行情",
            "获取指数日线 OHLCV 和涨跌幅。",
            params=["ts_code", "trade_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,close,open,high,low,pre_close,change,pct_chg,vol,amount",
            tags=["指数", "大盘", "行情"],
        ),
        spec(
            "index_dailybasic",
            "指数每日指标",
            "获取指数估值、换手率和总市值等每日指标。",
            params=["ts_code", "trade_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,trade_date,total_mv,float_mv,total_share,float_share,free_share,turnover_rate,turnover_rate_f,pe,pe_ttm,pb",
            tags=["指数", "估值", "指标"],
        ),
        spec(
            "index_classify",
            "申万/中信/其他指数分类",
            "获取行业或主题指数分类。",
            params=["index_code", "level", "src", "fields"],
            fields="index_code,industry_name,level,industry_code,is_pub,parent_code,src",
            tags=["行业", "指数", "分类"],
        ),
        spec(
            "index_member",
            "指数成分股",
            "获取指数或行业指数成分股。",
            params=["index_code", "ts_code", "is_new", "fields"],
            fields="index_code,index_name,con_code,con_name,in_date,out_date,is_new",
            tags=["行业", "指数", "成分股"],
        ),
        spec(
            "concept",
            "概念列表",
            "获取股票概念分类列表。",
            params=["src", "fields"],
            fields="code,name,src",
            tags=["概念", "主题"],
        ),
        spec(
            "concept_detail",
            "概念成分股",
            "获取概念板块的成分股。",
            params=["id", "ts_code", "fields"],
            fields="id,concept_name,ts_code,name,in_date,out_date",
            tags=["概念", "主题", "成分股"],
        ),
        spec(
            "fina_indicator",
            "财务指标数据",
            "获取盈利、成长、偿债、现金流等财务指标。",
            params=["ts_code", "ann_date", "start_date", "end_date", "period", "fields"],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,eps,dt_eps,total_revenue_ps,roe,roa,grossprofit_margin,netprofit_margin,debt_to_assets,current_ratio,quick_ratio",
            tags=["财务", "业绩", "盈利", "估值"],
        ),
        spec(
            "income",
            "利润表",
            "获取上市公司利润表数据。",
            params=[
                "ts_code",
                "ann_date",
                "start_date",
                "end_date",
                "period",
                "report_type",
                "fields",
            ],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,total_revenue,revenue,oper_cost,n_income,n_income_attr_p,basic_eps,diluted_eps",
            tags=["财务", "利润", "业绩"],
        ),
        spec(
            "balancesheet",
            "资产负债表",
            "获取上市公司资产负债表数据。",
            params=[
                "ts_code",
                "ann_date",
                "start_date",
                "end_date",
                "period",
                "report_type",
                "fields",
            ],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,total_assets,total_liab,total_hldr_eqy_exc_min_int,total_cur_assets,total_cur_liab",
            tags=["财务", "资产负债", "偿债"],
        ),
        spec(
            "cashflow",
            "现金流量表",
            "获取上市公司现金流量表数据。",
            params=[
                "ts_code",
                "ann_date",
                "start_date",
                "end_date",
                "period",
                "report_type",
                "fields",
            ],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,net_profit,n_cashflow_act,n_cashflow_inv_act,n_cash_flows_fnc_act,c_free_cashflow",
            tags=["财务", "现金流"],
        ),
        spec(
            "forecast",
            "业绩预告",
            "获取上市公司业绩预告数据。",
            params=["ts_code", "ann_date", "start_date", "end_date", "period", "type", "fields"],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,type,p_change_min,p_change_max,net_profit_min,net_profit_max,summary,change_reason",
            tags=["财务", "业绩", "预告"],
        ),
        spec(
            "express",
            "业绩快报",
            "获取上市公司业绩快报数据。",
            params=["ts_code", "ann_date", "start_date", "end_date", "period", "fields"],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,revenue,operate_profit,total_profit,n_income,total_assets,total_hldr_eqy_exc_min_int,diluted_eps",
            tags=["财务", "业绩", "快报"],
        ),
        spec(
            "dividend",
            "分红送股",
            "获取上市公司分红送股方案。",
            params=["ts_code", "ann_date", "record_date", "ex_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,end_date,ann_date,div_proc,stk_div,stk_bo_rate,stk_co_rate,cash_div,cash_div_tax,record_date,ex_date",
            tags=["分红", "股息"],
        ),
        spec(
            "top10_holders",
            "十大股东",
            "获取上市公司十大股东数据。",
            params=["ts_code", "period", "ann_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,holder_name,hold_amount,hold_ratio",
            tags=["股东", "持股"],
        ),
        spec(
            "top10_floatholders",
            "十大流通股东",
            "获取上市公司十大流通股东数据。",
            params=["ts_code", "period", "ann_date", "start_date", "end_date", "fields"],
            required_params=["ts_code"],
            fields="ts_code,ann_date,end_date,holder_name,hold_amount,hold_ratio",
            tags=["股东", "流通股"],
        ),
    ]


def spec(
    api_name: str,
    title: str,
    description: str,
    params: list[str],
    fields: str,
    tags: list[str],
    required_params: list[str] | None = None,
) -> TushareApiSpec:
    """用紧凑参数创建内置 API 说明。"""

    return TushareApiSpec(
        api_name=api_name,
        title=title,
        description=description,
        params=params,
        required_params=required_params or [],
        fields=[TushareFieldSpec(name=name) for name in fields.split(",")],
        tags=tags,
        doc_url=f"https://tushare.pro/document/2?doc_id={api_name}",
    )
