"""运行流程 trace 日志。"""

from __future__ import annotations

import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORKFLOW_FILES = [
    "src/stock_pattern_agent/cli.py",
    "src/stock_pattern_agent/graph.py",
    "src/stock_pattern_agent/studio.py",
    "src/stock_pattern_agent/config.py",
    "src/stock_pattern_agent/data/tushare_client.py",
    "src/stock_pattern_agent/data/tushare_catalog.py",
    "src/stock_pattern_agent/tools.py",
    "src/stock_pattern_agent/planning.py",
    "src/stock_pattern_agent/screening.py",
    "src/stock_pattern_agent/features.py",
    "src/stock_pattern_agent/pattern_store.py",
    "src/stock_pattern_agent/retrieval.py",
    "src/stock_pattern_agent/statistics.py",
    "src/stock_pattern_agent/llm.py",
    "src/stock_pattern_agent/reporting.py",
    "src/stock_pattern_agent/guardrails.py",
    "langgraph.json",
]


def create_trace_run(log_root: str | Path, initial_payload: dict[str, Any]) -> str:
    """创建一次运行的日志目录，并写入 run.json。"""

    root = Path(log_root)
    run_id = datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "workflow_files": WORKFLOW_FILES,
        "initial_payload": to_jsonable(initial_payload),
    }
    (run_dir / "run.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(run_dir)


def trace_event(
    state: dict[str, Any],
    step: str,
    message: str,
    payload: dict[str, Any] | None = None,
    files: list[str] | None = None,
) -> None:
    """向 events.jsonl 追加一步流程日志，并按需打印到终端。"""

    trace_dir = state.get("trace_dir")
    if not trace_dir:
        return
    event = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "step": step,
        "message": message,
        "files": files or [],
        "payload": to_jsonable(payload or {}),
    }
    path = Path(trace_dir) / "events.jsonl"
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")
    if state.get("trace_stdout"):
        print(f"[TRACE] {step}: {message}")
        if files:
            print(f"[TRACE]   files: {', '.join(files)}")
        if payload:
            print(f"[TRACE]   payload: {_preview_json(payload)}")


def trace_text(state: dict[str, Any], filename: str, content: str) -> None:
    """把长文本 artifact 写入 trace 目录。"""

    trace_dir = state.get("trace_dir")
    if not trace_dir:
        return
    path = Path(trace_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if state.get("trace_stdout"):
        print(f"[TRACE] artifact: {path}")


def trace_json(state: dict[str, Any], filename: str, payload: dict[str, Any]) -> None:
    """把 JSON artifact 写入 trace 目录。"""

    trace_text(
        state,
        filename,
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2),
    )


def trace_graph_artifacts(state: dict[str, Any], compiled_graph: Any) -> None:
    """导出 LangGraph 流程图 artifact，方便本地查看和 Studio 对照。"""

    trace_dir = state.get("trace_dir")
    if not trace_dir:
        return
    graph = compiled_graph.get_graph()
    mermaid = graph.draw_mermaid()
    graph_json = graph.to_json()
    trace_text(state, "graph.mmd", mermaid)
    trace_json(state, "graph.json", graph_json)
    trace_text(state, "graph.html", build_mermaid_html(mermaid))
    trace_text(state, "langgraph_studio.md", build_studio_notes())
    trace_event(
        state,
        step="visualize_graph",
        message="已写出 LangGraph 可视化 artifact",
        payload={
            "artifacts": [
                "graph.mmd",
                "graph.json",
                "graph.html",
                "langgraph_studio.md",
            ],
            "studio_config": "langgraph.json",
            "studio_graph": "stock_pattern_agent",
        },
        files=[
            "src/stock_pattern_agent/tracing.py",
            "src/stock_pattern_agent/studio.py",
            "langgraph.json",
        ],
    )


def trace_dataframe_summary(
    state: dict[str, Any],
    step: str,
    message: str,
    frames: dict[str, pd.DataFrame],
    files: list[str] | None = None,
) -> None:
    """记录一组 DataFrame 的行数和字段摘要。"""

    payload = {
        name: {
            "rows": int(len(frame)),
            "columns": list(frame.columns),
        }
        for name, frame in frames.items()
    }
    trace_event(state, step=step, message=message, payload=payload, files=files)


def to_jsonable(value: Any) -> Any:
    """把常见不可 JSON 序列化对象转换成可写日志的结构。"""

    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return {
            "type": "ndarray",
            "shape": list(value.shape),
            "preview": value.flatten()[:8].tolist(),
        }
    if isinstance(value, pd.DataFrame):
        return {
            "type": "DataFrame",
            "rows": int(len(value)),
            "columns": list(value.columns),
            "preview": value.head(3).to_dict(orient="records"),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    try:
        json.dumps(value)
    except TypeError:
        return str(value)
    return value


def build_mermaid_html(mermaid: str) -> str:
    """生成可直接打开的 Mermaid HTML。"""

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>StockPatternAgent LangGraph</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f7f7f5;
      color: #1f2933;
    }}
    header {{
      padding: 16px 24px;
      border-bottom: 1px solid #d8d6cf;
      background: #ffffff;
    }}
    main {{
      padding: 24px;
      overflow: auto;
    }}
    .mermaid {{
      min-width: 920px;
      padding: 16px;
      background: #ffffff;
      border: 1px solid #d8d6cf;
      border-radius: 8px;
    }}
    pre {{
      white-space: pre-wrap;
      background: #ffffff;
      border: 1px solid #d8d6cf;
      border-radius: 8px;
      padding: 16px;
    }}
  </style>
</head>
<body>
  <header>
    <strong>StockPatternAgent LangGraph</strong>
  </header>
  <main>
    <div class="mermaid">
{escape(mermaid)}
    </div>
    <noscript>
      <pre>{escape(mermaid)}</pre>
    </noscript>
  </main>
  <script type="module">
    import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs";
    mermaid.initialize({{ startOnLoad: true, theme: "neutral" }});
  </script>
</body>
</html>
"""


def build_studio_notes() -> str:
    """生成 LangGraph Studio 使用说明。"""

    return """# LangGraph Studio

项目根目录已经包含 `langgraph.json`，入口是：

```text
stock_pattern_agent = ./src/stock_pattern_agent/studio.py:graph
```

本地打开 Studio：

```bash
pip install -e ".[studio]"
langgraph dev
```

如果你只想看静态流程图，直接打开本目录下的 `graph.html`，或查看 `graph.mmd` / `graph.json`。
"""


def _preview_json(payload: dict[str, Any], limit: int = 1200) -> str:
    """生成终端输出用的单行 JSON 预览，完整内容以 events.jsonl 为准。"""

    text = json.dumps(to_jsonable(payload), ensure_ascii=False, default=str)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."
