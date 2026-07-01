# StockPatternAgent

StockPatternAgent 是一个基于 LangGraph 的股票相似走势研究 Agent。它把 Tushare 行情数据、时间序列特征工程、历史走势片段检索、次日开高低收统计和可选 LLM 解读串成一个可扩展的状态流，用于生成结构化股票研究报告。

本项目只提供研究分析，不输出确定性买卖建议，不执行自动交易。

## 项目框架

```text
User Query / Stock Screening Rule
        |
        v
Intent Parser
        |
        v
Tool Node: Time / Calculator
        |
        v
Tushare API Planner
        |
        v
Stock Selection Node
        |
        v
Tushare Data Fetch Node
        |
        v
Dynamic Data Parser
        |
        v
Feature Builder
        |
        v
Historical Pattern Retrieval
        |
        v
Next-Day OHLC Statistics
        |
        v
LLM Analysis Node
        |
        v
Risk Guardrail
        |
        v
Final Research Report
```

### LangGraph state

Agent 节点通过共享 state 传递数据：

- `user_query`: 用户输入或筛选意图
- `screening_rule`: 解析后的选股规则
- `tool_results`: 内置工具结果，包括本地时间、北京时间和计算器结果
- `selected_stocks`: 候选股票列表
- `market_data`: 当前股票的日线、成交量、换手率、指数等数据
- `dynamic_data_summary`: 动态 Tushare API 返回数据的行数、字段、参数和 preview 摘要
- `query_feature`: 当前近期走势的特征向量
- `historical_windows`: 历史滑动窗口特征库
- `similar_patterns`: 检索到的层级相似走势锚点；同一股票同一结束日需要多个窗口同时相似
- `performance_stats`: 相似样本次日开盘、最高、最低、收盘的相对变化统计
- `analysis_report`: LLM 或模板生成的研究报告
- `guardrail_notes`: 风险约束和免责声明

### 目录结构

```text
.
├── README.md
├── pyproject.toml
├── .env.example
├── src/
│   └── stock_pattern_agent/
│       ├── catalog_cli.py         # Tushare catalog 管理命令
│       ├── cli.py                 # 命令行入口
│       ├── config.py              # 环境变量和运行配置
│       ├── graph.py               # LangGraph 状态流
│       ├── tools.py               # 内置工具：当前时间、北京时间、安全计算器
│       ├── planning.py            # 根据问题选择 Tushare API
│       ├── state.py               # Agent state 类型
│       ├── screening.py           # 规则选股
│       ├── features.py            # 时间序列特征工程
│       ├── retrieval.py           # 相似片段检索
│       ├── statistics.py          # 次日 OHLC 统计
│       ├── reporting.py           # 研究报告生成
│       ├── guardrails.py          # 风险约束
│       ├── llm.py                 # 可选 LLM 接入
│       └── data/
│           ├── tushare_catalog.py # Tushare 接口目录和字段字典
│           └── tushare_client.py  # Tushare 封装
└── tests/
    ├── test_graph.py
    ├── test_features.py
    ├── test_retrieval.py
    └── test_statistics.py
```

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

配置 Tushare token：

```bash
export TUSHARE_TOKEN="你的 API Key"
```

本项目默认使用你提供的 Tushare 网关：

```text
https://tushare.data.godscode.com.cn
```

如需修改：

```bash
export TUSHARE_HTTP_URL="https://tushare.data.godscode.com.cn"
```

可选 LLM：

```bash
export OPENAI_API_KEY="..."
export SPA_LLM_MODEL="gpt-4.1-mini"
```

未配置 `OPENAI_API_KEY` 时，系统会生成确定性模板报告。

可选 API hybrid 检索：

```bash
pip install -e ".[embeddings]"
export SPA_API_RETRIEVAL_MODE="hybrid"
export SPA_API_EMBEDDING_MODEL="Qwen/Qwen3-Embedding-0.6B"
export SPA_API_KEYWORD_WEIGHT=0.55
export SPA_API_EMBEDDING_WEIGHT=0.45
export SPA_API_EMBEDDING_LOCAL_FILES_ONLY=1
export SPA_API_EMBEDDING_CANDIDATE_COUNT=16
```

`hybrid` 模式会融合关键词分和 embedding 语义分。默认先用关键词召回候选，再对最多 `SPA_API_EMBEDDING_CANDIDATE_COUNT` 个候选做 embedding 重排，避免每次 debug 都全量嵌入 catalog；如果希望召回更广，可以把它调到 32 或 64。默认优先读取本地 Hugging Face 缓存，避免调试命令因网络探测长时间重试；首次需要自动下载模型时，可临时设置 `SPA_API_EMBEDDING_LOCAL_FILES_ONLY=0`。未安装 `sentence-transformers` 或模型不可用时，会自动降级为关键词检索，并在 `logs/run-*/events.jsonl` 的 `plan_tushare_apis` 事件里记录原因。如果本地 `sentence-transformers` 与 Qwen3 的 `include_prompt` pooling 配置不兼容，系统会自动改用 `transformers` fallback 生成 embedding。

可选 Tushare catalog 缓存路径：

```bash
export SPA_TUSHARE_CATALOG_PATH=".cache/tushare_catalog.json"
```

可选离线库和全市场初筛配置：

```bash
export SPA_PATTERN_STORE_PATH=".cache/pattern_store.sqlite"
export SPA_PATTERN_WINDOWS="1,3,5,9"
export SPA_PATTERN_CHUNK_MODE="fixed"
export SPA_LOOKBACK_WINDOW=9
export SPA_HISTORY_WINDOW=9
export SPA_SCREEN_LIMIT=5
export SPA_SCREEN_POOL_LIMIT=200
export SPA_SCREEN_MIN_AMOUNT=0
export SPA_SCREEN_MIN_TURNOVER_RATE=0
export SPA_SCREEN_MIN_ABS_PCT_CHG=0
```

本地时间默认读取系统时区；如需手动指定，可配置：

```bash
export SPA_LOCAL_TIMEZONE="Europe/Moscow"
```

每次运行都会通过 `run_tools` 节点记录当前本地时间、北京时间和计算器结果。开启 trace 时，这些信息会写入 `logs/run-*/events.jsonl`；使用 `--json` 时也会出现在 `tool_results` 字段中。

## 快速运行

分析指定股票：

```bash
stock-pattern-agent --ts-code 000001.SZ --start-date 20240101 --end-date 20260626
```

使用简单规则选股后分析：

```bash
stock-pattern-agent --query "筛选近20日放量上涨且波动率较高的股票"
```

常用参数：

- `--ts-code`: 直接指定股票代码，优先级高于规则选股
- `--start-date`: 行情开始日期，格式 `YYYYMMDD`
- `--end-date`: 行情结束日期，格式 `YYYYMMDD`
- `--lookback-window`: 当前走势窗口长度，默认 9 个交易日
- `--history-window`: 历史滑动窗口长度，默认 9 个交易日
- `--top-k`: 返回相似片段数量，默认 20
- `--metric`: 相似度算法，支持 `cosine`、`correlation`

当前 query 特征和历史窗口特征使用同一套定长向量，因此 `--lookback-window` 和 `--history-window` 需要保持一致。检索不是只比较单个窗口，而是按层级窗口比较同一历史锚点：默认 9 日窗口会同时比较 9、5、3、1 个交易日；prompt 里写“最近5天”时，会比较 5、3、1 个交易日。

## 可视化和 Studio

默认开启 trace 时，每次运行都会在 `logs/run-*` 里写出 LangGraph 可视化文件：

- `graph.mmd`: Mermaid 源码
- `graph.json`: LangGraph 节点和边的 JSON
- `graph.html`: 可直接用浏览器打开的流程图
- `langgraph_studio.md`: Studio 启动说明

项目根目录也提供了 `langgraph.json`，可以用 LangGraph Studio / Dev 查看可交互 graph：

```bash
pip install -e ".[studio]"
langgraph dev
```

Studio 入口是：

```text
./src/stock_pattern_agent/studio.py:graph
```

## 离线历史走势库

正式检索建议先构建全市场离线库。窗口按真实交易日计算，默认层级使用 1、3、5、9 个交易日：

```bash
stock-pattern-store build --start-date 20200101 --end-date 20260626 --windows 1,3,5,9
```

调试时可以先限制股票数量：

```bash
stock-pattern-store build --start-date 20240101 --end-date 20260626 --windows 1,3,5,9 --stock-limit 20
```

查看离线库规模：

```bash
stock-pattern-store stats
```

查看离线库样本：

```bash
stock-pattern-store sample --window 9 --limit 3
```

在线分析时，如果 `.cache/pattern_store.sqlite` 中存在层级所需的全部窗口，Agent 会直接在离线库中检索全市场历史相似锚点；否则回退到本次临时拉取的数据。

可选 CZSC 分块：

```bash
stock-pattern-store build --start-date 20200101 --end-date 20260626 --chunk-mode czsc
```

`czsc` 模式会优先使用本地安装的 `czsc` 包按“笔”生成片段；未安装或接口不兼容时，回退到本项目内置的分型/摆动点启发式切片。固定窗口库更稳定，CZSC 分块库更小但需要更多验证。

## 无代码选股

没有传 `--ts-code` 时，Agent 不再取 `stock_basic.head(60)`。现在流程是：

1. 读取全市场 `stock_basic`。
2. 用 Tushare 交易日历找到 `end_date` 之前最近一个开市交易日。
3. 拉该交易日全市场 `daily` 和 `daily_basic`。
4. 按成交额、涨跌幅绝对值、换手率做初筛排序。
5. 对筛出的股票再拉历史行情并进入相似走势分析。

配置项：

```bash
export SPA_SCREEN_LIMIT=5
export SPA_SCREEN_POOL_LIMIT=200
export SPA_SCREEN_MIN_AMOUNT=1000000
export SPA_SCREEN_MIN_TURNOVER_RATE=3
export SPA_SCREEN_MIN_ABS_PCT_CHG=5
```

`SPA_SCREEN_MIN_AMOUNT` 使用 Tushare `daily.amount` 口径，单位是千元；`1000000` 约等于 10 亿元。也可以在 prompt 里写阈值：

```bash
stock-pattern-agent --query "筛选成交额10亿以上、换手率3%以上、涨幅5%以上的股票"
```

## Tushare API Catalog

Agent 会先加载本地 Tushare API catalog，再根据用户问题选择候选接口。核心价格形态分析仍固定使用 `daily` 和 `daily_basic`，补充分析会从 catalog 中检索相关接口，例如资金流向、指数、行业、概念、财务、涨跌停、股东等数据。

API 选择现在是独立步骤：

1. `plan_tushare_apis`：读取本地 catalog，使用 keyword / embedding / hybrid 检索选择接口，并生成参数和字段白名单。
2. `fetch_data`：执行核心行情接口和动态 Tushare API。
3. `parse_dynamic_data`：把动态接口返回值整理成行数、字段、参数和 preview 摘要，供 trace、JSON 和 LLM prompt 使用。

可以只调试 API 选择，不跑完整 Agent：

```bash
tushare-catalog plan \
  --query "分析主力净流入、行业和财务质量" \
  --ts-code 300088.SZ \
  --start-date 20240101 \
  --end-date 20260626 \
  --mode hybrid \
  --json
```

也可以只看 catalog 检索候选：

```bash
tushare-catalog search "主力净流入" --mode hybrid --json
```

输出里会包含 `hybrid_score`、`keyword_score`、`embedding_score`、`matched_tokens` 和 embedding 加载状态。

这里没有让运行中的 Python Agent 直接依赖外部 Skill，是因为 Skill 更适合在交互时指导智能体“如何使用 Tushare”，而 catalog 更适合程序运行时做稳定检索、参数校验、字段白名单和可测试的动态调用。外部 Skill 的 Markdown 文档可以作为 catalog 的数据来源。

保存内置 seed catalog：

```bash
tushare-catalog refresh
```

从 [waditu/tushare-data](https://github.com/waditu/tushare-data) 的 Skill Markdown 刷新：

```bash
tushare-catalog refresh-from-skill
```

默认会读取 `tushare/references/数据接口.md`，并继续读取每个接口的 `wctapi/documents/*.md` 来解析输入参数和输出字段。如果只想先导入接口索引：

```bash
tushare-catalog refresh-from-skill --index-only
```

从你准备好的 JSON catalog 下载/刷新：

```bash
tushare-catalog refresh --source-url file:///absolute/path/tushare_apis.json
tushare-catalog refresh --source-url https://example.com/tushare_apis.json
```

JSON 支持如下结构：

```json
{
  "apis": [
    {
      "api_name": "moneyflow",
      "title": "个股资金流向",
      "description": "获取个股资金流入流出数据",
      "params": ["ts_code", "start_date", "end_date", "fields"],
      "required_params": ["ts_code"],
      "fields": ["ts_code", "trade_date", "net_mf_amount"],
      "tags": ["资金", "资金流向"]
    }
  ]
}
```

检索本地 catalog：

```bash
tushare-catalog search "资金流向 行业"
```

Tushare 官方文档站目前是前端渲染页面；如果没有可直接下载的官方 JSON，本项目会使用内置 seed catalog 保底。只要后续拿到完整接口字典 JSON，`tushare-catalog refresh --source-url ...` 就能合并到本地 catalog，Agent 会自动使用。

## 初代能力

1. 自动选股：支持按涨跌幅、成交量变化、波动率、换手率做轻量规则筛选。
2. 数据获取：固定封装核心行情接口，并支持通过 catalog 动态调用更多 Tushare API。
3. 特征构建：构建收益率序列、成交量变化、波动率、均线偏离、振幅等窗口特征。
4. 相似片段检索：把历史行情切分为滑动窗口，并按同一股票、同一结束日聚合为 9/5/3/1 等层级相似锚点。
5. 次日价格统计：统计相似案例次日开盘、最高、最低、收盘的相对变化，并换算到当前股票价格。
6. 报告生成：无 LLM key 时生成模板报告，有 LLM key 时调用模型做研究解读。
7. 风险约束：报告末尾强制加入研究用途声明，避免输出买卖指令。

## Tushare 调用说明

项目中使用的初始化方式与示例一致：

```python
import tushare as ts

ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()
pro._DataApi__http_url = "https://tushare.data.godscode.com.cn"
```

初版固定使用下列核心接口：

- `stock_basic`: 获取上市股票基础信息
- `daily`: 获取日线行情
- `daily_basic`: 获取换手率、量比、市值等日线基础指标

更多接口通过 Tushare API catalog 检索和动态调用。调用前会校验接口名、必填参数和字段白名单；调用失败时不会中断核心相似走势分析，而是写入风险提示。

## 风险边界

- 输出内容是历史相似样本统计和研究解释，不代表未来收益承诺。
- 相似走势不等于同样结果，市场环境、行业周期、流动性和事件冲击都可能改变后续表现。
- 初版没有接入实盘交易、下单和持仓管理，也不应该被改造成无人监督的自动交易系统。

## 后续扩展

- 接入指数、行业指数、概念板块和财务数据。
- 增加 DTW、shapelet、matrix profile 或向量数据库检索。
- 缓存 Tushare 结果，构建本地历史窗口库。
- 增加动态 LangGraph 分支：相似度低时自动补充指数/行业/新闻。
- 增加回测评估和报告导出。
