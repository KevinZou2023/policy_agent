# Policy Agent

> 基于上游 [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) **v0.2.5** 的 A 股 / 港股适配版，附带 FastAPI 后端和 Vue 3 前端。

## 项目定位

- **基线**：上游 v0.2.5 — Pydantic 结构化输出、抽象工具层、LangGraph checkpointer、5 档评级、grounded sentiment analyst，全部保留
- **A 股能力**：新增 AKShare 数据提供商，按 ticker 自动路由（`000001` / `600519.SS` → AKShare；`AAPL` → yfinance）
- **国产 LLM**：直接复用上游已支持的 `qwen-cn`、`glm-cn`、`deepseek`、`minimax-cn`，无需额外适配
- **Web UI**：FastAPI（SSE 推送进度）+ Vue 3 + Element Plus，支持新建分析、查看实时进度、历史记录、配置编辑

## 目录结构

```
policy_agent/
├── tradingagents/              # 核心：基于上游 fork，仅 dataflows 层做 A 股扩展
│   ├── agents/                 # 上游不动 — schemas / structured / 5-tier rating 全保留
│   ├── dataflows/
│   │   ├── china/              # ★ 新增：AKShare 提供商 + ticker 工具
│   │   │   ├── ticker_utils.py
│   │   │   ├── akshare_stock.py
│   │   │   ├── akshare_fundamentals.py
│   │   │   └── akshare_news.py
│   │   ├── interface.py        # 修改：注册 akshare vendor + 市场感知路由
│   │   └── ...                 # 上游 yfinance / alpha_vantage 不动
│   ├── llm_clients/            # 上游：openai/anthropic/google/qwen-cn/glm-cn/deepseek/...
│   ├── graph/
│   │   └── trading_graph.py    # 微调：_resolve_benchmark 支持 A 股
│   └── default_config.py       # 修改：output_language=Simplified Chinese, A 股基准
├── backend/                    # ★ 新增：FastAPI 后端
│   ├── main.py
│   ├── api/routes.py           # /api/analysis/run, /api/analysis/{id}/stream (SSE), ...
│   ├── services/
│   │   ├── analysis_runner.py  # 在 worker 线程驱动 LangGraph stream
│   │   └── task_store.py       # 内存 + JSON sidecar 持久化
│   └── models/schemas.py
├── frontend/                   # ★ 新增：Vue 3 + Vite + Element Plus
│   ├── src/
│   │   ├── views/              # AnalysisView / ReportView / HistoryView / ConfigView
│   │   ├── components/         # AnalysisForm / ProgressTimeline / DecisionCard / MarkdownReport
│   │   ├── stores/analysis.ts  # Pinia
│   │   └── api/                # axios + EventSource
│   ├── package.json
│   └── vite.config.ts
├── cli/                        # 上游 CLI 不动
├── tests/                      # 上游测试
├── docs/                       # ★ 新增：架构 + A 股集成说明
├── pyproject.toml
├── .env.example
└── README.md
```

## 快速开始

### 1. 安装依赖

```powershell
# 后端 + 核心 (Python 3.10+)
cd E:\policy_agent
pip install -e .
# 国内网络访问 PyPI 慢时用清华镜像：
#   pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

# 前端 (Node 18+)
cd frontend
npm install
# 同理，国内可用淘宝镜像：npm install --registry=https://registry.npmmirror.com
```

### 2. 配置 API Key

```powershell
copy .env.example .env
# 编辑 .env，至少填入一个 LLM 的 API Key
# 推荐 A 股用户用 DeepSeek (性价比) + DASHSCOPE_CN_API_KEY (Qwen)
```

### 3. 启动

打开两个终端：

```powershell
# 终端 1：后端 (FastAPI on :8000)
python -m backend.main
```

```powershell
# 终端 2：前端 (Vite dev server on :5173)
cd frontend
npm run dev
```

浏览器打开 <http://localhost:5173> 即可。

### 4. 运行第一次分析

1. 在 "新建分析" 页输入股票代码：A 股直接用 6 位（如 `000001`、`600519`），或带后缀（`600519.SS`），港股用 `0700.HK`，美股用 `AAPL`
2. 选日期、勾选启用的分析师、（可选）覆盖 LLM
3. 点 "开始分析"，会跳到详情页看实时进度（SSE 推送）
4. 完成后看决策卡片 + 各分析师报告

## 与原 TradingAgents-CN 的差异

| 维度 | TradingAgents-CN v1.0.x | Policy Agent (本项目) |
|---|---|---|
| 上游基线 | v0.1.x（旧） | v0.2.5（最新） |
| 决策输出 | 自由文本 + LLM 二次解析 | Pydantic 结构化输出（`PortfolioDecision`） |
| 评级粒度 | 3 档（买入/持有/卖出） | 5 档（Buy/Overweight/Hold/Underweight/Sell） |
| 工具架构 | `Toolkit.get_china_stock_data` 等 vendor-specific 方法 | 抽象 `get_stock_data` + ticker 自动路由 vendor |
| Memory | ChromaDB 向量检索 | `TradingMemoryLog`（自动反思真实回报） |
| 信号处理 | 13 条正则 + LLM 二次调用 + `_smart_price_estimation` 编价格 | 单条正则解析稳定 markdown 头 |
| 防御代码 | `tool_call_count` 死循环修复、强制工具调用、retry+default fallback | 无 — 结构化输出 + bind_structured fallback 把这些消化掉 |
| 后端 | Streamlit + FastAPI（混合） | 纯 FastAPI |
| 前端 | Vue 2 + 旧版 Element | Vue 3 + Vite + Element Plus + TypeScript |

## 开发笔记

### 上游同步

```bash
# 上游 remote 已配好（policy-agent-main 是项目分支，main 镜像上游）
git fetch upstream
git log upstream/main --oneline | head
# 选择性 cherry-pick 或 merge
git merge upstream/main
```

### A 股数据测试

```bash
python -c "from tradingagents.dataflows.china.akshare_stock import get_stock_data; print(get_stock_data('000001', '2026-04-01', '2026-04-30')[:500])"
```

### Vendor 路由调试

```bash
python -c "from tradingagents.dataflows.interface import _build_vendor_chain; print(_build_vendor_chain('get_stock_data', ('600519',), {})); print(_build_vendor_chain('get_stock_data', ('AAPL',), {}))"
```

## 已知限制 / Roadmap

- [ ] AKShare 个别端点偶尔限流，目前已加 3 次指数退避重试，但极端情况可能仍失败 — 需要更智能的多源 fallback（tushare / baostock）
- [ ] Memory log 的 `_resolve_pending_entries` 用 yfinance 拉历史回报，A 股需切到 AKShare（reflection 层尚未适配）
- [ ] 前端尚未支持批量分析、自选股管理（这些是 v0.2 功能）
- [ ] 报告导出（PDF / Word）未实现 — 浏览器打印或浏览器扩展 Markdown 导出可临时替代

## 许可证

继承上游 Apache 2.0。详见 [LICENSE](LICENSE)。

## 致谢

感谢 [Tauric Research](https://github.com/TauricResearch) 的 TradingAgents 项目；感谢 [AKShare](https://github.com/akfamily/akshare) 提供免费开放的 A 股数据接口。
