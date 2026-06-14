# policy_agent 项目演进全记录

## 一、上游基础(TradingAgents v0.1.0~v0.2.5)
你的项目基于开源框架 **TradingAgents**(TauricResearch)。上游经历了以下演进:

### v0.1.0 ~ v0.2.0 核心建设
- **agents**: 多智能体对话框架(risk_manager, fundamentals_analyst, technicals_analyst, trader)
- **LLM 多源支持**: OpenAI, Anthropic, Google Gemini, OpenRouter, Ollama 等
- **数据源**: yfinance(首选) + Alpha Vantage + EODHD
- **回测系统**: 基础的资产组合回测
- **多语言输出**: 报告可本地化

### v0.2.1 ~ v0.2.5 优化迭代
- 五级评分体系(Buy/Overweight/Hold/Underweight/Sell)
- 持久化决策日志(代替 BM25 内存)
- LangGraph checkpoint(从崩溃恢复)
- 结构化输出(Trader / Portfolio Manager / Research Manager 都支持)
- 更多 LLM 提供商(DeepSeek V4 思维模式、MiniMax、Qwen、GLM、xAI Grok)

---

## 二、你的 fork 与 A 股定制(commit 5462417 开始)

### 🎯 fork 点的决策
**commit 5462417**: "fork upstream v0.2.5 as policy_agent (A-share + FastAPI + Vue 3)"

**为什么 fork:**
- 上游是美股框架(yfinance / Alpha Vantage),数据源不适合 A 股
- 需要集成**政策门控模块**(policy_gate)— 美股没有类似概念
- 需要本地化回测系统和 Web UI

---

## 三、当前 policy_agent 的模块结构

### A. 数据层(dataflows/)
| 模块 | 功能 | 对应上游 |
|---|---|---|
| **Tushare Pro** | A 股行情、技术指标、新闻、公告 | 替代 yfinance |
| akshare_news.py | 宏观经济新闻爬虫 | 新增 |
| interface.py | 多源数据 fallback 管理 | 扩展 |

### B. 智能体层(agents/)
继承上游框架,但扩展了:
- **trader.py**: 接收政策门控简报(policy_signal),三个输入综合决策
- **sentiment_analyst**: 新增情绪分析(StockTwits / Reddit)
- **多语言 i18n**: 中文提示词

### C. 核心创新：政策门控(policy_gate)
**独立 repo** `KevinZou2023/policy_gate`,集成回你的项目:

```
政策事件(trading_policy 爬虫)
         ↓
政策门控(政策记忆机制 + 冲突检测)
         ↓
评分调整(trade_gate: 倍率映射 1.3/0.4/0.2)
         ↓
trader 输入(简报 brief + 置信度倍率)
```

**关键概念**:
- **Memory Cell**: (industry, theme, period, direction) 的政策记忆单元
- **State Machine**: 5 种政策状态(stable_positive, stable_negative, reversed, etc.)
- **Bias 聚合**: 长/中/短三期的净方向(−1 ~ +1)
- **超越冲突检测**: 识别政策方向反转候选

### D. 回测系统(backtest/)
- **BacktestEngine**: 日频 / 周频 回测,支持 T+1 成本、滑点、限板
- **Strategy 基类**: TargetWeightSeries(目标仓位系列)等
- **Metrics**: 收益、Sharpe、最大回撤、交易次数

### E. 存储(storage/)
- **三层存储方案**: 本地 JSON / MongoDB / Redis 可选
- **daily_decisions**: 决策日志(rating, target_position, confidence 等)
- **decision_runs**: 批次管理(run_id 隔离不同实验)

### F. Web 后端(backend/) + 前端(frontend/)
- **FastAPI 后端**: 回测查询、运行管理、决策日志查看
- **Vue 3 前端**: 图表展示、参数配置、结果对比

---

## 四、三个主要分支(当前状态)

### 🌳 main(TauricResearch/TradingAgents)
上游主线,你的项目 remote 指向这里作为 upstream。

### 🌳 policy-agent-main(你的主线)
**最新 commit: f44efc7** "feat(policy-gate): wire hard gate into backtest decision pipeline"

**能力:**
- ✅ Tushare 数据源完整集成
- ✅ 政策门控硬门槛(trade_gate 倍率)嵌入回测
- ✅ MongoDB 存储(可选)
- ✅ 完整回测系统(日频/周频)
- ✅ FastAPI + Vue3 Web UI
- ✅ 5 级评分体系
- ⚠️ 政策信号全年恒 +1.0(bias 饱和 bug — 未修)

### 🌳 baseline-agent(我搭的对照组)
**最新 commit: acf4db1** "docs(baseline): add backtest comparison + sector bias audit tools"

**能力:**
- ✅ 简单线性管道(Market + News + Policy + Trader)
- ✅ 政策信号是"修复后的去饱和 bias"(来自 fix-bias-saturation)
- ✅ 两个分析工具:
  - `run_compare_runs.py`: 多臂回测对比
  - `scan_sector_bias.py`: 全行业净 bias 审计
- **用途**: 对标完整 TradingAgent,隔离政策贡献

### 🌳 integrate-policy-gate(你的 WIP)
**commit: 31ac016** "feat(policy-gate): add ETF support via fund_basic + Shenwan industry mapping"

**新增:**
- ✅ ETF 代码识别(5xxxxx / 1[56]xxxx)
- ✅ fund_basic 查询(Tushare)
- ✅ 申万行业映射(etf_to_sw)
- **目标**: policy-agent-main 升级后支持 ETF 政策门控

---

## 五、最近一次深度诊断(我这轮调查)

### 发现的问题 & 修复

| 问题 | 根因 | 修复 | 分支 |
|---|---|---|---|
| 政策前置拖累(−2.3pp~−4.1pp) | bias 恒+1.0,零分辨率 | 去饱和:active+非active cells | fix-bias-saturation |
| 清洗系统性偏多 | trading_policy 收集的事件 79% 正向 | 诊断工具(scan_sector_bias.py) | baseline-agent |
| trader prompt "政策领先价格"过度 | 梅树市场下跌时还抄底 | 重新评估(已证伪) | 见证(煤炭验证) |
| 日频 vs 周频结果翻转 | 频率敏感:决策序列本身不同 | 诊断:仓位时间分布分析 | 待做 |

### 验证成果

```
回测对比(512010 医药、512200 房地产、515220 煤炭)
├─ 周频 gatefix(修复门控)     ✅ 稳健有效(煤炭避崩 +14.5pp)
├─ 日频 gatefix              ⚠️ 反向亏损(频率敏感,机制待确认)
├─ 无政策(M+News only)       ✅ 稳定基准(+1.8%~+1.8%)
├─ legacy(恒+1.0)            ❌ 全方向拖累
└─ B&H                       ✅ 风险基准(−11%~−52%)
```

---

## 六、当前能做什么(功能清单)

### 📊 交易决策
- ✅ **日频/周频决策**: 任意 A 股个股 + ETF
- ✅ **三智能体综合**: 技术面 + 新闻面 + 政策面
- ✅ **政策门控**: 行业政策实时映射到交易信号
- ✅ **多 LLM 支持**: OpenAI, Anthropic, DeepSeek, Ollama 等
- ✅ **五级评分**: Buy/Overweight/Hold/Underweight/Sell

### 📈 回测与分析
- ✅ **完整回测**: T+1 成本、滑点、限板处理
- ✅ **多臂对比**: run_compare_runs.py(同标的不同策略对比)
- ✅ **行业审计**: scan_sector_bias.py(全 31 行业的净政策立场)
- ✅ **指标计算**: Sharpe、最大回撤、交易次数等

### 🗄️ 存储与查询
- ✅ **决策日志**: daily_decisions(每日决策 + 仓位 + 置信度)
- ✅ **批次管理**: decision_runs(run_id 隔离实验)
- ✅ **后端存储**: 本地 JSON / MongoDB(可选) / Redis(可选)

### 🌐 Web 界面
- ✅ **FastAPI 后端**: REST API 查询、回测启动
- ✅ **Vue 3 前端**: 决策展示、图表、参数配置
- ✅ **Docker 支持**: 一键启动(docker-compose.yml)

---

## 七、未来方向(杠杆排序)

### 🔴 高优先级(卡脖子)
1. **修清洗**(trading_policy): 补集采/反腐/产能过剩的负向信号 → 政策"避"价值才能显现
2. **日频机制**:搞清楚为什么日频比周频差 17pp(仓位时间分布分析)

### 🟡 中优先级(完善)
3. **价格确认门**: 政策只在价格同向时生效(已离线验证,待做进 agent)
4. **自进化/调参**: walk-forward 标定 bias 阈值(trade_gate 倍率已手设)
5. **多板块验证**: 扩到更多 ETF / 年份 → 稳健性测试

### 🟢 低优先级(优化)
6. 前端打磨、监控告警等

---

## 八、关键文件速查

| 用途 | 文件路径 |
|---|---|
| 数据源配置 | `tradingagents/default_config.py` |
| Tushare 集成 | `tradingagents/dataflows/china/tushare_stock.py` |
| 政策门控接入 | `tradingagents/integrations/policy_gate_advisor.py` |
| Trader 决策逻辑 | `tradingagents/agents/trader/trader.py` |
| 回测引擎 | `tradingagents/backtest/engine.py` |
| CLI 入口 | `main.py` + `cli/` |
| Web 后端 | `backend/` (FastAPI) |
| Web 前端 | `frontend/` (Vue 3) |

---

**项目总结**: 你用 18 个月把开源通用框架(TradingAgents)定制成了**专业 A 股量化平台**,核心创新是**政策门控模块**。目前的问题不在技术,而在**信号质量**(清洗的正向偏差)和**执行敏感性**(频率依赖)。
