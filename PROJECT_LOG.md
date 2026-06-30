# policy_agent 项目主线日志

> 一句话：这是一条"让 A 股政策信号真正产生**可交易价值**"的螺旋下探——每一阶段都在修上一阶段暴露的死穴，并用**零 LLM 的反事实/事件研究**去证伪自己上一步的假设。
>
> 最后更新：2026-07-01

---

## 阶段时间线

### 阶段 0 — 上游基建期（2026-04 ~ 05-11，fork 前）
在 TradingAgents v0.2.5 上游打底：多 LLM provider（DeepSeek/Qwen/GLM/MiniMax/Azure）、结构化输出（PM/Trader/Research Manager 五档 rating）、持久化 decision log（替掉 per-agent BM25 记忆）、LangGraph checkpoint、DeepSeek V4 thinking-mode。

### 阶段 1 — A 股 fork + 工程底座（05-12 ~ 05-22）
- fork 成 `policy_agent`（A 股 + FastAPI + Vue3）
- Tushare Pro 作主数据源 + 文件级 vendor cache
- storage 抽象层（可选 Mongo+Redis，后全迁 Mongo）
- A 股回测系统快照：数据源 + 回测引擎 + ETF + 新闻 pipeline + 前后端

### 阶段 2 — 政策门控接入（05-22 ~ 05-30）
`policy_gate`（独立 repo）硬门控接进回测。三项目关系：`trading_policy`（爬+清洗）→ `policy_gate`（门控模块）→ `policy_agent`（消费）。
- **Plan A 后置硬门控帮倒刀**：万科 2024 −3.6pp（"政策底≠市场底"）→ 改 **Plan B 前置 brief 注入**，医药 ETF 512010 +4.4pp。
- 政策倍率叠加 = 最干净的门控有效性证据：B&H −11.26%→−3.08%（+8.18pp）。价值在"择时减仓"。

### 阶段 3 — 门控信号质量修复（05-30 ~ 06-03）
发现政策 bias 全年钉死 +1.0 饱和、`reversed` 12 个月不更新。
- 修 bias 去饱和 + reversed 时间窗。
- 全行业 bias 扫描：**31 行业里只有煤炭真能"喊避"**，其余永远看多 → 退化成趋势冗余。
- 价格门离线验证：政策看多板块只在站上均线才做多，两头都赢（强依赖均线参数）。

### 阶段 4 — baseline 对照组（06-02）
`tradingagents/baseline/` 简单线性 **Market+News+Policy(前置)+Trader**，纯加法。
踩坑：回测必须用 trader 的 `target_position`，不能用 rating→固定档位。

### 阶段 5 — 架构转向：选择架构（06，冲 AAAI）⭐
三代演进，后者解前者死穴：

| 代 | 机制 | 死穴 |
|---|---|---|
| baseline | agent 直接出决策 | A 股不稳、不如传统策略 |
| calibration | 传统 MA base + agent 校准 | **数学封顶**（final≤base 永远赢不了趋势规则）|
| **selection** | agent **硬选**传统策略原型 | 破封顶 + 打 LLM 强项（语境分类）|

**关键洞察**：政策从"方向信号"→"regime 信号"。选策略不需要政策的买卖方向，只需 regime——所以"政策几乎永远看多"不再致命。
首轮实验政策仍帮倒刀（医药 −11pp、房地产 −25pp），归因到 reversed 卡死 + bias 饱和（"garbage in"）。

### 阶段 6 — 政策不对称发现（06-15）⭐
在 v3 决策上零 LLM 反事实再切分：
1. "价格确认才值得交易"假设证伪。
2. **政策价值是单边的**：`corr(bear_frac, 边际)=+0.76`、`corr(B&H, 边际)=+0.006`（与板块涨跌无关）。看空（集采/产能/限价）可交易，看多是廉价喊话。
3. 祸首 = 非信息性常数看多读数（半导体 multiplier 全程 1.2×52 周）。
4. 可交易的看多（9·24 急性刺激）在 scrape 漏掉的渠道 → 被降级成噪声。

### 阶段 7 — 政策仓位机制：modulation → switch → latch（06 ~ 07）⭐
1. **modulation**：固定 MR + 政策 tilt（同基消融）。
2. **发现脉冲 bug**：政策当天加仓、次日 direction 翻 neutral → 卖回。event study 实锤：只吃到 T+1，**漏掉 T+10 可得 alpha 的 84%**。
3. **base switch**：政策切基座（long→TREND/short→CASH，Hmax）。→ 是判官的 **1-bit 消费者**（只用方向，扔掉 tradable/conviction），结果被 MR-vs-TREND **基座差污染**（2024 翻车根因）。
4. **latch overlay**：固定基座 + 锁仓 overlay（graded sizing，持有 H 天，不动基座），干净隔离政策边际，+1.2pp（2025 篮子）。
5. **Step 1（tradable gate）**：不落默认——静音弱信号会破坏"续命心跳"（per-trigger 区分度 ≠ 组合增益）。
6. **判官真实机制**：LLM 读 brief 文本（theme/evidence）→ 输出 tradable/direction/conviction/rationale，但机制只用了 **1.5 个维度**（方向+缩仓），rationale 扔了、阈值关了。

---

## 贯穿全程的六次主线变更
1. 美股工具 → **A 股回测系统**
2. 政策**后置硬门控 → 前置 brief 注入**（万科帮倒刀触发）
3. 政策**无脑方向 → 价格/状态机修复才有用**（bias 饱和 + reversed 卡死）
4. agent **直接决策 → 校准 → 选择**（破收益封顶）+ 政策**方向 → regime**
5. 政策**双边 → 单边**（看空/有信息量才可交易）
6. 政策载体 **tilt → switch → 锁仓 overlay**；筛选 **下游 gate → 判官结构化输出**

---

## 当前状态 & 下一步

**当前结论**：政策有信息价值（event study 干净证明：T+10 +1.39%、命中率随窗口升），但变现受限于①语料 82% 看多偏置、②判官输出只被用了 1.5 维度。latch 机制已对、信号待富化。

**下一步（Step 2）**：让判官加吐两个结构化字段（判官已读全文，让它直接输出比下游反推干净）——
- `expected_horizon`（可交易脉冲时长，非政策结构 period）→ 每条信号自适应 H，替掉全局写死。**安全（不静音），优先。**
- `already_priced`（边际信息出尽）→ 作用于**续命资格**（不刷新 Hmax）而非清仓，替掉脆的关键词 grep。**须卡死"已消化"≠"弱"，否则退化成 Step 1 的 tradable gate。**

验收：组合层 + 跨板块同向；两字段分开消融；结构化失败 fallback 退化成当前 latch。

**方法论铁律**：策略菜单先验固定、walk-forward/样本外、强基线含非 LLM 切换器、风险调整指标（Sharpe/Calmar）、跨 regime 篮子、任何"X 帮忙/没用"的结论都要标清频率（日频 ≠ 周频）。
