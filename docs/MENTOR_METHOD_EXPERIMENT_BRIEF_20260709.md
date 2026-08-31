# 导师汇报准备：方法与实验

## 1 分钟总述

这篇工作的核心不是让 LLM 直接做买卖决策，而是把中国政策文本转成可审计、可回放的 A 股行业 ETF 仓位信号。LLM 只负责语义层判断：政策是否可交易、利多还是利空、置信度、预期影响窗口、是否只是重复政策。真正的交易层由一个参数化 Policy Gate 完成：先做新颖度和市场状态输入门控，再用带衰减的外部政策记忆把稀疏政策冲击变成持续状态，最后映射到 long-only ETF 目标仓位。负面政策不做融券做空，而是转成降仓或现金规避，这更符合 A 股行业 ETF 的可交易约束。

实验上，主结果用 2024-2025 严格 OOS，政策信号是已经落库的 `daily_decisions`，不重跑 LLM；walk-forward 每个测试季度只用过去窗口选参数；最终主表用同一个 `BacktestEngine` 做参数选择和测试，包含 T+1 next-open execution、ETF 成本、仓位 0 到 1 约束。结果显示 execution-calibrated walk-forward gate 在 B&H、MR、TREND、DEFENSIVE、CASH 五个 matched no-policy bases 上都提升，收益提升约 2.85 到 9.81 个百分点。事件级 bootstrap 和消融说明，收益不是每天都有的 dense timing，而是集中在政策触发窗口；raw LLM direction、随机政策日、方向打乱、market-only 都解释不了完整收益。

## 方法怎么讲

### 问题设定

每天对一个行业 ETF 输出下一执行期目标仓位 `w_t in [0,1]`。输入包括历史价格、基础策略仓位 `b_t`、以及当时已经进入 point-in-time 数据库的政策判断。约束是 A 股 long-only，不允许负仓位；信号在 day t close 之后看到，只能在下一可交易 open 执行。

论文位置：`docs/aaai2027_full_draft/PolicyGateAAAI2027FullDraft.tex` 的 Method 和 Experimental Setting。

### 模块 1：LLM 语义政策冲击

LLM judge 不直接选策略、不直接给最终仓位，只输出结构化 policy verdict：

- `tradable`：这条政策对当前行业是否可交易。
- `direction`：`long` / `short` / `neutral`。
- `conviction`：方向和可交易判断的置信度。
- `expected_horizon`：`short` / `mid` / `long`。
- `already_priced`：文本新颖度或重复性判断，不是价格是否已经涨过。

代码对应：`tradingagents/baseline/schemas.py` 里的 `PolicyTradeVerdict`，以及 `tradingagents/baseline/policy_judge.py`。

### 模块 2：输入门控

门控回答“这条语义冲击今天要不要进入政策记忆”。

- novelty gate：如果 `already_priced=True`，不让重复政策刷新记忆。
- market confirmation：正向政策需要一定价格确认，避免弱市里盲目追利好。
- negative short-cash：负面政策主要做风险规避，不要求同样的正向趋势确认。

讲法：这里把“政策语义相关”和“现在可交易”分开。政策可以语义上利好，但市场状态不支持进入仓位；也可以是重复政策，不应该反复刷新持仓。

### 模块 3：外部政策记忆

政策是稀疏事件，不适合当成每天独立的 return forecast。记忆 cell 用衰减和累积把稀疏冲击变成持续状态：

```text
c_t = clip(lambda * c_{t-1} + a_t, -C, C)
```

这里像 LSTM 的地方是有外部状态、输入门、遗忘机制和输出映射；不像黑箱序列模型的是参数透明，可以做金融验证和 walk-forward calibration。

### 模块 4：long-only 风险执行

正向政策记忆映射为在 base exposure 上叠加：

```text
w_t = clip(b_t + c_t, 0, 1)
```

负向政策不做 short，而是在固定窗口 `H` 内降仓到 cash 或降低暴露。这个点导师可能会问，要明确说：我们研究的是 A 股行业 ETF 可交易配置，不是假设可以自由做空。

最早的固定 MR + policy modulation 代码公式在 `tradingagents/baseline/modulation_pipeline.py`：`policy_adj = sign * tradable * conviction * policy_max_tilt`，最终仓位是 `clip(base_mr + policy_adj)`。后续论文主线把这个发展为带记忆和 walk-forward 的参数化 gate。

### 模块 5：walk-forward 参数选择

参数包括：

- holding horizon `H in {5,10,15,20}`
- memory decay `lambda in {0.85,0.90,0.93}`
- market gate `off / rev7`
- short gate `off / cash_H`

每个 OOS 测试季度只用过去 12 个月训练窗口选择参数，再测试未来 3 个月。最终版本不是先用快 replay 选参数再执行审计，而是训练窗口和测试窗口都用 `BacktestEngine`，保证选择和评估的执行假设一致。

代码对应：`codex_tmp/evaluate_policy_gate_execution_walkforward_select_20260706.py`。

## 实验怎么讲

### 数据和样本

数据库分三层：原始政策文本、抽取后的政策事件、每日决策面板。论文主表里的 manifest 是：

- Raw policy documents：3271 条，2023-2025。
- High-precision policy events：2376 条，2023-2025。
- Broad policy-event audit：7805 条，2023-2025。
- Daily decision panel：3611 条，2023-2025。

主行业面板用 2023 信息 ex-ante 选出，不用 2024-2025 表现选行业。主面板包括 Medical、Transport、Computer、Auto、Securities 五个可交易行业 ETF；Real estate 因 2024 B&H 行为极端，放 appendix。

### 比较对象

matched no-policy bases：

- B&H
- MR
- TREND
- DEFENSIVE
- CASH

policy arms：

- Base only：不用政策。
- Fixed policy gate：固定 `H=10, lambda=0.90, market=rev7, short=cash_H`。
- Execution-calibrated walk-forward gate：每个 OOS 季度只用过去窗口选参数，是最终主结果。

### 主结果

2024-2025 strict OOS，T+1 next-open execution，ETF costs，最终 Exec-WF 对五个 base 都提升：

| Base | Base Ret. | Exec-WF Ret. | Edge |
|---|---:|---:|---:|
| B&H | 13.23 | 16.08 | +2.85 |
| MR | 4.01 | 13.18 | +9.17 |
| TREND | 10.51 | 14.52 | +4.01 |
| DEFENSIVE | 5.21 | 14.15 | +8.94 |
| CASH | 0.00 | 9.81 | +9.81 |

讲法：policy gate 最强的价值不是替代所有市场暴露，而是作为 alpha overlay 和 risk-control module。对 MR、DEFENSIVE、CASH 的提升最大，说明政策信号尤其适合补充简单 base 或识别政策窗口。

### 事件级 bootstrap

因为政策事件稀疏，不能只看 daily return bootstrap。我们定义 policy-trigger event：policy gate 相对 base 当天改变仓位超过 0.03，然后看未来 10/20 个交易日 edge，并对 event 做 5000 次 bootstrap。

结果：

- MR：t+10 edge +0.55pp，t+20 edge +0.94pp，p 接近 0。
- TREND：t+10 +0.14pp，t+20 +0.17pp，显著但较弱。
- DEFENSIVE：t+10 +0.50pp，t+20 +0.84pp，p 接近 0。
- CASH：t+10 +0.56pp，t+20 +0.89pp，p 接近 0。
- B&H 不显著，因为 B&H 本来几乎满仓，policy gate 改仓空间小。

讲法：这支持 sparse-alpha hypothesis。政策文本的价值主要出现在被 gate 触发的政策窗口，不是每天稳定择时。

### 消融和 placebo

核心消融结果：

- MR base only 4.01，LLM policy only 6.29，full fixed gate 12.89。
- MR 去掉 cell accumulation 后 9.60，去掉 short-cash 后 10.66，去掉 novelty filter 后 12.37。
- CASH base 0，LLM policy only 2.59，full fixed gate 8.13。
- random-fire、direction-shuffle、market-only placebo 都明显低于 full gate。

讲法：raw LLM direction 有一点信息，但远远不够；真正的提升来自执行结构，包括新颖度过滤、政策记忆、负面政策 risk-off，以及合理的市场确认。

### 集中度和失败案例

要主动讲局限：收益集中在少数政策窗口。MR 删除 top 1/3/5/10 edge days 后，edge 从 9.17pp 下降到 7.45 / 4.88 / 2.90 / 0.36pp；CASH 删除 top 10 后变成 -0.34pp。这说明政策 alpha 是 sparse and concentrated，不应包装成均匀每日收益。

2023H2 failure case 也要讲：MR base 是 -3.89，fixed gate -3.66，但 selected WF 是 -5.46；而 `short_cash_only_no_positive_boost` 是 -2.45。解释是 positive boost 在某些窗口会放大噪声，负面政策的 cash/risk-off 更稳。因此市场确认不是单调提高收益的 alpha 模块，而是弱市风险保护。

## 导师可能问的问题

**Q1：这是不是 LLM 直接炒股？**

不是。LLM 只做政策文本语义标注，输出结构化 verdict。仓位构造、记忆更新、门控、执行、walk-forward 选择都是透明规则和回放实验。

**Q2：有没有 look-ahead 或重跑 LLM 造成污染？**

主实验是 strict PIT / leak0。政策判断只用已经落库的 `daily_decisions`，实验脚本明确 `zero_llm=True`，不重跑 LLM，也不修改数据库。walk-forward 每个季度只用过去训练窗口选参数。

**Q3：为什么要外部记忆，不直接当天买？**

政策冲击通常不是单日新闻效应，而是有执行窗口和累积效应。记忆 cell 用衰减处理过期政策，用累积处理政策密集窗口，比 raw one-day LLM direction 更接近政策交易机制。

**Q4：为什么负面政策是 cash，不是 short？**

因为主设定是 A 股行业 ETF long-only 配置。负面政策最可交易的表达是降仓或空仓规避，不是假设可以自由做空。

**Q5：最强证据是什么？**

主表五个 matched base 全为正；事件级 bootstrap 在 MR/TREND/DEFENSIVE/CASH 上显著；消融显示 full gate 明显强于 raw LLM policy only；placebo 不能复现；最终参数选择和测试都在 BacktestEngine 下完成。

**Q6：最弱或最诚实的地方是什么？**

收益集中，不是每天都有 alpha；B&H 上事件级不显著，因为满仓基准给 policy gate 的改仓空间小；2023H2 失败案例说明 positive policy boost 会在一些窗口放大噪声。因此论文应该强调 sparse, execution-dependent policy alpha，而不是通用政策预测器。

## 代码和论文对应

- 论文方法：`docs/aaai2027_full_draft/PolicyGateAAAI2027FullDraft.tex`
- LLM verdict schema：`tradingagents/baseline/schemas.py`
- LLM policy judge：`tradingagents/baseline/policy_judge.py`
- 早期固定 MR + policy modulation：`tradingagents/baseline/modulation_pipeline.py`
- latch / memory replay：`run_latch_overlay.py`
- final paper experiments：`codex_tmp/evaluate_policy_gate_final_paper_experiments_20260705.py`
- execution-aware walk-forward selection：`codex_tmp/evaluate_policy_gate_execution_walkforward_select_20260706.py`
- 主表输出：`codex_tmp/aaai_policy_gate_execution_wf_select/execution_wf_select_summary_2024_2025.csv`
- event bootstrap 和 top-day removal 输出：`codex_tmp/aaai_policy_gate_final_experiments/`
