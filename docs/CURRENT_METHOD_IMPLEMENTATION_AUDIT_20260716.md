# PolicyGate 项目实际实现审计

审计日期：2026-07-16  
审计分支：`feature/llm-admission-judge-local-qwen`

本文以代码、持久化样本和运行产物为依据，不把 README 或文件名本身当作实现证据。需要先区分两个容易混淆的“最终版”：

- **[稿件主版本]** 当前 AAAI 草稿实际写入主方法和主表的是 deterministic Fixed PolicyGate 及其 execution-calibrated walk-forward 版本（下称 Exec-WF），没有使用 Qwen SFT。
- **[最新候选]** 当前分支最新完成的 PolicyGate-L 实验，是 Qwen2.5-7B-Instruct 对“激进 Fixed Gate 教师”的完整状态转移和目标仓位做 QLoRA 蒸馏；训练于 2023+2024H1，测试于 2024H2+2025。它已有完整产物，但尚未写进当前 AAAI 主稿。
- **[已实现未完整验证]** 代码存在，或训练产物存在，但缺少完整 OOS 推理/回测闭环。
- **[旧版]** 曾实现或跑过，但已被后续标签和流程替代。
- **[仅设计/配置]** 只在配置、文档或接口中出现，不能算论文实验结果。

---

## 1. 项目的最终任务定义

### 1.1 实际任务

项目不是让模型直接预测 ETF 涨跌，也不是让本地 Qwen 从原始政策全文端到端选股。实际任务是：在某行业 ETF、某交易日和某个基础策略仓位已经给定时，判断已有政策语义冲击是否应该改变该基础仓位，并输出 long-only 目标暴露。

- **输入**：政策摘要/理由、API LLM 已解析的政策语义字段、PIT 行业价格状态、基础策略名称与当日基础暴露、Policy Memory 的决策前状态。
- **输出**：规则版直接输出日度 `target_weight`；最新 SFT 版结构化生成 `gate_trace`、`state_transition`、`target_exposure`、`admission/action/confidence/reason`。
- **训练目标**：最新 SFT 使用 token-level causal language-model loss 模仿规则教师的完整 JSON，不直接优化收益率。
- **经济评估目标**：在相同基础策略、T+1 next-open、ETF 成本下比较总收益、Sharpe、最大回撤及相对 base edge。
- **AI 的职责**：上游 API LLM 将政策文本转成语义冲击；下游本地 SFT Qwen 学习“政策语义+市场+基础仓位+历史门状态 → 完整门状态和目标仓位”。
- **基础策略的职责**：仅用价格历史生成不依赖政策的基准暴露，是门控调整前的锚点。

### 1.2 两条真实流程

**[稿件主版本]**

```text
政策文档/事件
→ PIT 行业政策 brief
→ API LLM PolicyTradeVerdict
→ policy_adj = 0.5 × sign(direction) × tradable × conviction
→ Fixed/Exec-WF PolicyGate（消化门、市场确认、hard overlay、memory、cash_H）
+ 基础策略暴露
→ [0,1] 日度目标仓位
→ TargetWeightSeriesStrategy
→ BacktestEngine（T+1 next-open + ETF costs）
```

**[最新候选 PolicyGate-L]**

```text
相同的上游 PolicyTradeVerdict + PIT 市场特征 + base 暴露 + 决策前门状态
→ Qwen2.5-7B-Instruct + LoRA adapter
→ 完整 JSON 状态转移和 target_exposure
→ 状态续接、合法性校验、[0,1] clipping
→ 相同 BacktestEngine
```

代码证据：`tradingagents/baseline/policy_judge.py::judge_policy_tradability`、`tradingagents/baseline/modulation_pipeline.py::ModulationAgent.run`、`codex_tmp/evaluate_policy_gate_walkforward_20260705.py::policy_gate_weights`、`tradingagents/baseline/policy_gate_distillation.py::trace_fixed_policy_gate`、`scripts/infer_llm_admission.py`、`tradingagents/backtest/engine.py::BacktestEngine.run`。

---

## 2. 政策数据库和输入数据

### 2.1 数据来源与规模

项目使用三层数据：

1. **原始政策文档 JSONL**：数据审计清单在 `codex_tmp/aaai_policy_gate_execution_audit/dataset_manifest.csv`。清单记录 2023 年 987、2024 年 1322、2025 年 962，共 3271 篇原始文档；原始路径在外部磁盘，不在仓库内。
2. **抽取后的政策事件 JSONL**：主高精度文件是 `codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_only.jsonl`，清单计 2376 条。宽口径审计事件为 7805 条。
3. **Mongo `daily_decisions`**：由日度 modulation pipeline 持久化政策语义、市场状态、基础仓位和目标仓位。SFT builder 在 `scripts/build_llm_admission_distill_sft.py::load_rows` 经项目 storage API 读取它。

本次审计时 Docker Desktop/Mongo 容器未启动，storage 回退为空 file store，因此无法重新查询实时 Mongo；这里对 Mongo 内容的判断来自已落盘的 SFT JSONL、运行脚本和历史输出。Mongo 恢复此前已报告 214,933 documents、0 failed，但这不等于逐字段验证了 Mongo 4.4→7.0 的全部兼容性。

### 2.2 事件和日度样本字段

政策事件真实字段包括：`event_id`、`source_doc_id`、`source`、`pub_date`、`industry`、`direction`、`period`、`theme`、`tool_type`、`strength`、`evidence`、`extract_confidence`、`ticker_relevance`、`tradability_type`、`urgency`、`is_routine`、`is_repeat_policy`。格式化位置为 `tradingagents/integrations/policy_gate_advisor.py::_format_event` 附近。

日度决策由 `ModulationResult.to_decision_doc`（`tradingagents/baseline/modulation_pipeline.py:71`）保存，核心字段包括：日期/ETF/run id、`target_position`、`base_mr`、`policy_adj`、六个 PolicyTradeVerdict 字段，以及 MA、收益、波动、回撤等 regime 字段。

### 2.3 政策到行业 ETF 的关联

- 事件先带有 `industry` 和 `ticker_relevance`。
- `tradingagents/integrations/policy_gate_advisor.py` 使用 Tushare ETF 基础信息和申万行业映射构建行业→ETF 映射，再按行业取截至决策日最近 90 日、默认最多 5 条事件形成 brief。
- 最终主面板是 5 个行业 ETF：汽车 `516110.SH`、计算机 `512720.SH`、医疗 `512010.SH`、证券 `512880.SH`、交通运输 `159666.SZ`。构建清单在 `codex_tmp/evaluate_latest5_conditional_booster_strict_pit_20260704.py::PIT_PANEL`；每行业覆盖 2023–2025。

### 2.4 市场状态特征

上游完整 regime schema 在 `tradingagents/baseline/schemas.py::RegimeFeatures`，包含 MA10/20/60、距 MA20、MA20 slope、是否位于 MA20/60 上方、20 日收益、20 日波动及波动 regime、60 日回撤、RSI14、均线交叉和区间位置。

最新 SFT prompt 实际使用的子集由 `tradingagents/baseline/llm_admission.py::build_user_prompt` 确定：行业 7/20 日收益、相对基准 7/20 日收益、`above_ma20`、波动/volatility regime、drawdown，以及 base 暴露和门状态。

### 2.5 PIT 与泄漏判断

已实现的 PIT 防护：

- `policy_gate_advisor.py::_eligible_events` 明确要求 `pub_date <= decision_date`。
- `strategy_lib.py` 的价格窗口只截取到当前日。
- 稿件 Exec-WF 每个测试季度只用此前 12 个月选择参数；实现见 `evaluate_policy_gate_walkforward_20260705.py::walkforward_windows` 和 `score_config`。
- 最新 SFT 的梯度训练截止 2024-06-28，2024H2/2025 未进入梯度训练。

仍存在的泄漏/独立性风险：

- 最新“激进”教师的 `gain=1.5, cap=1.0` 是在此前已经看过 2025 实验表现后确定的，所以样本时间截断严格，但**端到端模型选择不是干净 OOS**；该限制也写在最新 `ANALYSIS.md`。
- 五个 base 会复制同一行业日政策/市场输入，只改变 base 暴露和标签，名义样本量大于独立政策状态数量。
- train/valid 是按排序后的行数切分，不是按完整日期或政策文档 group 切分；2024-05-15 同时出现在 train 和 valid，且同一政策可能跨 base 出现在两侧。
- 没有 near-duplicate policy 或 source_doc_id 分组切分。

### 2.6 时间范围

- 原始面板：2023-01 至 2025-12。
- 稿件主 OOS：2024–2025，8 个季度；每季度前 12 个月训练选参。
- 稿件 yearly OOS：2024 训练，2025 测试。
- 稿件失败案例：2023H1 训练，2023H2 测试。
- 最新 SFT：train 7002 条（2023-01-03 至 2024-05-15）；valid 778 条（2024-05-15 至 2024-06-28）；最终训练实际使用合并的 7780 条；测试为 2024H2 3125 条和 2025 5850 条。

### 2.7 脱敏真实样本

下面来自 `outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/train_full.jsonl`，去掉原始政策理由和 run id：

```json
{
  "date": "2023-12-12",
  "sector": "computer",
  "ticker": "512720.SH",
  "base": "CASH",
  "policy_direction": "long",
  "policy_tradable": 0.25,
  "policy_conviction": 0.30,
  "policy_expected_horizon": "mid",
  "policy_already_priced": false,
  "sector_return_7d": 0.01450677,
  "relative_return_7d": 0.03000846,
  "above_ma20": true,
  "current_base_exposure": 0.0
}
```

---

## 3. LLM 在原始系统中的作用

### 3.1 原始职责

原始 API LLM 是**政策可交易语义解析器**，不是仓位模型。`policy_judge.py` 文件头和 `judge_policy_tradability` 明确写着它看到 PIT policy brief + 数值 regime，并且“不输出 position”。它同时做摘要性判断和交易语义判断，不做未来收益监督。

### 3.2 输入 prompt

`tradingagents/baseline/policy_judge.py:35-56` 的 prompt 包含：ETF、日期、完整 regime features、PIT policy brief，并要求区分 acute catalyst 与 chronic theme，检查资金/时间表/订单/监管动作等可执行信息，判断方向、horizon 和文本层面的 redundancy。

真实结构可精简为：

```text
Ticker/date
Regime features JSON
Policy evidence available by the decision date
Instructions: tradability, direction, conviction, horizon,
whether the text is merely restating already-known policy, rationale
```

### 3.3 输出 schema

`tradingagents/baseline/schemas.py::PolicyTradeVerdict` 定义结构化 JSON：

| 字段 | 范围 | 实际含义 |
|---|---|---|
| `tradable` | `[0,1]` | 政策文本对该行业 ETF 的可执行性强度 |
| `direction` | `long/short/neutral` | 对 long-only 暴露的方向语义；short 后续只能减仓/现金 |
| `conviction` | `[0,1]` | 方向判断置信强度 |
| `expected_horizon` | `short/mid/long` | 预期影响期限的语义标签 |
| `already_priced` | bool | 文本是否主要重复已知信息/已被消化；不是由未来价格判断 |
| `rationale` | string | 简短理由 |

代码中**没有** `novelty` 独立字段，也没有 `affected_sector` 字段；`already_priced` 在论文/消融中有时被称为 novelty/digestion filter。行业是调用上下文和数据行字段，不是该 schema 的模型输出。

示例输出结构：

```json
{
  "tradable": 0.70,
  "direction": "short",
  "conviction": 0.60,
  "expected_horizon": "long",
  "already_priced": false,
  "rationale": "..."
}
```

### 3.4 非法输出处理

`judge_policy_tradability` 通过 structured output 最多重试 3 次；最终仍失败则返回安全中性值：`tradable=0`、`direction=neutral`、低/零 conviction 和错误说明。最新本地 Qwen 的 JSON parser 另见第 8 节。

---

## 4. 原始规则门系统

规则主实现是 `codex_tmp/evaluate_policy_gate_walkforward_20260705.py::policy_gate_weights`；可复用教师实现是 `tradingagents/baseline/policy_gate_distillation.py::trace_fixed_policy_gate`。二者核心状态机一致。

### 4.1 原始冲击量

上游 `ModulationAgent.run` 计算：

```text
sign(long)=+1, sign(short)=-1, sign(neutral)=0
raw_adj_t = 0.5 × sign × tradable_t × conviction_t
```

`0.5` 来自 `BaselineConfig.policy_max_tilt` 默认值。最新激进 SFT 教师再乘 `policy_gain=1.5`，因此 `accepted_adj = 1.5 × raw_adj`；这不是上游 LLM 自己输出。

### 4.2 实际规则及顺序

1. **文本消化/重复门（digestion/cold gate）**
   - 条件：`already_priced=True` 且 `use_cold/use_digestion=True`。
   - 输入：LLM `already_priced`。
   - 动作：令当日 accepted adjustment 为 0；既不产生新的 hard overlay，也不写 memory，也不触发新 cash_H。
   - 说明：这是文本语义重复过滤。事件源还含 `is_repeat_policy`，但 Fixed Gate 没有单独读取该字段。

2. **即时 hard overlay**
   - 条件：当日 accepted adjustment 非零。
   - 动作：`hard = accepted_adj`，`hard_remaining = H`；没有新冲击时沿用上一日 hard 并倒计时。
   - 影响：即时调整基础仓位；即使市场确认失败，hard overlay 仍存在 H 日。

3. **Policy Memory 衰减**
   - 每日先做 `cell_t^- = lambda × cell_{t-1}`，极小值归零。
   - 这一步发生在新状态写入之前。

4. **rev7 市场确认门**
   - 正向通过条件：
     ```text
     (sector_ret_7d >= 0 and relative_ret_7d >= -0.02)
     or (above_ma20 and relative_ret_20d >= 0)
     ```
   - 负向通过条件：
     ```text
     (sector_ret_7d <= 0 or relative_ret_7d <= -0.02)
     or (not above_ma20)
     ```
   - 输入：行业 7 日收益、相对基准 7/20 日收益、MA20 状态。
   - 动作：只控制**是否写入持久 cell**，不否定第 2 步的即时 hard overlay。

5. **持久状态写入与累积**
   - 条件：`use_cell=True`、accepted adjustment 非零、市场确认通过；主配置还要求正向才写 cell，因为负向由 cash_H 处理。
   - 动作：`cell = clip_abs(cell + accepted_adj, cap)`。
   - 多条连续正向政策可在 cap 内累加；不同符号若允许写入会相互抵消。

6. **overlay 选择**
   - 默认选 hard。
   - 仅当 `abs(cell) > abs(hard)` 且二者同号时选 cell。
   - 因此 cell 不会用相反方向覆盖当前即时政策，也不会在较弱时替代 hard。

7. **基础仓位叠加与 clipping**
   - `unclipped_target = base_exposure + selected_overlay`
   - `target = clip(unclipped_target, 0, 1)`。

8. **负向 cash_H 风险退出**
   - 条件：fresh negative accepted adjustment 且 `short_gate=cash_H`。
   - 动作：立即将 `cash_remaining=H`；触发日及后续有效日强制 `target=0`，逐日倒计时。
   - 它优先于基础仓位和 overlay，因此是最终覆盖规则。

9. **交易层合法性和调仓阈值**
   - 目标保持 long-only `[0,1]`。
   - `TargetWeightSeriesStrategy` 对小于 3% 的仓位差不发单；这是执行规则，不是 PolicyGate 的语义规则。

### 4.3 不存在或并非独立规则的项目

- **旧政策重新发布/重复新闻**：事件层有 `is_repeat_policy`，brief 会把它展示给上游，但 Fixed Gate 没有独立的发布日期重发规则；主要靠 API LLM 的 `already_priced`。
- **救市型政策**：没有 `rescue_policy=True` 的显式分支；救市语义可能反映在 direction/tradability/conviction/rationale 中。
- **利好但市场下跌背离**：rev7 不通过只阻止持久写入，不会拒绝即时正向 hard overlay。
- **horizon 权重**：`expected_horizon` 进入 LLM/SFT prompt，但 Fixed Gate 的 H 是配置常量，不读取该字段。
- **pricing status 权重**：`already_priced` 是二元清零，不是连续权重。

### 4.4 冲突处理伪代码

```python
adj = 0 if already_priced else gain * raw_policy_adj
hard, hard_remaining = update_hard(adj, old_hard, H)
cell = lambda_ * old_cell

if adj != 0 and price_confirmation_passed and positive_state_write_allowed:
    cell = clip_abs(cell + adj, cap)

overlay = hard
if same_sign(cell, hard) and abs(cell) > abs(hard):
    overlay = cell

target = clip01(base + overlay)
if fresh_negative or cash_remaining_before > 0:
    target = 0
```

### 4.5 参数版本漂移

- 当前 AAAI TeX 和已归档主结果使用 Fixed `H=10, lambda=0.90, cap=0.60, rev7, cash_H`。
- 当前 `fixed_config()` 后来改成了 `lambda=0.92`。
- 最新 SFT 教师使用 `H=10, lambda=0.92, gain=1.5, cap=1.0, rev7, cash_H`。

因此不能用当前函数默认值重跑就声称完全复现旧主表，必须读取对应产物元数据。

---

## 5. 原始规则门如何产生交易信号

原始规则门最终输出的是**每日目标 exposure/target weight**，不是 tradable label、抽象 gate score 或离散交易动作。`policy_gate_weights` 返回日期→权重序列，`TargetWeightSeriesStrategy` 再把权重差转成订单。

不同 base 使用同一门状态逻辑，但目标仓位不同：

```text
target_weight(base, t) = clip01(base_weight(base, t) + selected_policy_overlay_t)
```

遇到 active `cash_H` 时覆盖为 0。最终仓位不是纯政策门独立决定，而是“base + overlay”；但在 `CASH` base 上，政策门可以独立建立正向仓位，因此也能作为 policy-only 策略运行。

### 5.1 真实计算例

来自 2023-03-08 证券 ETF、B&H base 的激进教师样本：

```text
direction=short, tradable=0.70, conviction=0.60
raw_adj = 0.5 × (-1) × 0.70 × 0.60 = -0.21
accepted_adj = 1.5 × -0.21 = -0.315
base = 1.0
普通叠加结果 = 1.0 - 0.315 = 0.685
fresh negative → cash_H 触发
最终 target_exposure = 0.0，cash_remaining_after = 9
```

该目标到 `BacktestEngine` 后并不在当天收盘成交，而是次交易日开盘按 100 股整数手执行。

---

## 6. SFT 数据是如何生成的

### 6.1 当前最终标签来源

**[最新候选] 标签完全由 aggressive Fixed PolicyGate 规则教师生成，是 pseudo-label。**

生成链路：

1. `scripts/build_llm_admission_distill_sft.py` 读取 Mongo `daily_decisions`。
2. 对 B&H/MR/TREND/DEFENSIVE/CASH 计算同日 base 暴露和 PIT 市场特征。
3. `policy_gate_distillation.py::trace_fixed_policy_gate` 按日期顺序跑完整教师状态机。
4. `teacher_completion` 生成 assistant JSON，包括门轨迹、状态转移、最终 target 和 admission/action。
5. `attach_teacher_state` 只把**决策前**状态放进 user input，不把教师答案泄漏到 input。

当前最终 SFT 没有用未来收益决定标签，没有人工审核，也没有把上游 API LLM 输出再人工修正。它学习的是规则教师行为，而不是“历史上实际赚钱的最优动作”。

### 6.2 旧的未来收益标签版本

**[旧版]** `scripts/build_llm_admission_sft.py` 曾实现 horizon=5/10 的 execution-level future edge：用 next-open 到未来 close 的收益，比较 candidate exposure 与 base exposure；正 edge 标 admit，负向减仓优于持有时标 risk_off，并通过 `date+horizon < test_start` 防止标签跨入测试期。

这个版本确实写过、跑过 MVP，`run_llm_admission_walkforward.py` 仍主要调用它；但它不是当前 aggressive Fixed distillation 的标签源。配置文件顶部的 `horizon:5/edge_threshold:0` 也是这条旧链路的默认值。

### 6.3 当前 SFT 输入

`llm_admission.py::build_user_prompt` 实际包含：

- 日期、行业、ETF；
- policy summary/rationale；
- `tradability/direction/conviction/expected_horizon/already_priced`；
- 7/20 日行业收益、相对收益、MA20、波动、回撤；
- base 名称、base exposure、position state；
- long-only/no-short/T+1 约束；
- 决策前 `cell/hard/hard_remaining/cash_remaining` 以及 H/lambda/cap/market/short 模式。

限制：样本 meta 中有 `policy_gain=1.5`，但当前 prompt 的 gate state 没有显式打印 `policy_gain`；模型把它当成训练分布中的固定规律学习。另一个小问题是非 MR base 的 `current_position_state` 常沿用源 daily decision 的 `chosen_strategy=MEAN_REVERT`，虽然 `base` 和 `current_base_exposure` 本身正确。

### 6.4 当前 target/output

```json
{
  "gate_trace": {
    "digestion_gate": "passed|blocked",
    "price_confirmation": "pass|fail|not_checked",
    "immediate_overlay": "positive|negative|none",
    "overlay_source": "hard|cell|none",
    "persistent_state": "written|decayed|inactive",
    "cash_h": "triggered|active|inactive",
    "exposure_clip": "lower|upper|none"
  },
  "state_transition": {
    "raw_adjustment": 0.0,
    "accepted_adjustment": 0.0,
    "selected_overlay": 0.0,
    "decaying_state_after": 0.0,
    "hard_overlay_after": 0.0,
    "hard_remaining_after": 0,
    "cash_remaining_after": 0
  },
  "target_exposure": 0.0,
  "admission": "admit|reject|risk_off",
  "action": "increase|keep|reduce|cash",
  "confidence": 0.0,
  "reason": "template-generated explanation"
}
```

`confidence` 和 `reason` 是规则模板产物，不是经过概率校准或人工解释质量评估的金标准。

### 6.5 数量、类别与划分

最终训练目录：`outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/`。

| 文件 | 条数 | 日期 | admit | reject | risk_off |
|---|---:|---|---:|---:|---:|
| `train.jsonl` | 7002 | 2023-01-03..2024-05-15 | 4159 | 2255 | 588 |
| `valid.jsonl` | 778 | 2024-05-15..2024-06-28 | 341 | 350 | 87 |
| `train_full.jsonl` | 7780 | 2023-01-03..2024-06-28 | 4500 | 2605 | 675 |
| `truth_2024h2_all.jsonl` | 3125 | 2024-07-01..2024-12-31 | 1984 | 1136 | 5 |
| 2025 truth/eval | 5850 | 2025-01-01..2025-12-31 | 3279 | 2191 | 380 |

每个 base 在 `train_full` 各 1556 条。训练脚本还按 state-write/active/price-pass 做过采样，实际写给 trainer 的有效训练行约 11825，但独立原始行仍是 7780。

### 6.6 三条真实 SFT 标签解释

1. **计算机/CASH/正向通过市场门**：raw 0.0375，乘 gain 后 0.05625，rev7 通过，写入 cell，CASH base 从 0 增到 0.05625，标签 `admit/increase`。
2. **证券/B&H/负向政策**：raw -0.21，accepted -0.315，触发 `cash_H`，target 从 1 变 0，标签 `risk_off/cash`。
3. **医疗/B&H/正向但已满仓**：accepted 0.016875，rev7 失败所以不写 cell；hard overlay 仍存在，但 `1+0.016875` 被上限裁到 1，最终无边际仓位变化，标签 `reject/keep`。这说明 admission 标签是从最终目标动作派生，不等同于“市场门是否通过”。

---

## 7. SFT 模型到底学习什么

准确的一句话是：

> **该 SFT 模型学习的是“已有政策语义标签 + PIT 市场状态 + 基础策略暴露 + PolicyGate 决策前状态”到“规则教师的完整门轨迹、状态转移和最终目标暴露 JSON”的映射。**

- 它是**模仿完整 Fixed Gate**，不只是学习上游 LLM 的结构化标注。
- 它同时看到政策语义和市场状态。
- 输入不包含教师执行结果，只含 pre-decision state；测试 `tests/test_llm_admission.py::test_distill_prompt_contains_only_predecision_gate_state` 专门验证这一点。
- 输出比旧规则函数更冗长，但 `target_exposure` 与规则门目标相同；同时输出可审计 trace/state。
- 形式上是单一 causal LM 的结构化生成任务，语义上包含离散分类、多字段数值回归和状态转移；代码没有为这些子任务定义独立损失权重。
- 损失是 completion-only token cross-entropy，见 `scripts/train_llm_admission_lora.py` 的 response template masking 和 `SFTTrainer`。
- 基座是本地 `/mnt/d/models/Qwen2.5-7B-Instruct`。
- 使用 4-bit NF4 double-quant QLoRA；基座冻结，仅训练 LoRA。最终 adapter 为 `r=16, alpha=32, dropout=.05`，目标层为 q/k/v/o/gate/up/down projections，约 4037 万个 adapter 参数。
- 最终实际训练参数：2 epochs、LR `2e-4`、max length 1536、device batch 8、gradient accumulation 1、BF16；训练产物在 `runs/llm_admission_lora/policy_gate_fixed_2023_2024h1_gain150_cap100_e2/`。
- 推理时不再调用 Fixed Gate 计算目标；仍需上游 API LLM（或已持久化语义字段）提供 policy verdict。

`train_metrics.json` 记录 runtime 9166 秒、train loss 0.01038、eval loss 0.00020。最终训练把原 valid tail 合并进 `train_full`，所以该 eval loss 只可视为训练诊断，不能当独立泛化证据。

---

## 8. SFT 后的最终交易流程

### 8.1 原始规则版

```text
原始政策
→ event extraction / PIT brief
→ API LLM PolicyTradeVerdict
→ raw policy adjustment
→ 外部 deterministic digestion + rev7 + hard + memory + cash_H
→ base + overlay → target weight
→ 3% rebalance threshold
→ T+1 next-open execution
```

### 8.2 SFT 训练阶段

```text
Mongo daily_decisions + price panel
→ 五种 base 暴露
→ aggressive Fixed teacher 顺序回放完整状态
→ (pre-state input, teacher full JSON target)
→ 时间切分/状态样本过采样
→ Qwen2.5-7B QLoRA completion-only SFT
→ LoRA adapter
```

### 8.3 SFT 推理和交易阶段

```text
新政策 → 原 API LLM verdict
+ 当日 PIT 市场特征 + base 暴露 + 上一日模型 state
→ Qwen + adapter 生成 full JSON
→ robust parse / state sanitize / [0,1] clip
→ 生成当日 target_weight，并把模型 state_after 带到下一日
→ TargetWeightSeriesStrategy
→ BacktestEngine
```

### 8.4 哪些规则还在模型外

最新完整状态 SFT 已把 digestion、rev7、hard H、cell decay/accumulation、cash_H 和 exposure clipping 的教师行为都监督到模型输出中；正常推理不再执行 deterministic Fixed Gate。

模型外仍保留：

- 上游政策事件检索和 API LLM semantic parser；
- 市场特征和 base 暴露计算；
- rollout 状态承接与数值合法化；
- 解析失败 fallback；
- long-only clipping、3% 调仓阈值、交易成本、T+1 与涨跌停执行约束。

`scripts/infer_llm_admission.py` 的最终运行使用 `--use-model-target-exposure --rollout-state`。JSON 解析支持纯 JSON、code fence 和从附加文字中抽取首个平衡对象；失败则 `reject/keep/confidence=.05`，目标回到 base，并对上一状态做保守续接。2025 共 5/5850 条 malformed JSON。

代码风险：resume 重建状态时 tuple key 的顺序与正常 `state_key()` 不一致（`(base,sector,ticker)` 对 `(sector,ticker,base)`），中断续跑可能错误重置某些 rollout state；完整未中断结果不必然受影响，但断点恢复需要修复后再作为论文复现路径。

---

## 9. Policy Memory Cell 和时间机制

### 9.1 公式

令 `a_t` 为通过 digestion 后的政策调整，`m_t` 为 cell，`h_t` 为即时 hard overlay：

```text
raw_t = 0.5 × sign(direction_t) × tradable_t × conviction_t
a_t   = 0                         if already_priced_t
        gain × raw_t              otherwise

h_t = a_t, remaining=H            if a_t != 0
      h_(t-1), remaining-1         if prior hard is active
      0                            otherwise

m_t^- = lambda × m_(t-1)
m_t = clip_abs(m_t^- + a_t, cap)   if price gate passes and state write allowed
      m_t^-                         otherwise
```

最终从 hard/cell 中选同号且绝对值更大的 overlay，再做 `clip01(base+overlay)`；fresh negative 及有效 cash countdown 强制 target=0。

### 9.2 参数与叠加

- 稿件 Fixed：H=10、lambda=.90、cap=.60。
- 当前普通 distillation 默认：H=10、lambda=.92、cap=.60。
- 最新 aggressive teacher：H=10、lambda=.92、gain=1.5、cap=1.0。
- 多个正向确认政策在 cell 中累加到 cap；每日衰减。
- 正负处理不对称：正向可以写持久 cell；负向主配置走 `cash_H`，而非对称负 cell。
- `expected_horizon` 不决定 H；H 是人工/网格参数。
- 信号没有简单“第 N 天全部失效”：hard 在 H 日后归零，cell 理论上指数衰减直到阈值归零，cash 在 H 日后结束。

### 9.3 机制归属

| 机制 | 稿件规则老师 | 当前 SFT 标签 | SFT 正常推理外部执行 | 状态 |
|---|---|---|---|---|
| raw policy adjustment | 是 | 是 | 上游字段/输入 | 当前 |
| digestion/already_priced | 是 | 是 | 否（模型内化） | 当前 |
| rev7 confirmation | 是 | 是 | 否（模型内化） | 当前 |
| hard H | 是 | 是 | 否（模型生成状态） | 当前 |
| cell decay/accumulation | 是 | 是 | 只负责承接模型 state | 当前 |
| cash_H | 是 | 是 | 只负责承接模型 state | 当前 |
| rolling parameter selection | 稿件 Exec-WF 是 | 有 rolling teacher 数据/adapter | 最新 aggressive fixed 不用 | 部分完成 |

`build_llm_admission_rolling_sft.py` 和两个 rolling adapter 表明“把每季度选出的教师配置蒸馏进模型”已经实现并训练；但没有找到对应 rolling SFT 的完整预测和回测产物，因此不能把它列为最终 SFT 结果。

---

## 10. 基础策略和门控关系

基础策略实现位于 `tradingagents/baseline/strategy_lib.py`，主实验构建见 `evaluate_policy_gate_walkforward_20260705.py::build_base_panel`。

| Base | 原始暴露 | Gate 如何修改 |
|---|---|---|
| B&H | 恒为 1 | 正向常因上限无效；负向/cash_H 可降仓 |
| MR | `clip(0.5 - 0.4*z(close vs MA20),0,1)` | 在连续均值回复暴露上加政策 overlay |
| TREND | close>MA20 时 1，否则 0 | 加 overlay 或风险退出 |
| DEFENSIVE | close>MA60 时 .5，否则 0 | 加 overlay 或风险退出 |
| CASH | 恒为 0 | 正向 policy overlay 可独立建仓；负向仍为 0 |

Gate 不是乘法 multiplier，也不在策略之间切换；它通常是加法调节，并由 clipping/cash_H 覆盖。所有 base 使用同一套 policy state 逻辑，但由于 base 不同，最终 admission 和 target 可能不同。

对用户给出的选项：

- **稿件规则版本最接近 B**：LLM 输出政策语义信号，规则和 base 算最终仓位。
- **最新完整 SFT 最接近 A，但需加限定**：模型直接生成最终 target exposure，不过这个 target 明确以 base exposure 为输入，是“学习后的 base overlay 结果”，不是从原文端到端任意配仓。
- 不是 C：没有输出单一 multiplier。
- 不是 D：不选择 base strategy。

---

## 11. 回测和执行设置

- **标的**：5 个 A 股行业 ETF，不是个股组合，也不是直接交易行业指数。
- **方向**：long-only，目标权重 `[0,1]`，禁止做空。
- **信号时点**：策略在 T 日 close 后看到当日 bar 并生成信号。
- **成交时点**：`BacktestEngine` 默认 `fill_policy=next_open`，T+1 交易日 open 成交；见 `engine.py:152-175,226-234`。
- **持仓 T+1**：`ETF_COSTS.lock_days=1`，新买份额下一交易日解锁。
- **手数**：100 股；`Portfolio.resolve_target_weight` 将目标转换为整数手。
- **佣金**：双边 0.00005，无最低佣金；ETF 无印花税。
- **滑点**：论文主表 `0 bps`；代码支持覆盖，但主表 metadata 明确为 0。
- **涨跌停**：默认开启 limit-up/down guard；主板约 9.9%、创业板/科创板约 19.9%。对 ETF 使用同一执行保护是保守近似。
- **停牌/缺价格**：无 bar 或无 open 时 pending signal 跳过；不是价格插值成交。
- **调仓阈值**：实际仓位与目标差小于 0.03 时不发单，见 `target_weight_series.py::on_bar`。
- **期末**：论文执行脚本使用 `liquidate_at_end`，期末按最后 close 强制平仓；这与通常的 next-open 规则不同，但所有比较 arm 共用。
- **收益**：权益终值/初始资金-1；日收益为简单收益；CAGR 按 252 日；Sharpe 为日均收益/样本标准差×sqrt(252)；见 `tradingagents/backtest/metrics.py::compute/_sharpe`。
- **汇总方式**：单行业运行内部是连续权益复利；论文主表是 5 行业×2 年=10 个独立 BacktestEngine 运行指标的算术平均，不是一个五 ETF 组合净值。

当前 AAAI 主表使用：`BacktestEngine_next_open_ETF_COSTS`、T+1、0 bps、3% threshold、long-only、5 ETF、2024–2025。证据在 `codex_tmp/aaai_policy_gate_execution_wf_select/execution_wf_select_summary_2024_2025.csv` 和同目录 metadata。

---

## 12. 实验版本和主要结果

### 12.1 当前稿件主实验

- 主文：`docs/aaai2027_full_draft/PolicyGateAAAI2027FullDraft.tex`。
- 主运行脚本：`codex_tmp/evaluate_policy_gate_execution_walkforward_select_20260706.py`，核心规则复用 `evaluate_policy_gate_walkforward_20260705.py`。
- 主结果：`codex_tmp/aaai_policy_gate_execution_wf_select/execution_wf_select_summary_2024_2025.csv`。
- 选择参数：`execution_wf_selected_params.csv`；过去 12 个月训练、下一季度测试，2024–2025 共 8 个季度。

主表均值（10 个行业年运行）：

| Base | Base only | Fixed rule | Exec-WF rule | Exec-WF edge vs base |
|---|---:|---:|---:|---:|
| B&H | 13.23% | 15.85% | 16.08% | +2.85 pp |
| MR | 4.01% | 12.89% | 13.18% | +9.17 pp |
| TREND | 10.51% | 13.09% | 14.52% | +4.01 pp |
| DEFENSIVE | 5.21% | 12.68% | 14.15% | +8.94 pp |
| CASH | 0.00% | 8.13% | 9.81% | +9.81 pp |

这些全是**规则门**结果，不是 SFT gate。

### 12.2 统计检验和失败案例

产物集中在 `codex_tmp/aaai_policy_gate_final_experiments/`，参数见 `run_metadata.json`：

- daily moving-block bootstrap：5000 次，block=5/10。Exec-WF vs base 仅 DEFENSIVE 在 block=10 达 5% 显著（p=.0368）；MR p=.0504，CASH p=.0608，其余不显著。
- event-level bootstrap：horizon 5/10/20，trigger 为门与 base 权重差绝对值>3%，5000 次。MR/TREND/DEFENSIVE/CASH 对 base 多数显著，B&H 不显著。它与 daily portfolio bootstrap 回答的问题不同，不能互相替代。
- top-day removal：移除 0/1/3/5/10 个最大 edge 日；既有 fast replay，也有 BacktestEngine 版本。结果显示收益有明显 top-day 集中，不能只报告原始均值。
- yearly OOS：2024 选参→2025 测试，文件 `yearly_oos_2024_train_2025_test_metrics.csv`。
- 2023H2 失败案例：MR，2023H1 选出的 off-market-gate 参数在 2023H2 为 -5.46%，差于 base -3.89% 和 Fixed -3.66%；见 `mr_2023h2_failure_metrics.csv`。

### 12.3 规则消融与 placebo

`codex_tmp/aaai_policy_gate_execution_ablation/execution_ablation_summary_2024_2025.csv` 已运行 MR 和 CASH：

| Arm | MR | CASH | 类型 |
|---|---:|---:|---|
| base only | 4.01% | 0.00% | base |
| LLM policy only | 6.29% | 2.59% | 只用原始 policy_adj |
| full Fixed Gate | 12.89% | 8.13% | rules-only |
| no cell accumulation | 9.60% | 3.96% | 规则消融 |
| no market confirmation | 13.53% | 10.31% | 规则消融，收益反而更高 |
| no short cash gate | 10.66% | 8.06% | 规则消融 |
| no novelty/digestion | 12.37% | 7.57% | 规则消融 |
| random fire | 6.44% | 4.49% | placebo |
| direction shuffle | 7.04% | 5.57% | placebo |
| market only | 6.46% | 2.45% | placebo |

这组结果说明组件不是都单调提高收益，尤其 no-market 更高；市场门更可能是结构性先验/风险控制，而不能仅以收益贡献包装。

### 12.4 外部基线

`codex_tmp/evaluate_external_method_baselines.py` 及 `codex_tmp/aaai_external_baselines/external_baseline_summary.csv` 已运行 Dictionary、Chinese Financial PLM、Direct LLM、Text-to-Return、Policy-only FinMem。Direct LLM 均值 12.19%，Policy-only FinMem 14.77%。这些方法是从 CASH 独立建仓的外部对照，不是本地 Qwen 的 same-prompt prompt-only admission baseline，也未写入当前 TeX 主表。

### 12.5 最新 SFT 候选实验

- 教师：aggressive Fixed `gain=1.5, cap=1.0, lambda=.92`。
- adapter：`runs/llm_admission_lora/policy_gate_fixed_2023_2024h1_gain150_cap100_e2/`。
- 推理：`outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/predictions_with_2024h1_warmup.csv`，11755 行；2024H1 只 warm state。
- 回测/分析：同目录 `backtest_2024h2/`、`backtest_2025/`、`ANALYSIS.md`。

五 base 平均：

| Window | Base | 原 Fixed | Learned | Aggressive teacher |
|---|---:|---:|---:|---:|
| 2024H2 | 11.94% | 17.51% | 20.49% | 20.07% |
| 2025 | 5.33% | 11.45% | 13.45% | 13.58% |

蒸馏诊断：2024H2/2025 admission-action accuracy 99.97%/99.88%，target MAE 2.40/1.99 pp，2025 有 5 条非法 JSON。2024H2 learned 比教师高 0.43 pp 主要来自平均多配约 2.01 pp，不可解释为学出了比老师更优的门。

### 12.6 已废弃/未闭环版本

- `build_llm_admission_sft.py`：future-edge 标签 MVP，[旧版]。
- `run_llm_admission_walkforward.py`：仍接旧 future-edge builder，不是当前 rule-distill walk-forward，[旧接口/需重写]。
- MR-only admission、gate-trace、full-state、lambda092 multibase 目录：[历史迭代]。
- `build_llm_admission_rolling_sft.py` + rolling adapters：[已实现并训练，但未找到完整 SFT 推理回测结果]。
- prompt-only local Qwen：`debug_prompt_only.csv` 只有 16 条数据行，[smoke test，不是 OOS baseline]。
- `policy_node.py`、`policy_offense_pipeline.py`、`calibration_pipeline.py`、`selection_pipeline.py`：[早期架构/诊断链路，不是当前论文主表]。

---

## 13. 当前必须补充的对照实验

| 实验 | 当前状态 | 证据/缺口 |
|---|---|---|
| Base strategy only | 已有 | 主表五 base |
| Direct LLM | 已有外部版本 | `aaai_external_baselines`；但不是同 prompt 本地 Qwen |
| 原始 rules-only gate | 已有 | Fixed 和 Exec-WF 主表 |
| SFT-only gate | 最新候选已有 | 完整状态模型直接出 target；但参数选择非 pristine OOS |
| SFT + remaining execution rules | 部分已有 | clipping/T+1/cost 始终保留；没有“再外挂 rev7/memory”的独立 arm |
| 随机 gate | 已有 | random_fire placebo |
| 去 duplicate/digestion | 已有规则消融 | no_novelty_filter；不是重新训练 SFT |
| 去 already-priced | 同上 | 与 duplicate 合并为同一布尔门 |
| 去 market confirmation | 已有规则消融 | no_market_confirmation |
| 去 memory cell | 已有规则消融 | no_cell_accumulation |
| 去 SFT，仅人工规则 | 已有 | Fixed/Exec-WF |
| 规则标签训练，人工标注测试 | 没有 | 无人工 gold admission/target 集 |
| 未见政策/同义改写泛化 | 没有 | 无文档级或 paraphrase split |
| 跨年份/市场状态泛化 | 部分有 | 2023+H1→H2/2025；但 gain/cap 看过 2025 后选择 |
| 同 prompt 的 prompt-only Qwen | 没有完整 OOS | 仅 16-row smoke |
| 完整 SFT walk-forward | 没有 | rolling adapter 有，推理/回测闭环缺失 |
| 规则组件蒸馏后消融 | 没有 | 现有消融只作用于 deterministic teacher |

### 最容易被审稿人质疑的问题

1. **SFT 只证明规则可蒸馏，不证明标签是真实最优交易动作。** 没有人类 gold test，也没用独立未来收益目标验证 admission 正确性。
2. **缺少公平的 prompt-only 对照。** 必须用同一个 Qwen、同一 prompt、同一输入、同一执行，只去掉 adapter。
3. **最新 aggressive SFT 的教师超参数看过 2025。** 需要预注册参数后做新时期测试，或按严格 nested walk-forward 重新选择。
4. **验证集不独立。** 五 base 复制、同一天跨 train/valid、无政策文档 group split，会夸大 eval loss 和结构准确率。
5. **规则蒸馏没有真正完成 walk-forward。** 当前 `run_llm_admission_walkforward.py` 仍属于旧 future-edge 标签路径。
6. **结果改善可能来自更高 exposure。** 需要 exposure-matched/volatility-matched 比较，尤其 2024H2。
7. **市场门的作用解释不稳。** no-market 收益更高，若称其提升 alpha 会被数据反驳；更适合检验稳定性、尾部风险和状态迁移。
8. **复现配置漂移。** TeX Fixed lambda=.90、当前代码=.92、最新教师 gain/cap 未写入默认 YAML；最终命令和 git commit 也未统一固化。
9. **断点恢复状态 key 潜在错误。** 修复并做 interrupted-vs-uninterrupted equivalence test 后才可依赖 resume。

建议优先级：同 prompt prompt-only OOS → 严格 nested SFT walk-forward → policy/document group split → exposure-matched return → 人工小规模 gold test。

---

## 14. 最终总结

本项目把政策文本先转成 `tradable/direction/conviction/horizon/already_priced/rationale`，再与价格状态和基础策略仓位结合。当前论文主版本用消化过滤、7/20 日价格确认、即时冲击、衰减记忆和负向 cash_H 规则生成 long-only ETF 目标仓位，并以历史窗口选择门参数。最新 PolicyGate-L 把激进 Fixed Gate 的完整状态转移和目标暴露作为伪标签，用 Qwen2.5-7B QLoRA 学习规则教师；推理时仍需上游政策解析、市场/base 特征、状态承接和交易执行，但不再运行原 Fixed Gate。模型会直接生成以 base 为条件的最终目标仓位；base 提供价格策略锚点，gate 负责政策增减仓和风险退出。现有证据主要证明“规则可被高精度蒸馏”，尚不能证明模型发现了超越规则的真实最优 admission。

候选名称：

1. **Rule-Distilled Stateful Policy Gate**：最符合最新 SFT 代码，强调规则蒸馏、状态和最终仓位。
2. **Execution-Calibrated Policy Memory Gate**：最符合当前 AAAI 稿件主方法 Exec-WF。
3. **Prior-Guided Policy Trading Framework**：适合作为涵盖上游 LLM、规则门和 SFT 蒸馏的总框架名，但较宽泛。

在用户给出的名称中，**Rule-Distilled Policy Admission Model** 最符合最新 PolicyGate-L；`LLM-Based Policy Gate` 太宽，容易让读者误以为模型从原始文本端到端决定交易。

---

## 审计复核记录

- 本次未修改 raw data、配置、模型或实验产物，只新增本文档。
- `tests/test_llm_admission.py`：2026-07-16 在 `policy-agent-312` 环境运行，16 tests passed。
- 当前工作树原本已有大量未提交改动；本文没有尝试清理或回滚它们。
