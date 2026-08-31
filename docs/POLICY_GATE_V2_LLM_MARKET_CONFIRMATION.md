# Policy Gate v2: LLM 协同市场确认探索设计

本分支用于探索一个新问题：LLM 不预测价格、不输出买卖，而是判断市场表现与政策语义是否一致，以及当前价格变化中有多少可以归因于政策。

当前正典框架保持不变：

```text
policy text -> LLM policy reasoner -> novelty gate -> rule market gate -> policy memory -> ETF position
```

v2 只在 `rule market gate` 周围新增可开关模块，不替换现有规则门。

## 核心边界

LLM 不能回答：

```text
明天会不会涨？
该不该买？
目标仓位是多少？
```

LLM 只能回答：

```text
市场表现是否符合这条政策的经济含义？
政策信号是否还值得写入 memory？
当前市场变化中有多少可能来自这条政策？
```

这把问题从价格预测改成两个更可解释的任务：

1. **Semantic Market Consistency**
   市场行为是否与政策语义一致。

2. **Policy Contribution Attribution**
   当前行业变化有多少可以归因于政策，而不是大盘、海外映射、普通反弹等其他原因。

## 三种融合方案

### 方案 A: Rule First + LLM Review

规则门先判断。如果规则很确定，直接采用规则；只有灰色区域才调用 LLM。

```text
rule score >= high_threshold -> pass
rule score <= low_threshold  -> block
otherwise                   -> LLM review
```

灰色区域例子：

```text
7日行业收益接近0
相对沪深300收益接近 -2%
价格贴近 MA20
成交/波动出现分歧
```

优点：

- 最容易解释。
- 成本最低。
- 不会让 LLM 覆盖硬规则。
- 最符合当前框架，改动最小。

缺点：

- AI 成分只出现在边界样本。
- 如果规则本身错得很自信，LLM 不会介入。

### 方案 B: Rule + LLM Parallel Fusion

规则和 LLM 同时输出分数，然后加权融合：

```text
final_score = rule_weight * rule_score + llm_weight * llm_consistency
```

也可以加入政策归因：

```text
final_score =
  0.50 * rule_score
+ 0.25 * llm_consistency
+ 0.25 * policy_contribution
```

优点：

- 最容易提升收益，因为每个样本都允许 LLM 调整。
- AI 成分最明显。
- 适合做完整 ablation。

缺点：

- 成本最高。
- 权重容易过拟合。
- 解释性弱于 Rule First。

### 方案 C: Rule Hard Constraint + LLM Soft Adjustment

规则仍是硬约束，但 LLM 可以调整强度，而不是直接推翻规则。

例子：

```text
rule block + LLM high consistency -> 降低写入强度，而不是完全丢弃
rule pass + LLM low consistency   -> 降低 cell 写入强度
negative policy + market stress   -> 维持 short cash gate
```

优点：

- 比 Rule First 更有 AI 参与。
- 比 Parallel Fusion 更稳。
- 保留规则门的防过拟合能力。

缺点：

- 机制稍复杂。
- 需要清楚解释软调整如何进入 memory。

## 归因方向是否值得做

值得做，而且比“AI Price Gate”更有论文味。

原因：

- 它不是预测涨跌，而是做事件归因。
- 更符合政策文本研究：政策价值来自解释市场重估，而不是替代价格模型。
- 可以自然形成 AAAI 叙事：

```text
LLM as a semantic attribution judge:
whether observed market movement is causally consistent with the policy channel.
```

推荐把它设计成 `Policy Contribution`，输出 0 到 1：

```text
0.80 = 当前行业表现很可能由该政策驱动
0.20 = 更可能是大盘/海外/风格/普通反弹导致
```

但第一阶段不要让归因模块直接控制仓位。更稳的做法是：

```text
Policy Contribution 只调整 memory 写入强度
```

例如：

```text
effective_adj = policy_adj * contribution_score
```

或者：

```text
cell_write = policy_adj * min(consistency, contribution)
```

## 六个问题的判断

| 问题 | 判断 |
|---|---|
| 哪一种最符合 AAAI 风格？ | Policy Contribution Attribution，其次是 Rule First + LLM Review |
| 哪一种最容易提升收益？ | Parallel Fusion，但最容易过拟合 |
| 哪一种最容易过拟合？ | Parallel Fusion，尤其是可调权重过多时 |
| 哪一种最容易解释？ | Rule First + LLM Review |
| 哪一种计算成本最低？ | Rule First + LLM Review，因为只在灰区调用 |
| 哪一种最值得作为论文主模型？ | Rule First + Attribution Review |

## 推荐主模型

论文主模型建议：

```text
Rule First + Attribution Review
```

流程：

```text
1. rev7 / MA20 / relative return 先给 rule score
2. 规则很确定时直接采用
3. 规则灰区时调用 LLM
4. LLM 输出：
   - semantic consistency
   - policy contribution
   - updated confidence
   - should_enter_memory
5. 最终只影响 memory 写入强度，不输出买卖
```

这样保留了规则门的稳定性，也把 AI 创新点放在“语义归因”，不是价格预测。

## Ablation 设计

至少保留以下开关：

```text
rule_only
rule_first_llm_review
parallel_fusion
soft_constraint
attribution_scaled_memory
llm_consistency_only
llm_attribution_only
```

关键对照：

```text
same policy_adj, same base, same H, same cell
只改变 market confirmation 模块
```

避免模型变化、prompt 变化、底仓变化混在一起。

