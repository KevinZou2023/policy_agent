# Learnable PolicyGate v1

This path keeps the existing fixed-teacher JSON SFT unchanged as a baseline and
adds a separate model in which the gates and state transition are part of the
forward computation graph.

## Architecture

```text
current policy + latest five prior same-sector events
                         -> Qwen + LoRA policy representation
market context           -> numeric encoder
previous gate state       -> [fast, slow, risk]

all three                 -> novelty / price / risk gates
                          -> signed policy impact
                          -> recurrent state update
                          -> target-exposure head
```

The target head never receives an ungated language representation. This makes
the gate a real bottleneck rather than an auxiliary JSON label.

- `fast_state`: immediate signed policy effect with faster learned decay.
- `slow_state`: price-confirmed positive memory with slower learned decay.
- `risk_state`: persistent negative-policy state replacing a purely hard
  `cash_H` countdown.

Training uses explicit BCE losses for the three gates and Smooth-L1 losses for
accepted impact, the three states, and target exposure. Chronological windows
feed the predicted state into the next day. Teacher forcing is linearly annealed
from `--teacher-forcing-ratio` to `--teacher-forcing-end`.

An optional incremental-return loss is implemented, but it is enabled only when
the JSONL contains `next_open_return`, `forward_return_1d`, or
`execution_return_1d`. This prevents accidentally presenting teacher imitation
as direct return optimization.

## Data validation

```bash
/home/vincent/miniconda3/envs/policy-llm-311/bin/python \
  scripts/train_learnable_policy_gate.py \
  --train-file outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/train.jsonl \
  --valid-file outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/valid.jsonl \
  --policy-events-file codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_only.jsonl \
  --model-name-or-path unused-for-validation \
  --output-dir runs/learnable_policy_gate/data_validation \
  --sequence-length 10 \
  --validate-data-only
```

Use `--policy-events-file` for the paper experiments. Without it, the adapter
falls back to changes in legacy daily policy summaries because the old SFT
JSONL does not contain event IDs.

## One-step smoke training

```bash
/home/vincent/miniconda3/envs/policy-llm-311/bin/python \
  scripts/train_learnable_policy_gate.py \
  --train-file outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/train.jsonl \
  --policy-events-file codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_only.jsonl \
  --model-name-or-path /home/vincent/models/Qwen2.5-7B-Instruct \
  --output-dir runs/learnable_policy_gate/smoke \
  --sequence-length 2 \
  --max-length 256 \
  --max-steps 1
```

## Autonomous inference

```bash
/home/vincent/miniconda3/envs/policy-llm-311/bin/python \
  scripts/infer_learnable_policy_gate.py \
  --input-file outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/valid.jsonl \
  --checkpoint-dir runs/learnable_policy_gate/smoke \
  --policy-events-file codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_only.jsonl \
  --output runs/learnable_policy_gate/smoke/predictions.csv
```

For a strict 2025 test, pass 2024 rows through `--warmup-file` so the 2025
prediction starts from the model's own accumulated policy state rather than a
zero state.
