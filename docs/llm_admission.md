# Learned LLM Policy Admission Judge

This experiment adds a trained second-stage admission judge to PolicyGate. The
existing API LLM parser remains unchanged: it still produces policy semantics
such as direction, tradability, conviction, horizon, repeated/already-priced
flags, and rationale. The new local Qwen model learns whether that interpreted
policy signal has marginal value after conditioning on market state and matched
base-strategy exposure.

## Research Decision: Distill First, Correct Later

The deterministic PolicyGate modules are original contributions of this
project. They are not disposable preprocessing. The learned branch therefore
has two explicitly separated training routes:

1. `policy_gate_distill` is the first implementation target. The fixed gate
   (`H=10`, `lambda=0.90`, `rev7`, digestion, state accumulation, and
   `cash_H`) acts as a teacher. Qwen learns the teacher's combined daily
   admission behavior from policy semantics, market context, base exposure,
   and the point-in-time gate state. This is behavior distillation of the
   original PolicyGate contribution.
2. `outcome_correction` is a later, optional second stage. It compares
   stateful reject/admit/risk-off execution paths using historical T+1 ETF
   outcomes and costs. Its purpose is to let the trained judge deviate from
   the teacher where historical execution evidence is sufficiently strong.

The first route is the current priority because the available outcome-labeled
sample is small. The fixed rule gate, the distill-only adapter, the existing
outcome-only MVP, and any future distill-plus-correction adapter must remain
separate experimental arms.

Build the fixed-gate distillation dataset:

```bash
python scripts/build_llm_admission_distill_sft.py \
  --format sft \
  --base MR \
  --start-date 2023-01-01 \
  --end-date 2023-12-31 \
  --sample-mode active \
  --valid-ratio 0.15 \
  --output outputs/llm_admission/distill_2023_mr/train.jsonl \
  --valid-output outputs/llm_admission/distill_2023_mr/valid.jsonl
```

The teacher is the exact fixed implementation: `H=10`, `lambda=0.90`,
`rev7`, digestion enabled, decaying state enabled, state cap `0.60`, and
`cash_H`. Distillation labels use only point-in-time rule state and never use
future prices.

After adapter inference, measure teacher imitation directly:

```bash
python scripts/eval_llm_admission_distill.py \
  --truth-file outputs/llm_admission/distill_2023_mr/valid.jsonl \
  --predictions outputs/llm_admission/distill_2023_mr/valid_predictions.csv \
  --output outputs/llm_admission/distill_2023_mr/valid_metrics.json
```

For distillation, train only on the assistant JSON tokens. The prompt is masked
from loss, and minority sampling applies only to the training split:

```bash
python scripts/train_llm_admission_lora.py \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --train_file outputs/llm_admission/distill_2023_mr/train.jsonl \
  --valid_file outputs/llm_admission/distill_2023_mr/valid.jsonl \
  --output_dir runs/llm_admission_lora/policy_gate_distill_completion_only \
  --completion-only-loss \
  --label-multipliers risk_off=4,reject=2 \
  --num_train_epochs 1
```

The current stateful prompts require `max_seq_length=1024` (observed maximum
complete sample: 994 tokens). Completion-only training performs a preflight
length audit and fails instead of silently truncating every assistant label.

### Distillation MVP Result

The first 2023 MR experiment used 850 training rows and 150 chronological
validation rows. Training-only sampling changed the effective class counts to
611 `admit`, 336 `reject`, and 284 `risk_off`; validation kept its natural
68/60/22 distribution. With one QLoRA epoch, rank 8, and `q_proj,v_proj` target
modules, the completion-only adapter achieved:

- admission accuracy: `88.67%` (majority baseline: `45.33%`)
- action accuracy: `88.00%`
- `admit` recall: `82.35%`
- `reject` recall: `96.67%`
- `risk_off` recall: `86.36%`
- valid JSON parse rate: `150/150`

The adapter is saved at
`runs/llm_admission_lora/policy_gate_distill_2023_mr_completion_balanced_r8_qv`,
and the detailed metrics are in
`outputs/llm_admission/distill_2023_mr/valid_metrics_completion_balanced.json`.
These numbers measure held-out teacher imitation, not OOS trading performance.
The next experiment must train on data strictly before its test interval and
evaluate target weights through the existing T+1 and ETF-cost backtest path.

One implementation detail must remain explicit in paper comparisons: in the
current fixed-gate code, `rev7` controls whether a cell/state contribution is
written, while the immediate hard overlay still applies when `rev7` fails. The
distillation trace reproduces this implemented behavior exactly; it does not
silently reinterpret `rev7` as a full hard-overlay blocker.

### Frozen 2023 Adapter On 2024 Q1

The unchanged 2023 MR adapter was run on 261 active samples from 2024-01-03
through 2024-03-29. No 2024 row was used for training. All 261 outputs parsed as
valid JSON, but teacher imitation did not carry over at the same level:

- admission/action accuracy: `62.84%`
- majority baseline (`admit`): `63.98%`
- `admit` recall: `51.50%`
- `reject` recall: `89.16%`
- `risk_off` recall: `36.36%`

The largest error cell was 81 teacher-`admit` rows predicted as `reject`. These
were commonly partial-base-exposure cases where the immediate positive hard
overlay increased exposure even though `rev7` price confirmation failed. The
adapter overgeneralized the easier "price confirmation failed -> reject"
pattern and did not reliably preserve the distinction between immediate hard
overlay execution and persistent-state admission. It also recognized only 4 of
11 `cash_H`/negative-overlay `risk_off` rows. Detailed results are in
`outputs/llm_admission/distill_2024q1_mr/metrics.json`.

This result supports expanding the teacher-distillation window and state
coverage before interpreting downstream returns. The next training comparison
should keep this frozen-2023 adapter as a baseline, then train a 2023+2024
adapter and test only on 2025. Increasing epochs or LoRA capacity should be
tested separately from adding years so their effects are identifiable.

The same predictions were also evaluated over 2024 Q1 with the existing
`BacktestEngine`, T+1 next-open fills, `ETF_COSTS`, end liquidation, and zero
additional slippage. The figures below are the mean total returns of five
independent equal-capital sector sleeves:

- MR base only: `-4.75%`
- learned admission: `-4.38%` (`+0.37` percentage points versus base)
- fixed PolicyGate: `-2.56%` (`+2.19` percentage points versus base)

The learned arm improved medical (`+1.19` points), transport (`+0.66`), and
computer (`+0.35`), but reduced auto (`-0.05`) and securities (`-0.32`). It
therefore produced a small aggregate edge over MR but did not recover the fixed
gate's much larger edge. Backtest detail and summary files are under
`outputs/llm_admission/distill_2024q1_mr/backtest/`.

### Gate-Trace Supervision

The enhanced distillation target preserves the final four decision fields but
adds a nested `gate_trace` before them:

```json
{
  "gate_trace": {
    "digestion_gate": "passed",
    "price_confirmation": "fail",
    "immediate_overlay": "positive",
    "overlay_source": "hard",
    "persistent_state": "inactive",
    "cash_h": "inactive",
    "exposure_clip": "none"
  },
  "admission": "admit",
  "action": "increase",
  "confidence": 0.62,
  "reason": "..."
}
```

This auxiliary supervision makes the model reproduce each original PolicyGate
module before emitting the final action. The runtime parser ignores the nested
object and remains compatible with the existing prediction and backtest paths.
The distillation evaluator reports both final-action metrics and per-module
gate-trace accuracy.

The 2023+2024 MR dataset contains 1,962 chronological training rows through
2024-10-31 and 219 natural-distribution validation rows through 2024-12-31.
Training coverage includes 247 price-confirmation passes, 229 persistent-state
writes, 663 already-active persistent states, 133 triggered/active `cash_H`
states, and 611 upper exposure clips. Complete samples require at most 1,062
tokens, so the enhanced run uses `max_seq_length=1152`.
Validation runs every 200 optimizer steps via `--eval-steps 200`; logging can
remain more frequent without repeatedly evaluating the full validation split.

The two-epoch QLoRA run is saved at
`runs/llm_admission_lora/policy_gate_trace_2023_2024_mr_r16_alllinear_e2`.
Final completion-only validation loss was `0.0443`. Deterministic generation on
all 219 chronological validation rows produced valid JSON for every row and
achieved `100%` final admission/action imitation. Gate-trace joint accuracy was
`80.82%`, with per-module accuracy:

- digestion gate: `100%`
- immediate overlay: `100%`
- `cash_H`: `100%`
- overlay source: `96.80%`
- price confirmation: `93.61%`
- persistent state: `93.61%`
- exposure clipping: `87.21%`

The validation split is naturally skewed toward 2024 Q4 (`205` admit, `13`
reject, `1` risk-off), so these figures confirm that the modules are learnable
but are not a substitute for strict 2025 OOS inference and backtesting. The
detailed generation metrics are in
`outputs/llm_admission/distill_2023_2024_mr_gate_trace/valid_metrics.json`.

### 2025 Teacher-Forced State Diagnostic

The frozen 2023+2024 adapter was evaluated on 1,126 active 2025 MR rows. No 2025
row was used for training. This earlier run supplied the fixed teacher's
point-in-time pre-state on every day, so it is an OOS action/sizing diagnostic
but not an autonomous learned-state rollout. Batched greedy generation
(`batch_size=8`) was first
verified byte-for-byte against single-row generation on a smoke sample. All
1,126 OOS outputs parsed as valid JSON.

Final admission and action imitation were both `100%` across 878 `admit`, 172
`reject`, and 76 `risk_off` rows. Gate-trace joint accuracy was `92.54%`:

- digestion gate, immediate overlay, and `cash_H`: `100%`
- price confirmation and persistent state: `97.60%`
- overlay source: `97.16%`
- exposure clipping: `96.71%`

Using the existing `BacktestEngine`, T+1 next-open fills, `ETF_COSTS`, end
liquidation, and zero additional slippage, the mean results of five independent
equal-capital sector sleeves were:

- MR base: `8.30%` total return, `0.750` Sharpe, `-11.12%` max drawdown
- learned admission: `12.90%`, `0.936` Sharpe, `-9.88%` max drawdown
- fixed PolicyGate: `17.28%`, `1.006` Sharpe, `-11.12%` max drawdown

The learned arm added `4.59` percentage points over MR but remained `4.39`
points below the fixed gate. This remaining gap is a sizing issue rather than an
admission issue: the generic confidence/conviction exposure mapping has a 7.21
percentage-point MAE versus the teacher target exposure (95th percentile:
24.38 points). The next controlled extension should supervise and parse the
teacher target exposure, while retaining the current action-only mapping as a
baseline. Detailed OOS metrics and backtests are under
`outputs/llm_admission/distill_2025_mr_gate_trace/`.

### Full-State And Target-Exposure Distillation

The next distillation target extends `gate_trace` with the complete fixed-gate
state transition and exact target weight:

```json
{
  "state_transition": {
    "raw_adjustment": 0.18,
    "accepted_adjustment": 0.18,
    "selected_overlay": 0.18,
    "decaying_state_after": 0.0,
    "hard_overlay_after": 0.18,
    "hard_remaining_after": 10,
    "cash_remaining_after": 0
  },
  "target_exposure": 0.68
}
```

Only pre-decision state appears in the user prompt. All transition and target
fields are assistant labels, so they do not leak teacher outcomes into model
inputs. The full-state dataset passed an explicit prompt leakage audit. Its
maximum complete length is 1,193 tokens, requiring `max_seq_length=1280`.

Inference supports `--use-model-target-exposure`, which clips the generated
target only to the A-share long-only interval `[0, 1]` instead of replacing it
with the generic confidence/conviction sizing formula. It also supports
`--rollout-state`: each sector's predicted after-state becomes its next
pre-state. This autonomous mode must be used for the strict OOS result. Feeding
the fixed teacher's pre-state every day is retained only as a teacher-forced
diagnostic because it does not test whether the learned state machine can roll
forward on its own.

The full-state adapter is saved at
`runs/llm_admission_lora/policy_gate_full_state_2023_2024_mr_r16_alllinear_e2`.
On the 219-row teacher-forced validation split, target-exposure MAE was `3.28`
percentage points, versus `7.21` for the prior generic sizing formula.

The strict autonomous 2025 run initialized each of the five sector states to
zero and then used only the model's predicted after-state as the next pre-state.
All 1,126 JSON and state transitions parsed successfully. Results were:

- admission/action accuracy: `99.91%`
- target-exposure MAE: `2.97` percentage points
- hard and cash countdown accuracy: `100%`
- raw/accepted adjustment exact within `1e-4`: `99.82%`
- MR base return: `8.30%`, Sharpe `0.750`, max drawdown `-11.12%`
- full-state learned return: `13.86%`, Sharpe `0.982`, max drawdown `-9.95%`
- fixed PolicyGate return: `17.28%`, Sharpe `1.006`, max drawdown `-11.12%`

The full-state learned arm added `5.56` percentage points over MR and improved
by `0.96` points over the earlier action-only sizing arm. Its remaining gap to
the fixed gate was `3.42` points. Autonomous rollout exposed one residual state
error: the predicted persistent positive state collapsed toward inactive
(`68.29%` persistent-state accuracy), although immediate hard overlay, target
sizing, and final actions remained accurate. A future state-robustness ablation
should train with perturbed/predicted pre-states or scheduled sampling rather
than returning to teacher-forced OOS evaluation. Detailed files are under
`outputs/llm_admission/distill_2025_mr_full_state/`.

## Local Model Setup

Create the isolated WSL environment:

```bash
cd /home/vincent/kevin/policy_agent
bash scripts/setup_policy_llm_env.sh
```

If WSL has a stale proxy such as `172.23.32.1:7890`, bypass it:

```bash
POLICY_LLM_NO_PROXY=1 bash scripts/setup_policy_llm_env.sh
```

For domestic package mirrors while keeping the PyTorch CUDA wheel on the official
CUDA index:

```bash
POLICY_LLM_NO_PROXY=1 POLICY_LLM_USE_CN_MIRRORS=1 bash scripts/setup_policy_llm_env.sh
```

Download Qwen2.5-7B-Instruct locally:

```bash
conda activate policy-llm-311
python scripts/download_qwen25_local.py \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --output-dir /mnt/d/models/Qwen2.5-7B-Instruct
```

Domestic model download:

```bash
python scripts/download_qwen25_local.py \
  --provider modelscope \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --output-dir /mnt/d/models/Qwen2.5-7B-Instruct \
  --no-proxy
```

Optional OpenAI-compatible local debug server:

```bash
conda activate policy-llm-311
POLICY_LLM_MODEL_DIR=/mnt/d/models/Qwen2.5-7B-Instruct \
  bash scripts/serve_qwen25_vllm.sh
```

## Data Construction

Build 100 debug SFT rows from restored Mongo `daily_decisions`:

```bash
python scripts/build_llm_admission_sft.py \
  --format sft \
  --base MR \
  --start-date 2023-01-01 \
  --end-date 2023-03-31 \
  --label-cutoff-date 2024-01-01 \
  --horizon 5 \
  --limit 100 \
  --output outputs/llm_admission/datasets/debug_100.jsonl
```

Each row is TRL-compatible chat JSONL:

```json
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"{\"admission\":\"reject\",...}"}],"meta":{...},"record":{...}}
```

The input fields come from point-in-time stored decisions:

- policy semantics: `policy_direction`, `policy_tradable`,
  `policy_conviction`, `policy_expected_horizon`, `policy_already_priced`,
  `policy_rationale`
- market context: recent sector returns, relative returns vs `510300.SH`,
  MA20 state, volatility/regime fields
- base strategy: base name and current base exposure

By default, only non-neutral policy candidates above `--min-tradability` are
included. For a small-data MVP, `--balance-train-rejects` may downsample only
the training split's `reject` labels to match `admit` labels; validation and
OOS candidates remain in their natural distribution.

## Labels And Leakage Control

Labels use historical post-event execution-window edge only inside the training
window. For a decision day `T`, the lightweight labeler uses next trading day's
open as entry and the `horizon`-th trading day's close as exit.

- positive policy: `admit/increase` only if the policy overlay beats matched
  base exposure by more than `edge_threshold`
- negative policy: `risk_off/cash` only if reducing to cash beats staying with
  the base exposure
- otherwise: `reject/keep`

For walk-forward runs, training examples are dropped when their label exit date
is on or after the test quarter start.

## Training

```bash
conda activate policy-llm-311
python scripts/train_llm_admission_lora.py \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --train_file outputs/llm_admission/datasets/debug_100.jsonl \
  --output_dir runs/llm_admission_lora/debug \
  --num_train_epochs 1
```

The script uses LoRA/QLoRA, not full fine-tuning. The adapter and tokenizer are
saved in the output directory.

## Inference

Prompt-only baseline:

```bash
python scripts/build_llm_admission_sft.py \
  --format candidates \
  --base MR \
  --start-date 2024-01-01 \
  --end-date 2024-03-31 \
  --limit 100 \
  --output outputs/llm_admission/datasets/2024q1_candidates.jsonl

python scripts/infer_llm_admission.py \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --prompt-only \
  --input outputs/llm_admission/datasets/2024q1_candidates.jsonl \
  --output outputs/llm_admission/predictions/2024q1_prompt_only.csv
```

Adapter inference:

```bash
python scripts/infer_llm_admission.py \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --adapter_path runs/llm_admission_lora/debug \
  --input outputs/llm_admission/datasets/2024q1_candidates.jsonl \
  --output outputs/llm_admission/predictions/2024q1_learned.csv
```

Malformed model output falls back to `reject/keep` with low confidence and logs
the parse error.

## Walk-Forward And Backtest

Fast MVP:

```bash
python scripts/run_llm_admission_walkforward.py \
  --mode frozen_train_2023 \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --bases MR \
  --oos-start 2024-01-01 \
  --oos-end 2024-03-31 \
  --balance-train-rejects \
  --debug-limit 100
```

Full quarterly walk-forward:

```bash
python scripts/run_llm_admission_walkforward.py \
  --mode full_walkforward \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --bases B&H,MR,TREND,DEFENSIVE,CASH \
  --oos-start 2024-01-01 \
  --oos-end 2025-12-31
```

The runner compares:

- `base_only`
- `fixed_policy_gate`
- `prompt_only_llm_admission` or `learned_llm_admission`

All LLM decisions are mapped to long-only daily target weights and evaluated
through the existing `BacktestEngine` with T+1 next-open fills and ETF costs.

## Robustness Experiments: Why Learn Instead Of Running The Rules?

The clean distillation result establishes fidelity, but by itself does not
justify replacing the runtime Fixed Gate. The robustness benchmark tests the
stronger claim: the learned judge can preserve a clean financial-prior decision
when the upstream parser output is incomplete, noisy, or internally
inconsistent.

The benchmark always keeps the original clean Fixed Gate completion as the
reference label. It corrupts only the model/rule input. It never relabels a
corrupted row and never edits raw policy data. The scenarios are:

- direction_conflict: flip the structured direction while keeping rationale
- semantic_score_jitter: perturb tradability and conviction
- digestion_flip: flip repeated/already-priced status
- horizon_alias: replace horizon with an unseen synonymous representation
- semantic_field_missing: mask one or more parser fields
- rationale_dropout: remove text but retain structured fields
- market_jitter: perturb return/MA20 evidence near gate boundaries
- combined: apply several corruptions together

direction_conflict and rationale_dropout form a paired diagnostic. A model that
recovers from direction conflict but degrades when rationale is removed is using
the explanation text as evidence. A deterministic rule cannot do this because
it only sees the corrupted direction field.

### Build noise-augmented SFT

Run this only on the historical training split. The assistant completion remains
the clean full state transition and target exposure.

```bash
conda activate policy-agent-312
python scripts/build_llm_admission_robust_sft.py \
  --input outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/train.jsonl \
  --output outputs/llm_admission/robustness/train_augmented.jsonl \
  --format sft \
  --include-clean \
  --scenario-sampling one \
  --severity medium \
  --scenarios direction_conflict,semantic_score_jitter,digestion_flip,horizon_alias,semantic_field_missing
```

Train this JSONL with train_llm_admission_lora.py exactly like the clean SFT
file. Keep the original clean validation split separately so augmentation does
not hide clean-fidelity regressions.

### Build an OOS corruption benchmark

```bash
python scripts/build_llm_admission_robust_sft.py \
  --input outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/truth_2024h2_all.jsonl \
  --output outputs/llm_admission/robustness/oos_2024h2.jsonl \
  --format candidates \
  --include-clean \
  --severity medium \
  --scenarios all
```

Run the LoRA adapter with the existing inference script. Robustness candidates
carry unique sample_id values, which are now preserved in CSV output.

```bash
conda activate policy-llm-311
python scripts/infer_llm_admission.py \
  --backend vllm \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --adapter_path runs/llm_admission_lora/robust_augmented \
  --input outputs/llm_admission/robustness/oos_2024h2.jsonl \
  --output outputs/llm_admission/robustness/llm_predictions.csv \
  --use-model-target-exposure \
  --batch-size 64
```

Evaluate the learned judge and the corrupted-input runtime Fixed Gate against
the same clean targets:

```bash
python scripts/eval_llm_admission_robustness.py \
  --candidates outputs/llm_admission/robustness/oos_2024h2.jsonl \
  --predictions outputs/llm_admission/robustness/llm_predictions.csv \
  --prediction-name learned_llm \
  --fixed-predictions-output outputs/llm_admission/robustness/fixed_predictions.csv \
  --output outputs/llm_admission/robustness/metrics.json
```

The primary metrics are admission/action accuracy, full decision plus target
accuracy, target-exposure MAE, state-transition MAE, degradation from clean
inputs, and the fraction of corrupted-rule failures recovered by the LLM.

### Structured-only baseline

The structured MLP excludes policy summary and rationale. It tests whether a
small tabular model can obtain the same robustness without a language model.

```bash
python scripts/train_structured_admission_baseline.py \
  --train-file outputs/llm_admission/robustness/train_augmented.jsonl \
  --input outputs/llm_admission/robustness/oos_2024h2.jsonl \
  --model-output runs/llm_admission_structured/robust_mlp.pt \
  --output outputs/llm_admission/robustness/structured_mlp.csv

python scripts/eval_llm_admission_robustness.py \
  --candidates outputs/llm_admission/robustness/oos_2024h2.jsonl \
  --predictions outputs/llm_admission/robustness/structured_mlp.csv \
  --prediction-name structured_mlp \
  --output outputs/llm_admission/robustness/structured_mlp_metrics.json
```

The default robustness evaluation is local and teacher-forced: every method
receives the same clean point-in-time pre-state, so parser robustness is isolated
from state-error compounding. For the economic table, build one scenario per
candidate file, run autonomous state rollout, and feed its daily target weights
through the existing T+1 next-open and ETF-cost backtest. Report both this local
diagnostic and the rollout return degradation; do not present the debug results
as final economic evidence.
## PolicyGate parameter sensitivity

The strict OOS one-at-a-time sensitivity experiment uses a 2024-01-01 teacher-state warm-up and scores 2024H2-2025 only:

```bash
python scripts/run_policy_gate_oat_sensitivity.py \
  --warmup-start-date 2024-01-01 \
  --start-date 2024-07-01 \
  --end-date 2025-12-31 \
  --output-dir outputs/llm_admission/policy_gate_oat_2024h2_2025
```

It scans `H`, `lambda`, state cap `C`, effective strength `kappa=alpha*gamma`, and the four price-prior settings one at a time. Outputs include per-sector/base backtests, matched-base edge, teacher trigger/write counts, frozen student agreement and state errors, overlapping price-condition failures, marginal counterfactual blockers, and an alpha/gamma equivalence check.
