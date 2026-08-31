#!/usr/bin/env bash
set -u

ROOT=/home/vincent/kevin/policy_agent
BENCH_DIR="$ROOT/outputs/llm_admission/train_bf16_batch_benchmark"
TRAIN_FILE=outputs/llm_admission/multibase_lambda092_corrected/train_2023_2024.jsonl
mkdir -p "$BENCH_DIR"
: > "$BENCH_DIR/summary.tsv"
printf 'precision\tbatch\tgrad_accum\tstatus\tpeak_mib\tmetrics_file\n' >> "$BENCH_DIR/summary.tsv"

source /home/vincent/miniconda3/etc/profile.d/conda.sh
conda activate policy-llm-311
cd "$ROOT"

for spec in 1:8 2:4 4:2; do
  batch=${spec%%:*}
  accum=${spec##*:}
  run_dir="$ROOT/runs/llm_admission_lora/benchmark_bf16_batch_${batch}"
  log="$BENCH_DIR/batch_${batch}.log"
  mem="$BENCH_DIR/batch_${batch}_memory.txt"
  : > "$log"
  : > "$mem"

  python scripts/train_llm_admission_lora.py \
    --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
    --train_file "$TRAIN_FILE" \
    --output_dir "$run_dir" \
    --max_seq_length 2048 \
    --max-steps 50 \
    --num_train_epochs 2 \
    --learning_rate 2e-4 \
    --per_device_train_batch_size "$batch" \
    --gradient_accumulation_steps "$accum" \
    --logging_steps 10 \
    --save_steps 1000 \
    --completion-only-loss \
    --state-multipliers written=4,active=2,price_pass=4 \
    --no-load-in-4bit \
    > "$log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$mem" 2>/dev/null || true
    sleep 1
  done
  if wait "$pid"; then
    status=ok
  else
    status=failed
  fi
  peak=$(sort -nr "$mem" | head -n1)
  printf 'bf16\t%s\t%s\t%s\t%s\t%s\n' "$batch" "$accum" "$status" "${peak:-0}" "$run_dir/train_metrics.json" >> "$BENCH_DIR/summary.tsv"
done
