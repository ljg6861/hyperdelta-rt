#!/usr/bin/env bash
# Strictly Isolated BabyLM 2026 Strict-Small Fast 2-GPU Zero-Shot + Reading Runner (v2)
#
# Usage:
#   bash ~/lrt/babylm_v2/eval/run_fast_zeroshot_v2.sh <hf_export_dir> <run_tag> [eval_T] [--dry-run] [--force]
#
# HARD ISOLATION GUARANTEES:
#   - Writes ALL outputs strictly under ~/lrt/babylm_v2/eval_results/<run_tag>/
#   - NEVER touches ~/lrt/babylm/babylm-eval/strict/results/ or models/
#   - Refuses to launch if GPUs are busy (> 1000 MiB VRAM used, e.g. Run #1 active) unless --force
#
# Balanced 2x RTX 3090 Schedule (~8-10 min wall-clock):
#   GPU 0: entity_tracking (~7.7m) + global_piqa_parallel (~7s) + global_piqa_nonparallel (~7s)
#   GPU 1: blimp_filtered (~2.5m) + supplement_filtered (~20s) + comps (~3.5m) + reading (~1.1m) + ewok_filtered (~27s)

set -euo pipefail

DRY_RUN=0
FORCE=0
POSITIONAL=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) POSITIONAL+=("$arg") ;;
  esac
done

if [ "${#POSITIONAL[@]}" -lt 2 ]; then
  echo "Usage: $0 <hf_export_dir> <run_tag> [eval_T] [--dry-run] [--force]" >&2
  exit 2
fi

HF_DIR="${POSITIONAL[0]}"
RUN_TAG="${POSITIONAL[1]}"
EVAL_T="${POSITIONAL[2]:-}"

EVAL_ROOT="$HOME/lrt/babylm/babylm-eval/strict"
PY="$HOME/lrt/babylm/.eval_venv/bin/python"
V2_EVAL_SCRIPTS="$HOME/lrt/babylm_v2/eval"
OUT_ROOT="$HOME/lrt/babylm_v2/eval_results/$RUN_TAG"
RAW_DIR="$OUT_ROOT/raw"
LOG_DIR="$OUT_ROOT/logs"
SUMMARY_JSON="$OUT_ROOT/fast_zeroshot_summary.json"

# Resolve absolute path if directory exists (allow non-existent paths in --dry-run)
if [ -d "$HF_DIR" ]; then
  HF_DIR="$(cd "$HF_DIR" && pwd)"
elif [ "$DRY_RUN" -eq 0 ]; then
  echo "[ERROR] hf_export_dir does not exist: $HF_DIR" >&2
  exit 1
fi

MODEL_STEM="$(basename "$HF_DIR")"

# Guard: never write inside ~/lrt/babylm/
case "$OUT_ROOT" in
  "$HOME/lrt/babylm/"*)
    echo "[ERROR] Isolation violation: OUT_ROOT cannot be under ~/lrt/babylm/" >&2
    exit 1
    ;;
esac

if [ ! -x "$PY" ]; then
  echo "[ERROR] Official eval venv python not found: $PY" >&2
  exit 1
fi
if [ ! -d "$EVAL_ROOT/evaluation_data/full_eval" ]; then
  echo "[ERROR] Official evaluation_data/full_eval not found under $EVAL_ROOT" >&2
  exit 1
fi

# GPU Busy Safety Guard (prevents colliding with Run #1 or any active GPU workload)
check_gpus_free() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[WARN] nvidia-smi not available; skipping GPU busy check"
    return 0
  fi
  local busy=0
  while IFS=',' read -r idx mem_used util; do
    mem_used="$(echo "$mem_used" | tr -dc '0-9')"
    if [ -n "$mem_used" ] && [ "$mem_used" -gt 1000 ]; then
      echo "[GUARD] GPU $idx is BUSY (${mem_used} MiB used, util=${util})"
      busy=1
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
  if [ "$busy" -eq 1 ] && [ "$FORCE" -eq 0 ]; then
    echo "[ABORT] GPUs are currently occupied! Refusing to run GPU eval (pass --force ONLY if confirmed safe)." >&2
    return 1
  fi
  return 0
}

export LRT_COMPILE=0
export LRT_TRITON_SCAN=1
export LRT_NO_GPU_LOCK=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$EVAL_ROOT:${PYTHONPATH:-}"
if [ -n "$EVAL_T" ]; then
  export LRT_EVAL_T="$EVAL_T"
fi

echo "=== [BabyLM v2 Fast Zero-Shot + Reading] ==="
echo "  HF_DIR      : $HF_DIR (stem=$MODEL_STEM)"
echo "  RUN_TAG     : $RUN_TAG"
echo "  EVAL_T      : ${EVAL_T:-<config default>}"
echo "  OUT_ROOT    : $OUT_ROOT"
echo "  RAW_DIR     : $RAW_DIR"
echo "  DRY_RUN     : $DRY_RUN"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[DRY-RUN] Checking GPU status (informational only):"
  check_gpus_free || echo "[DRY-RUN] Confirmed GPU busy guard active."
  echo "[DRY-RUN] Would run GPU 0: entity_tracking, global_piqa_parallel, global_piqa_nonparallel -> --output_dir $RAW_DIR"
  echo "[DRY-RUN] Would run GPU 1: blimp_filtered, supplement_filtered, comps, reading, ewok_filtered -> --output_dir $RAW_DIR"
  echo "[DRY-RUN] Would summarize via: $PY $V2_EVAL_SCRIPTS/summarize_eval_v2.py --raw-dir $RAW_DIR --model-stem $MODEL_STEM --run-tag $RUN_TAG --mode zeroshot --out-json $SUMMARY_JSON"
  echo "[DRY-RUN] Verified cleanly. Zero GPU jobs launched and zero files modified."
  exit 0
fi

check_gpus_free

mkdir -p "$RAW_DIR" "$LOG_DIR"
cd "$EVAL_ROOT"

MAIN_LOG="$LOG_DIR/fast_zeroshot_master.log"
G0_LOG="$LOG_DIR/gpu0_et_gpiqa.log"
G1_LOG="$LOG_DIR/gpu1_blimp_comps_read_ewok.log"

echo "=== START FAST ZEROSHOT V2 [$RUN_TAG] ($(date)) ===" | tee "$MAIN_LOG"

# GPU 0 Worker: Entity Tracking + GlobalPIQA
(
  export CUDA_VISIBLE_DEVICES=0
  echo "[GPU0] Starting Entity Tracking + GlobalPIQA ($(date))" | tee "$G0_LOG"

  echo "[GPU0] -> entity_tracking" | tee -a "$G0_LOG"
  "$PY" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "$HF_DIR" --backend causal --task entity_tracking \
    --data_path "evaluation_data/full_eval/entity_tracking" \
    --output_dir "$RAW_DIR" --save_predictions --revision_name main >> "$G0_LOG" 2>&1

  echo "[GPU0] -> global_piqa_parallel" | tee -a "$G0_LOG"
  "$PY" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "$HF_DIR" --backend causal --task global_piqa_parallel \
    --data_path "evaluation_data/full_eval/global_piqa_parallel" \
    --output_dir "$RAW_DIR" --save_predictions --revision_name main >> "$G0_LOG" 2>&1

  echo "[GPU0] -> global_piqa_nonparallel" | tee -a "$G0_LOG"
  "$PY" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "$HF_DIR" --backend causal --task global_piqa_nonparallel \
    --data_path "evaluation_data/full_eval/global_piqa_nonparallel" \
    --output_dir "$RAW_DIR" --save_predictions --revision_name main >> "$G0_LOG" 2>&1

  echo "[GPU0] DONE ($(date))" | tee -a "$G0_LOG"
) &
PID0=$!

# GPU 1 Worker: BLiMP + BLiMP-Supp + COMPS + Reading + EWoK
(
  export CUDA_VISIBLE_DEVICES=1
  echo "[GPU1] Starting BLiMP + Supp + COMPS + Reading + EWoK ($(date))" | tee "$G1_LOG"

  echo "[GPU1] -> blimp_filtered" | tee -a "$G1_LOG"
  "$PY" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "$HF_DIR" --backend causal --task blimp \
    --data_path "evaluation_data/full_eval/blimp_filtered" \
    --output_dir "$RAW_DIR" --save_predictions --revision_name main >> "$G1_LOG" 2>&1

  echo "[GPU1] -> supplement_filtered" | tee -a "$G1_LOG"
  "$PY" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "$HF_DIR" --backend causal --task blimp \
    --data_path "evaluation_data/full_eval/supplement_filtered" \
    --output_dir "$RAW_DIR" --save_predictions --revision_name main >> "$G1_LOG" 2>&1

  echo "[GPU1] -> comps" | tee -a "$G1_LOG"
  "$PY" -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "$HF_DIR" --backend causal --task comps \
    --data_path "evaluation_data/full_eval/comps" \
    --output_dir "$RAW_DIR" --save_predictions --revision_name main >> "$G1_LOG" 2>&1

  echo "[GPU1] -> reading" | tee -a "$G1_LOG"
  "$PY" -m evaluation_pipeline.reading.run \
    --model_path_or_name "$HF_DIR" --backend causal \
    --data_path "evaluation_data/full_eval/reading/reading_data.csv" \
    --output_dir "$RAW_DIR" --revision_name main >> "$G1_LOG" 2>&1

  if [ -n "$(ls -A evaluation_data/full_eval/ewok_filtered 2>/dev/null || true)" ]; then
    echo "[GPU1] -> ewok_filtered" | tee -a "$G1_LOG"
    "$PY" -m evaluation_pipeline.sentence_zero_shot.run \
      --model_path_or_name "$HF_DIR" --backend causal --task ewok \
      --data_path "evaluation_data/full_eval/ewok_filtered" \
      --output_dir "$RAW_DIR" --save_predictions --revision_name main >> "$G1_LOG" 2>&1
  else
    echo "[GPU1] [ERROR] ewok_filtered directory is empty!" | tee -a "$G1_LOG"
    exit 1
  fi

  echo "[GPU1] DONE ($(date))" | tee -a "$G1_LOG"
) &
PID1=$!

echo "Spawned GPU0 PID=$PID0 and GPU1 PID=$PID1" | tee -a "$MAIN_LOG"
set +e
wait "$PID0"
RC0=$?
wait "$PID1"
RC1=$?
set -e

echo "=== WORKERS FINISHED RC0=$RC0 RC1=$RC1 ($(date)) ===" | tee -a "$MAIN_LOG"

"$PY" "$V2_EVAL_SCRIPTS/summarize_eval_v2.py" \
  --raw-dir "$RAW_DIR" \
  --model-stem "$MODEL_STEM" \
  --run-tag "$RUN_TAG" \
  --eval-t "${EVAL_T:-default}" \
  --mode zeroshot \
  --out-json "$SUMMARY_JSON" | tee -a "$MAIN_LOG"

if [ "$RC0" -ne 0 ] || [ "$RC1" -ne 0 ]; then
  echo "[ERROR] One or more zero-shot workers failed (RC0=$RC0, RC1=$RC1). Inspect $LOG_DIR." >&2
  exit 1
fi
