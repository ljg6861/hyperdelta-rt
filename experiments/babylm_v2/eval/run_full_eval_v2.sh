#!/usr/bin/env bash
# Strictly Isolated BabyLM 2026 Strict-Small Full Official Eval + Collate + Compliance Runner (v2)
#
# Usage:
#   bash ~/lrt/babylm_v2/eval/run_full_eval_v2.sh <hf_export_dir> <run_tag> [eval_T] [--skip-zeroshot] [--dry-run] [--force]
#
# HARD ISOLATION GUARANTEES:
#   - Writes ALL outputs strictly under ~/lrt/babylm_v2/eval_results/<run_tag>/
#     (raw/ for predictions/results, models/ for finetuned checkpoints, logs/ for logs)
#   - NEVER touches ~/lrt/babylm/babylm-eval/strict/results/ or models/
#   - Refuses to launch if GPUs are busy (> 1000 MiB VRAM used, e.g. Run #1 active) unless --force
#
# Accelerated 2x RTX 3090 Schedule (with LRT_NO_GRAD_CKPT=1 + LRT_EVAL_DP=1):
#   Phase 1 (~8 min):  All 6 zero-shot tasks + Reading in parallel across GPU 0 & GPU 1
#   Phase 2A (~35 min): GPU 0 = rte + wsc + mrpc + qqp + mnli (LRT_NO_GRAD_CKPT=1)
#                       GPU 1 = boolq                         (LRT_NO_GRAD_CKPT=1)
#   Phase 2B (~45 min): GPU 0+1 = multirc via LRT_NO_GRAD_CKPT=1 LRT_EVAL_DP=1 (DataParallel!)
#   Phase 3 (~1 min):  Official collate_preds.py + verify_compliance.py (check_validity + 7-task NLP Avg)

set -euo pipefail

DRY_RUN=0
FORCE=0
SKIP_ZEROSHOT=0
POSITIONAL=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    --skip-zeroshot) SKIP_ZEROSHOT=1 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) POSITIONAL+=("$arg") ;;
  esac
done

if [ "${#POSITIONAL[@]}" -lt 2 ]; then
  echo "Usage: $0 <hf_export_dir> <run_tag> [eval_T] [--skip-zeroshot] [--dry-run] [--force]" >&2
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
MODELS_DIR="$OUT_ROOT/models"
LOG_DIR="$OUT_ROOT/logs"
SUMMARY_JSON="$OUT_ROOT/full_eval_summary.json"
AUDIT_JSON="$OUT_ROOT/compliance_submission_report.json"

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
export LRT_NO_GRAD_CKPT=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$EVAL_ROOT:${PYTHONPATH:-}"
if [ -n "$EVAL_T" ]; then
  export LRT_EVAL_T="$EVAL_T"
fi

echo "=== [BabyLM v2 Full 7-Task + Reading + Collate + Compliance Eval] ==="
echo "  HF_DIR        : $HF_DIR (stem=$MODEL_STEM)"
echo "  RUN_TAG       : $RUN_TAG"
echo "  EVAL_T        : ${EVAL_T:-<config default>}"
echo "  LRT_EVAL_K    : ${LRT_EVAL_K:-<config default>}"
echo "  LRT_GLUE_K    : ${LRT_GLUE_EVAL_K:-<inherit LRT_EVAL_K>}"
echo "  OUT_ROOT      : $OUT_ROOT"
echo "  RAW_DIR       : $RAW_DIR"
echo "  MODELS_DIR    : $MODELS_DIR"
echo "  SKIP_ZEROSHOT : $SKIP_ZEROSHOT"
echo "  DRY_RUN       : $DRY_RUN"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[DRY-RUN] Checking GPU status (informational only):"
  check_gpus_free || echo "[DRY-RUN] Confirmed GPU busy guard active."
  echo "[DRY-RUN] Phase 1: run_fast_zeroshot_v2.sh \"$HF_DIR\" \"$RUN_TAG\" \"$EVAL_T\" (unless --skip-zeroshot)"
  echo "[DRY-RUN] Phase 2A (2-GPU parallel, LRT_NO_GRAD_CKPT=1):"
  echo "            GPU 0: rte (10ep), wsc (30ep), mrpc (10ep, f1), qqp (10ep, f1), mnli (10ep, 3-class)"
  echo "            GPU 1: boolq (10ep, bs=16)"
  echo "[DRY-RUN] Phase 2B (2-GPU native DDP via torch.distributed.run --nproc_per_node=2, global_bs=16):"
  echo "            GPU 0+1: multirc (10ep, bs=16 -> 8/GPU)"
  echo "[DRY-RUN] Phase 3: official collate_preds.py --results_dir \"$RAW_DIR\" --track strict-small"
  echo "            + verify_compliance.py --submission-json \"$RAW_DIR/$MODEL_STEM/all_full_preds_and_fast_scores_causal.json\" --eval-results-dir \"$RAW_DIR\" --model-stem \"$MODEL_STEM\" --require-all-7-nlp"
  echo "[DRY-RUN] Verified cleanly. Zero GPU jobs launched and zero files modified."
  exit 0
fi

check_gpus_free

mkdir -p "$RAW_DIR" "$MODELS_DIR" "$LOG_DIR"
MAIN_LOG="$LOG_DIR/full_eval_master.log"
echo "=== START FULL EVAL V2 [$RUN_TAG] ($(date)) ===" | tee "$MAIN_LOG"

# ---------------------------------------------------------------------------
# Phase 1: All 6 Zero-Shot Tasks + Reading (2-GPU parallel)
# ---------------------------------------------------------------------------
if [ "$SKIP_ZEROSHOT" -eq 0 ]; then
  echo "[PHASE 1] Running 6 Zero-Shot Tasks + Reading..." | tee -a "$MAIN_LOG"
  ZS_ARGS=("$HF_DIR" "$RUN_TAG")
  if [ -n "$EVAL_T" ]; then
    ZS_ARGS+=("$EVAL_T")
  fi
  if [ "$FORCE" -eq 1 ]; then
    ZS_ARGS+=("--force")
  fi
  bash "$V2_EVAL_SCRIPTS/run_fast_zeroshot_v2.sh" "${ZS_ARGS[@]}" 2>&1 | tee -a "$MAIN_LOG"
else
  echo "[PHASE 1] Skipped zero-shot (--skip-zeroshot)" | tee -a "$MAIN_LOG"
fi

cd "$EVAL_ROOT"

run_glue_task() {
  local task="$1"
  local num_labels="$2"
  local bsz="$3"
  local epochs="$4"
  local valid_metric="$5"
  local metrics_str="$6"
  local log_file="$7"

  echo "  -> GLUE $task (labels=$num_labels bsz=$bsz ep=$epochs metric=$valid_metric eval_K=${LRT_GLUE_EVAL_K:-${LRT_EVAL_K:-default}}) [$(date)]" | tee -a "$log_file"
  # shellcheck disable=SC2086
  if [ -n "${LRT_GLUE_EVAL_K:-}" ]; then
    export LRT_EVAL_K="$LRT_GLUE_EVAL_K"
  fi
  "$PY" -m evaluation_pipeline.finetune.run \
    --model_name_or_path "$HF_DIR" \
    --train_data "evaluation_data/full_eval/glue_filtered/${task}.train.jsonl" \
    --valid_data "evaluation_data/full_eval/glue_filtered/${task}.valid.jsonl" \
    --predict_data "evaluation_data/full_eval/glue_filtered/${task}.valid.jsonl" \
    --task "$task" \
    --num_labels "$num_labels" \
    --batch_size "$bsz" \
    --learning_rate 3e-5 \
    --num_epochs "$epochs" \
    --sequence_length 512 \
    --results_dir "$RAW_DIR" \
    --save \
    --save_dir "$MODELS_DIR" \
    --metrics $metrics_str \
    --metric_for_valid "$valid_metric" \
    --seed 42 \
    --verbose \
    --padding_side left \
    --take_final >> "$log_file" 2>&1
}

# ---------------------------------------------------------------------------
# Phase 2A: 6 (Super)GLUE Tasks across 2 GPUs in Parallel (LRT_NO_GRAD_CKPT=1)
# ---------------------------------------------------------------------------
echo "[PHASE 2A] Starting (Super)GLUE 2-GPU parallel fine-tuning (LRT_NO_GRAD_CKPT=1)..." | tee -a "$MAIN_LOG"
G0_GLUE_LOG="$LOG_DIR/gpu0_glue_fast5.log"
G1_GLUE_LOG="$LOG_DIR/gpu1_glue_boolq.log"

(
  export CUDA_VISIBLE_DEVICES=0
  export LRT_EVAL_DP=0
  export LRT_NO_GRAD_CKPT=1
  echo "[GPU0] Starting RTE, WSC, MRPC, QQP, MNLI ($(date))" | tee "$G0_GLUE_LOG"
  run_glue_task rte  2 32 10 accuracy "accuracy f1 mcc" "$G0_GLUE_LOG"
  run_glue_task wsc  2 32 30 accuracy "accuracy f1 mcc" "$G0_GLUE_LOG"
  run_glue_task mrpc 2 32 10 f1       "accuracy f1 mcc" "$G0_GLUE_LOG"
  run_glue_task qqp  2 32 10 f1       "accuracy f1 mcc" "$G0_GLUE_LOG"
  run_glue_task mnli 3 32 10 accuracy "accuracy"        "$G0_GLUE_LOG"
  echo "[GPU0] DONE ($(date))" | tee -a "$G0_GLUE_LOG"
) &
PID_G0=$!

(
  export CUDA_VISIBLE_DEVICES=1
  export LRT_EVAL_DP=0
  export LRT_NO_GRAD_CKPT=1
  echo "[GPU1] Starting BoolQ ($(date))" | tee "$G1_GLUE_LOG"
  run_glue_task boolq 2 16 10 accuracy "accuracy f1 mcc" "$G1_GLUE_LOG"
  echo "[GPU1] DONE ($(date))" | tee -a "$G1_GLUE_LOG"
) &
PID_G1=$!

set +e
wait "$PID_G0"
RC_G0=$?
wait "$PID_G1"
RC_G1=$?
set -e
echo "[PHASE 2A] Finished RC_G0=$RC_G0 RC_G1=$RC_G1 ($(date))" | tee -a "$MAIN_LOG"
if [ "$RC_G0" -ne 0 ] || [ "$RC_G1" -ne 0 ]; then
  echo "[ERROR] Phase 2A GLUE worker failed (RC_G0=$RC_G0, RC_G1=$RC_G1). Check $LOG_DIR." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Phase 2B: MultiRC on BOTH GPUs via native 2x DDP (torchrun --nproc_per_node=2, exact global_bs=16)
# ---------------------------------------------------------------------------
echo "[PHASE 2B] Starting MultiRC on 2x RTX 3090 via native torchrun DDP (global_bs=16)..." | tee -a "$MAIN_LOG"
DP_LOG="$LOG_DIR/gpu01_glue_multirc_ddp.log"
(
  export CUDA_VISIBLE_DEVICES=0,1
  export LRT_NO_GRAD_CKPT=1
  export LRT_TRITON_SCAN=1
  export LRT_EVAL_NUM_WORKERS=4
  if [ -n "${LRT_GLUE_EVAL_K:-}" ]; then
    export LRT_EVAL_K="$LRT_GLUE_EVAL_K"
  fi
  echo "[GPU0+1 2x DDP] Starting MultiRC (eval_K=${LRT_EVAL_K:-default}) ($(date))" | tee "$DP_LOG"
  "$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29611 -m evaluation_pipeline.finetune.run \
    --model_name_or_path "$HF_DIR" \
    --train_data "evaluation_data/full_eval/glue_filtered/multirc.train.jsonl" \
    --valid_data "evaluation_data/full_eval/glue_filtered/multirc.valid.jsonl" \
    --predict_data "evaluation_data/full_eval/glue_filtered/multirc.valid.jsonl" \
    --task multirc \
    --num_labels 2 \
    --batch_size 16 \
    --learning_rate 3e-5 \
    --num_epochs 10 \
    --sequence_length 512 \
    --results_dir "$RAW_DIR" \
    --save \
    --save_dir "$MODELS_DIR" \
    --metrics accuracy f1 mcc \
    --metric_for_valid accuracy \
    --seed 42 \
    --verbose \
    --padding_side left \
    --take_final >> "$DP_LOG" 2>&1
  echo "[GPU0+1 2x DDP] DONE ($(date))" | tee -a "$DP_LOG"
)
echo "[PHASE 2B] MultiRC complete ($(date))" | tee -a "$MAIN_LOG"

# ---------------------------------------------------------------------------
# Phase 3: Official collate_preds + check_validity + 7-Task NLP Average Audit
# ---------------------------------------------------------------------------
echo "[PHASE 3] Running official collate_preds.py (isolated --results_dir)..." | tee -a "$MAIN_LOG"
"$PY" -m evaluation_pipeline.collate_preds \
  --model_path_or_name="$HF_DIR" \
  --backend=causal \
  --track=strict-small \
  --results_dir="$RAW_DIR" 2>&1 | tee -a "$MAIN_LOG"

SUBMISSION_JSON="$RAW_DIR/$MODEL_STEM/all_full_preds_and_fast_scores_causal.json"

echo "[PHASE 3] Running summarize_eval_v2.py & verify_compliance.py..." | tee -a "$MAIN_LOG"
"$PY" "$V2_EVAL_SCRIPTS/summarize_eval_v2.py" \
  --raw-dir "$RAW_DIR" \
  --model-stem "$MODEL_STEM" \
  --run-tag "$RUN_TAG" \
  --eval-t "${EVAL_T:-default}" \
  --mode full \
  --out-json "$SUMMARY_JSON" | tee -a "$MAIN_LOG"

"$PY" "$V2_EVAL_SCRIPTS/verify_compliance.py" \
  --submission-json "$SUBMISSION_JSON" \
  --eval-results-dir "$RAW_DIR" \
  --model-stem "$MODEL_STEM" \
  --require-all-7-nlp \
  --report-json "$AUDIT_JSON" | tee -a "$MAIN_LOG"

echo "=== FULL EVAL V2 COMPLETE [$RUN_TAG] ($(date)) ===" | tee -a "$MAIN_LOG"
echo "  Collated Submission JSON : $SUBMISSION_JSON"
echo "  Summary JSON             : $SUMMARY_JSON"
echo "  Compliance Report JSON   : $AUDIT_JSON"
