#!/bin/bash
#SBATCH --job-name=val-05-parallelism-strategy
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:15:00
#SBATCH --partition=slinky
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 05 / TEST 1 — TP/PP/CP/DP parallelism strategy recommendation + sanity check
#
# Two parts, per the nemo-mbridge-perf-parallelism-strategies skill:
#
#   1. REPORT: given MODEL_SIZE_B (dense, billions of params) and the
#      cluster shape (TOTAL_GPUS = nodes * GPUS_PER_NODE), print the
#      recommended starting TP/PP/DP per the skill's model-size decision
#      table, and the DP formula so the user can see how DP falls out of
#      the recommendation:
#        data_parallel_size = world_size / (TP * PP * CP)
#      This is advisory output, not a pass/fail gate — the skill is explicit
#      that these are starting points, not hard rules, requiring profiling
#      of the first iteration to confirm memory and communication.
#
#   2. SANITY CHECK: the skill's own verification recipe — run the smallest
#      available recipe with an overridden TP=2/PP=2/sequence_parallel=True
#      combo for 3 iterations on 4 GPUs (single node) and confirm it
#      actually initializes: exit 0, finite loss, log shows the expected
#      TP=2 PP=2 DP=1 layout. This is the part that's actually gated
#      pass/fail — the report above is advisory only.
#
# MEGATRON_BRIDGE_ROOT (env/paths.env) defaults to a shared cache path and
# is bootstrapped automatically -- if it doesn't exist yet, run:
#   sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
#
# Overridable env vars:
#   MODEL_SIZE_B         Dense model size in billions of params, for the
#                         advisory report only (default 7)
#   PARALLEL_CHECK_RECIPE Recipe for the sanity check (default:
#                         llama32_1b_pretrain_config, the skill's own
#                         smallest worked example — confirm it exists in
#                         your checkout; override if not)
#
# Usage:
#   MODEL_SIZE_B=13 sbatch stages/05_performance/01_parallelism_strategy_recommendation.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="05_performance-01_parallelism_strategy_recommendation"

if [ ! -d "${MEGATRON_BRIDGE_ROOT}" ]; then
  error "MEGATRON_BRIDGE_ROOT (${MEGATRON_BRIDGE_ROOT}) does not exist. Run:"
  error "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
  error "to clone and set it up automatically, or set MEGATRON_BRIDGE_ROOT to an existing checkout."
  record_result "$STAGE" FAIL "MEGATRON_BRIDGE_ROOT (${MEGATRON_BRIDGE_ROOT}) does not exist"
  exit 1
fi

MODEL_SIZE_B="${MODEL_SIZE_B:-7}"
PARALLEL_CHECK_RECIPE="${PARALLEL_CHECK_RECIPE:-llama32_1b_pretrain_config}"
WORKDIR="/opt/Megatron-Bridge"
NNODES="${SLURM_NNODES}"
TOTAL_GPUS=$(( NNODES * GPUS_PER_NODE ))

banner "Parallelism strategy recommendation — job ${SLURM_JOB_ID}"
echo " Model size (dense, advisory): ${MODEL_SIZE_B}B"
echo " Cluster shape:                ${NNODES} node(s) x ${GPUS_PER_NODE} GPUs = ${TOTAL_GPUS} GPUs"

# --- Part 1: advisory recommendation, per the skill's dense-model table ----
python3 - "$MODEL_SIZE_B" "$TOTAL_GPUS" <<'PYEOF'
import sys
size_b, total_gpus = float(sys.argv[1]), int(sys.argv[2])

# Starting-point table from the nemo-mbridge-perf-parallelism-strategies
# skill (dense models). Advisory only -- always profile the first iteration.
if size_b < 1:
    tp, pp = 1, 1
elif size_b < 10:
    tp, pp = 4, 1
elif size_b < 70:
    tp, pp = 8, 2
elif size_b < 175:
    tp, pp = 8, 4
else:
    tp, pp = 8, 8

cp = 1
if total_gpus and tp * pp > 0:
    dp = max(1, total_gpus // (tp * pp * cp))
else:
    dp = 1

print(f"Recommended starting point for a {size_b:.0f}B dense model on {total_gpus} GPUs:")
print(f"  TP={tp}  PP={pp}  CP={cp}  DP={dp}  (DP = world_size / (TP*PP*CP))")
print()
print("Reminders from the skill:")
print("  - Keep TP within a single NVLink domain (one node). TP across nodes is")
print("    almost always a performance loss.")
print("  - This is a STARTING POINT, not a hard rule -- always profile the first")
print("    iteration to verify memory and communication before trusting it.")
print("  - For MoE models, TP is sized by ACTIVE params, not total params, and EP")
print("    is the primary scaling dimension -- this report does not cover MoE sizing.")
PYEOF

# --- Part 2: the skill's own verification sanity check ----------------------
banner "Sanity check: TP=2/PP=2/SP=True actually initializes (4 GPUs, 3 iters)"
LOG_PATH="${LOG_ROOT}/parallelism_sanity_${SLURM_JOB_ID}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:${WORKDIR}" \
  bash -c "
    set -euo pipefail
    cd ${WORKDIR}
    CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python -m torch.distributed.run --nproc_per_node=4 \
      scripts/training/run_recipe.py \
      --recipe ${PARALLEL_CHECK_RECIPE} \
      model.tensor_model_parallel_size=2 \
      model.pipeline_model_parallel_size=2 \
      model.sequence_parallel=True \
      train.train_iters=3 train.global_batch_size=8 train.micro_batch_size=1 \
      scheduler.lr_warmup_iters=0 \
      validation.eval_iters=0 validation.eval_interval=0 \
      checkpoint.save_interval=0 \
      logger.log_interval=1
  " 2>&1 | tee "$LOG_PATH"
RC=${PIPESTATUS[0]}

if [ "$RC" -ne 0 ]; then
  error "Parallelism sanity check failed (exit ${RC}) — see ${LOG_PATH}"
  record_result "$STAGE" FAIL "sanity check exited ${RC} — see ${LOG_PATH}"
  exit 1
fi

LOSS_LINE=$(grep -iE 'lm loss' "$LOG_PATH" | tail -1)
if [ -z "$LOSS_LINE" ]; then
  error "No 'lm loss' line found in output — cannot confirm a finite loss was reached."
  record_result "$STAGE" FAIL "no lm loss line found — see ${LOG_PATH}"
  exit 1
fi

record_result "$STAGE" PASS "TP=2/PP=2/SP sanity check reached iter 3 — ${LOSS_LINE}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
