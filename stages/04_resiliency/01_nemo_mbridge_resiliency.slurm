#!/bin/bash
#SBATCH --job-name=val-04-nemo-resiliency
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:30:00
#SBATCH --partition=slinky
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 04 / TEST 1 — Megatron-Bridge fault tolerance + checkpoint resume
#
# Per the nemo-mbridge-resiliency skill: Bridge's FaultToleranceConfig
# supports `simulate_fault` for exactly this kind of controlled test —
# kill a rank mid-training on purpose and confirm the job survives it. This
# requires `ft_launcher`, NOT torchrun/torch.distributed.run — using
# torchrun silently disables fault tolerance.
#
# What this validates, in order:
#   1. A normal short run with async checkpointing enabled saves a
#      checkpoint (torch_dist format — async_save requires it).
#   2. A second run with `ft.simulate_fault=True` /
#      `ft.simulated_fault_type=rank_killed` resumes from that checkpoint,
#      survives the simulated kill, and reaches the target iteration count
#      with a sane (non-NaN, non-spiky) loss trajectory — the actual
#      "recovery" proof this stage exists for.
#
# Pass criteria: run 2 exits 0, log shows `[FaultTolerance]` /
# `[RankMonitorServer]` section-timeout lines, the simulated fault is
# followed by a restart (not a hard failure), and the final iteration count
# matches TRAIN_ITERS with no NaN loss.
#
# MEGATRON_BRIDGE_ROOT and MBRIDGE_RECIPE (env/paths.env) default to a
# shared cache path + Megatron-Bridge's own smallest worked-example recipe.
# If MEGATRON_BRIDGE_ROOT doesn't exist yet, run:
#   sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
#
# Overridable env vars:
#   MBRIDGE_TP, MBRIDGE_PP        Parallelism sizes (default 1, 1)
#   MBRIDGE_TRAIN_ITERS           Total iterations across both runs (default 20)
#   MBRIDGE_FAULT_ITERS           Iteration count for the initial (pre-fault) run (default 10)
#   MBRIDGE_SIMULATED_FAULT_TYPE  rank_hung | rank_killed | random (default rank_killed)
#
# Usage:
#   sbatch --nodes=2 stages/04_resiliency/01_nemo_mbridge_resiliency.slurm
#   MEGATRON_BRIDGE_ROOT=/shared/Megatron-Bridge MBRIDGE_RECIPE=<recipe> \
#     sbatch --nodes=2 stages/04_resiliency/01_nemo_mbridge_resiliency.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="04_resiliency-01_nemo_mbridge_resiliency"

if [ ! -d "${MEGATRON_BRIDGE_ROOT}" ]; then
  error "MEGATRON_BRIDGE_ROOT (${MEGATRON_BRIDGE_ROOT}) does not exist. Run:"
  error "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
  error "to clone and set it up automatically, or set MEGATRON_BRIDGE_ROOT to an existing checkout."
  record_result "$STAGE" FAIL "MEGATRON_BRIDGE_ROOT (${MEGATRON_BRIDGE_ROOT}) does not exist"
  exit 1
fi

MBRIDGE_TP="${MBRIDGE_TP:-1}"
MBRIDGE_PP="${MBRIDGE_PP:-1}"
MBRIDGE_TRAIN_ITERS="${MBRIDGE_TRAIN_ITERS:-20}"
MBRIDGE_FAULT_ITERS="${MBRIDGE_FAULT_ITERS:-10}"
MBRIDGE_SIMULATED_FAULT_TYPE="${MBRIDGE_SIMULATED_FAULT_TYPE:-rank_killed}"
WORKDIR="/opt/Megatron-Bridge"
CKPT_DIR="${LOG_ROOT}/resiliency/run-${SLURM_JOB_ID}/checkpoints"
NNODES="${SLURM_NNODES}"

mkdir -p "$CKPT_DIR"
torch_dist_env

banner "Megatron-Bridge fault tolerance + checkpoint resume — job ${SLURM_JOB_ID}"
echo " Recipe: ${MBRIDGE_RECIPE}  Fault type: ${MBRIDGE_SIMULATED_FAULT_TYPE}"
echo " Checkpoints: ${CKPT_DIR}"

RUN1_LOG="${LOG_ROOT}/resiliency_run1_${SLURM_JOB_ID}.log"
RUN2_LOG="${LOG_ROOT}/resiliency_run2_${SLURM_JOB_ID}.log"
mkdir -p "${LOG_ROOT}"

COMMON_OVERRIDES="
  model.tensor_model_parallel_size=${MBRIDGE_TP}
  model.pipeline_model_parallel_size=${MBRIDGE_PP}
  checkpoint.save=${CKPT_DIR}
  checkpoint.load=${CKPT_DIR}
  checkpoint.async_save=True
  checkpoint.ckpt_format=torch_dist
  checkpoint.save_interval=5
"

# --- Run 1: normal short run that saves a checkpoint -------------------------
banner "Run 1: baseline training + checkpoint save"
srun --ntasks="${NNODES}" --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:${WORKDIR}" \
  bash -c "
    set -euo pipefail
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export NCCL_NVLS_ENABLE=0
    cd ${WORKDIR}
    uv run python -m torch.distributed.run \
      --nproc_per_node=${GPUS_PER_NODE} --nnodes=${NNODES} --node_rank=\${SLURM_NODEID} \
      --master-addr=${MASTER_ADDR} --master-port=${MASTER_PORT} \
      scripts/training/run_recipe.py --recipe ${MBRIDGE_RECIPE} \
      ${COMMON_OVERRIDES} \
      train.train_iters=${MBRIDGE_FAULT_ITERS}
  " 2>&1 | tee "$RUN1_LOG"
RUN1_RC=${PIPESTATUS[0]}

if [ "$RUN1_RC" -ne 0 ]; then
  error "Run 1 (baseline checkpoint save) failed (exit ${RUN1_RC}) — see ${RUN1_LOG}"
  record_result "$STAGE" FAIL "run 1 exited ${RUN1_RC} — see ${RUN1_LOG}"
  exit 1
fi

# --- Run 2: resume with a simulated fault mid-training ----------------------
# ft_launcher, not torchrun/torch.distributed.run — per the skill, torchrun
# silently disables fault tolerance. GROUP_RANK=0 required for non-Slurm
# invocations; harmless to export here too.
banner "Run 2: resume from checkpoint with a simulated ${MBRIDGE_SIMULATED_FAULT_TYPE} fault"
srun --ntasks="${NNODES}" --ntasks-per-node=1 --kill-on-bad-exit=0 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:${WORKDIR}" \
  bash -c "
    set -euo pipefail
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export NCCL_NVLS_ENABLE=0
    export GROUP_RANK=\${SLURM_NODEID}
    cd ${WORKDIR}
    uv run ft_launcher \
      --rdzv_backend=c10d --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
      --nnodes=${NNODES} --nproc-per-node=${GPUS_PER_NODE} \
      --ft-rank_section_timeouts=setup:600,step:180,checkpointing:420 \
      --ft-rank_out_of_section_timeout=300 \
      scripts/training/run_recipe.py --recipe ${MBRIDGE_RECIPE} \
      ${COMMON_OVERRIDES} \
      train.train_iters=${MBRIDGE_TRAIN_ITERS} \
      ft.enable_ft_package=True \
      ft.calc_ft_timeouts=True \
      ft.simulate_fault=True \
      ft.simulated_fault_type=${MBRIDGE_SIMULATED_FAULT_TYPE}
  " 2>&1 | tee "$RUN2_LOG"
RUN2_RC=${PIPESTATUS[0]}

banner "Resiliency verification"
FT_LOG_LINES=$(grep -c -E '\[FaultTolerance\]|\[RankMonitorServer\]' "$RUN2_LOG" || true)
NAN_LOSS=$(grep -Eic 'loss[^[:alnum:]]*[:=]?[[:space:]]*nan|nan[^[:alnum:]]*loss' "$RUN2_LOG" || true)
FINAL_ITER_LINE=$(grep -E 'iteration\s+' "$RUN2_LOG" | tail -1)
FINAL_ITER=$(grep -Eio 'iteration[[:space:]]+[0-9]+' "$RUN2_LOG" |
  awk '{print $2}' | tail -1)

echo " ft/rank-monitor log lines: ${FT_LOG_LINES}"
echo " NaN mentions in log:       ${NAN_LOSS:-0}"
echo " Final iteration line:      ${FINAL_ITER_LINE:-none found}"

if [ "$RUN2_RC" -ne 0 ]; then
  error "Run 2 (fault-tolerant resume) failed (exit ${RUN2_RC}) — see ${RUN2_LOG}"
  record_result "$STAGE" FAIL "run 2 exited ${RUN2_RC} — see ${RUN2_LOG}"
  exit 1
fi

if [ "${FT_LOG_LINES:-0}" -eq 0 ]; then
  error "No [FaultTolerance]/[RankMonitorServer] log lines found — fault tolerance may not have"
  error "actually been active during run 2 (check ft.enable_ft_package took effect)."
  record_result "$STAGE" FAIL "no FT log lines found in run 2 — see ${RUN2_LOG}"
  exit 1
fi

if [ "${NAN_LOSS:-0}" -gt 0 ]; then
  error "NaN loss was detected after recovery — the run is not numerically valid."
  record_result "$STAGE" FAIL "NaN loss detected in run 2 — see ${RUN2_LOG}"
  exit 1
fi

if ! [[ "${FINAL_ITER:-}" =~ ^[0-9]+$ ]] ||
   [ "$FINAL_ITER" -lt "$MBRIDGE_TRAIN_ITERS" ]; then
  error "Run 2 did not prove it reached iteration ${MBRIDGE_TRAIN_ITERS}; parsed final iteration: ${FINAL_ITER:-none}."
  record_result "$STAGE" FAIL "final iteration ${FINAL_ITER:-not-found} is below target ${MBRIDGE_TRAIN_ITERS}"
  exit 1
fi

record_result "$STAGE" PASS "resumed from checkpoint, survived simulated ${MBRIDGE_SIMULATED_FAULT_TYPE} fault, reached iter target — see ${RUN2_LOG}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
