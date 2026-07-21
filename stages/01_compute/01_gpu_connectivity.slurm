#!/bin/bash
#SBATCH --job-name=val-01-gpu-connectivity
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:15:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 01 / TEST 1 — GPU connectivity / NCCL init sanity check
#
# Spans the WHOLE allocation in one NCCL world (not one job per node) so
# this actually exercises inter-node NCCL over IB, not just intra-node
# NVLink — the point of this stage is to prove the fleet can talk to itself
# before any real training is attempted on it.
#
# Usage:
#   SUITE_ROOT=/path/to/NVIDIA-Validation-Suit sbatch --nodes=<N> \
#     stages/01_compute/01_gpu_connectivity.slurm
# =============================================================================

set -eo pipefail
set -x

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="01_compute-01_gpu_connectivity"
NNODES="${SLURM_NNODES}"
TOTAL_GPUS=$((NNODES * GPUS_PER_NODE))
export GPUS_PER_NODE

if [ -n "${SHARED_VENV}" ]; then
  source "${SHARED_VENV}/bin/activate"
fi

torch_dist_env
check_memlock

export WANDB_RUN_NAME="${WANDB_RUN_NAME:-gpu-connectivity-${NNODES}node-${TOTAL_GPUS}gpu}"
[ -z "${WANDB_API_KEY}" ] && export WANDB_DISABLED=true

banner "GPU Connectivity (${NNODES} node / ${TOTAL_GPUS} GPUs) — job ${SLURM_JOB_ID}"

LAUNCHER="python3 -u -m torch.distributed.run \
    --nproc_per_node ${GPUS_PER_NODE} \
    --nnodes ${NNODES} \
    --rdzv_endpoint ${MASTER_ADDR}:${MASTER_PORT} \
    --rdzv_backend c10d \
    --max_restarts 0"

PROGRAM="${SUITE_ROOT}/stages/01_compute/01_gpu_connectivity.py"
LOG_PATH="${LOG_ROOT}/gpu_connectivity_${SLURM_JOB_ID}.log"

srun --wait=60 --kill-on-bad-exit=1 --jobid "$SLURM_JOB_ID" \
  --container-image="${COMPUTE_PREFLIGHT_IMAGE}" \
  --container-name="${COMPUTE_PREFLIGHT_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${SUITE_ROOT}:${SUITE_ROOT}" \
  bash -c "$LAUNCHER $PROGRAM" 2>&1 | tee "$LOG_PATH"
RC=${PIPESTATUS[0]}

if [ "$RC" -ne 0 ]; then
  record_result "$STAGE" FAIL "torchrun exited ${RC} — see ${LOG_PATH}"
  exit "$RC"
fi

record_result "$STAGE" PASS "${TOTAL_GPUS} GPUs across ${NNODES} nodes, all-reduce OK"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
