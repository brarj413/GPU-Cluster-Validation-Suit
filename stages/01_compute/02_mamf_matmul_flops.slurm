#!/bin/bash
#SBATCH --job-name=val-01-mamf-matmul-flops
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:40:00
#SBATCH --exclusive
#SBATCH --partition=slinky
#SBATCH --output=results/logs/%x-%A_%a.out
#SBATCH --error=results/logs/%x-%A_%a.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.
# NOTE: --array default (0-1 = 2 nodes) is a placeholder. Override to match
# your allocation, e.g.: sbatch --array=0-29 (30 nodes).

# =============================================================================
# STAGE 01 / TEST 2 — MAMF (Maximum Achievable Matmul FLOPS)
#
# One independent array task per node; each task tests all GPUS_PER_NODE
# GPUs on its node one at a time, BF16. Per-GPU logs so an outlier GPU is
# never averaged away — a single throttled/degraded GPU will show up here
# as a per-GPU TFLOPS figure well below its 7 siblings on the same node.
#
# Usage:
#   SUITE_ROOT=/path/to/NVIDIA-Validation-Suit sbatch --array=0-<N-1> \
#     stages/01_compute/02_mamf_matmul_flops.slurm
# =============================================================================

set -eo pipefail
set -x

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="01_compute-02_mamf_matmul_flops"
NODE="${SLURMD_NODENAME}"

if [ -n "${SHARED_VENV}" ]; then
  source "${SHARED_VENV}/bin/activate"
fi
check_memlock

RESULTS_DIR="${LOG_ROOT}/mamf/run-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
mkdir -p "${RESULTS_DIR}"

export WANDB_PROJECT="${WANDB_PROJECT}"
[ -z "${WANDB_API_KEY}" ] && export WANDB_DISABLED=true

banner "MAMF Matmul FLOPS (node ${NODE})"

FAIL_COUNT=0
for i in $(seq 0 $((GPUS_PER_NODE - 1))); do
  export WANDB_RUN_NAME="mamf-${NODE}-gpu${i}"
  echo "================ MAMF: ${NODE} GPU ${i} ================"
  # No --gres restriction here: the job already holds all GPUS_PER_NODE GPUs
  # via the top-level --gpus-per-node, and CUDA_VISIBLE_DEVICES=${i} below
  # selects among that full set. Adding a per-step --gres=gpu:1 on top of
  # that would let Slurm/pyxis choose which SINGLE physical GPU to expose to
  # the container -- not necessarily GPU ${i} -- so CUDA_VISIBLE_DEVICES=${i}
  # would then be selecting a device index that doesn't exist in the
  # container's already-narrowed view. That mismatch is exactly what caused
  # "CUDA is not available!" for the higher GPU indices in this loop.
  # --nodes=1 pins this step to the single node this array task owns, in
  # case the job was submitted with more nodes than the script's own
  # --array/--nodes=1 design expects (e.g. `sbatch -N 2 ...` overriding it).
  srun --overlap --ntasks=1 --nodes=1 --nodelist="${NODE}" \
    --container-image="${COMPUTE_PREFLIGHT_IMAGE}" \
    --container-name="${COMPUTE_PREFLIGHT_CONTAINER_NAME}" \
    --container-mounts="${CONTAINER_MOUNTS},${SUITE_ROOT}:${SUITE_ROOT}" \
    bash -c "CUDA_VISIBLE_DEVICES=${i} python3 '${SUITE_ROOT}/stages/01_compute/02_mamf_matmul_flops.py' \
      --gpu 0 --dtype bfloat16 --iterations 100 --warmup 50" \
    2>&1 | tee "${RESULTS_DIR}/mamf_${NODE}_gpu${i}.log" \
    || { echo "${NODE} GPU ${i}: FAILED"; FAIL_COUNT=$((FAIL_COUNT + 1)); }
done

if [ "$FAIL_COUNT" -gt 0 ]; then
  record_result "${STAGE}-${NODE}" FAIL "${FAIL_COUNT}/${GPUS_PER_NODE} GPU(s) failed on ${NODE} — see ${RESULTS_DIR}"
  exit 1
fi

record_result "${STAGE}-${NODE}" PASS "all ${GPUS_PER_NODE} GPUs completed on ${NODE} — see ${RESULTS_DIR}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
