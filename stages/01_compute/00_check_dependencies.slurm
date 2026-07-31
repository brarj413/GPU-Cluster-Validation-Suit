#!/bin/bash
#SBATCH --job-name=val-01-check-deps
#SBATCH --partition=slinky
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 01 / TEST 0 — Container runtime + image dependency check
#
# Runs FIRST in this stage. Every other script in stage 01 runs entirely
# inside COMPUTE_PREFLIGHT_IMAGE (python3, torch, nvidia-smi all come from
# the container, not the host) -- so the meaningful dependency check here is
# not "is a host binary installed", it's "can this node actually pull and
# run that container, and does the image provide what the tests need".
#
# Checks, in order:
#   1. `enroot` is present on the host (the container runtime pyxis drives).
#      Missing enroot means every --container-image srun step in this suite
#      will fail immediately, on every stage, not just this one.
#   2. The container image actually starts and runs a command.
#   3. python3, NumPy, CUDA-enabled PyTorch/NCCL, and nvidia-smi work inside it.
#
# Usage:
#   SUITE_ROOT=/path/to/GPU-Cluster-Validation-Suit sbatch \
#     stages/01_compute/00_check_dependencies.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="01_compute-00_check_dependencies"
banner "Container runtime + image dependency check — job ${SLURM_JOB_ID:-manual}"
echo " Image: ${COMPUTE_PREFLIGHT_IMAGE}"

FAIL_COUNT=0

# --- 1. Host container runtime -----------------------------------------------
if srun --overlap --ntasks=1 bash -lc 'command -v enroot' >/dev/null 2>&1; then
  ok "enroot found on the allocated node(s)"
else
  error "enroot not found -- install enroot (+ the pyxis Slurm SPANK plugin);"
  error "every --container-image srun step in this ENTIRE suite depends on it,"
  error "not just stage 01."
  FAIL_COUNT=$((FAIL_COUNT + 1))
fi

# --- 2 & 3. Container starts + provides python3/torch/nvidia-smi -----------
CHECK_LOG="${LOG_ROOT}/check_deps_compute_${SLURM_JOB_ID:-manual}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${COMPUTE_PREFLIGHT_IMAGE}" \
  --container-name="${COMPUTE_PREFLIGHT_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -c '
    echo "CONTAINER_STARTED"
    command -v python3 >/dev/null 2>&1 && echo "PYTHON3_OK" || echo "PYTHON3_MISSING"
    python3 -c "import numpy; print(\"NUMPY_OK\", numpy.__version__)" 2>/dev/null || echo "NUMPY_MISSING"
    python3 -c "import torch; assert torch.cuda.is_available(); assert torch.distributed.is_nccl_available(); print(\"TORCH_CUDA_NCCL_OK\", torch.__version__)" 2>/dev/null || echo "TORCH_CUDA_NCCL_MISSING"
    command -v nvidia-smi >/dev/null 2>&1 && echo "NVIDIA_SMI_OK" || echo "NVIDIA_SMI_MISSING"
  ' 2>&1 | tee "$CHECK_LOG"

if ! grep -q "CONTAINER_STARTED" "$CHECK_LOG"; then
  error "Container image ${COMPUTE_PREFLIGHT_IMAGE} did not start -- confirm the image name/tag"
  error "in env/containers.env is correct and pullable from this cluster. See ${CHECK_LOG}."
  FAIL_COUNT=$((FAIL_COUNT + 1))
else
  for marker in PYTHON3_OK NUMPY_OK TORCH_CUDA_NCCL_OK NVIDIA_SMI_OK; do
    if grep -q "$marker" "$CHECK_LOG"; then
      ok "$marker"
    else
      error "${marker%_OK} missing/failed inside ${COMPUTE_PREFLIGHT_IMAGE} — see ${CHECK_LOG}"
      FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
  done
fi

banner "Dependency check summary"
if [ "$FAIL_COUNT" -gt 0 ]; then
  record_result "$STAGE" FAIL "${FAIL_COUNT} dependency check(s) failed — see ${CHECK_LOG}"
  exit 1
fi

record_result "$STAGE" PASS "container runtime present; image has python3, NumPy, CUDA-enabled PyTorch/NCCL, and nvidia-smi"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
