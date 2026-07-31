#!/bin/bash
#SBATCH --job-name=val-04-check-deps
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
# STAGE 04 / TEST 0 — Container + fault-tolerance dependency check
#
# Runs FIRST in this stage. 01_nemo_mbridge_resiliency.slurm needs, inside
# MEGATRON_IMAGE: `uv` (to run the baseline checkpoint-save training step)
# AND `ft_launcher` specifically for the simulated-fault resume step --
# per the nemo-mbridge-resiliency skill, using plain torchrun instead
# silently disables fault tolerance rather than erroring, so a missing/
# wrong launcher would not be caught by that script itself. Also confirms
# MEGATRON_BRIDGE_ROOT exists if set.
#
# Usage:
#   SUITE_ROOT=/path/to/GPU-Cluster-Validation-Suit \
#   MEGATRON_BRIDGE_ROOT=/shared/Megatron-Bridge \
#     sbatch stages/04_resiliency/00_check_dependencies.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="04_resiliency-00_check_dependencies"
banner "Container + fault-tolerance dependency check — job ${SLURM_JOB_ID:-manual}"
echo " Image: ${MEGATRON_IMAGE}"

FAIL_COUNT=0
if [ ! -f "${MEGATRON_BRIDGE_ROOT}/scripts/training/run_recipe.py" ]; then
  error "MEGATRON_BRIDGE_ROOT=${MEGATRON_BRIDGE_ROOT} is not a usable checkout after automatic bootstrap."
  FAIL_COUNT=$((FAIL_COUNT + 1))
fi

CHECK_LOG="${LOG_ROOT}/check_deps_resiliency_${SLURM_JOB_ID:-manual}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:/opt/Megatron-Bridge" \
  bash -c '
    echo "CONTAINER_STARTED"
    command -v uv >/dev/null 2>&1 && echo "UV_OK" || echo "UV_MISSING"
    cd /opt/Megatron-Bridge 2>/dev/null || exit 0
    uv run ft_launcher --help >/dev/null 2>&1 && echo "FT_LAUNCHER_OK" || echo "FT_LAUNCHER_MISSING"
  ' 2>&1 | tee "$CHECK_LOG"

if ! grep -q "CONTAINER_STARTED" "$CHECK_LOG"; then
  error "Container image ${MEGATRON_IMAGE} did not start -- confirm the image name/tag"
  error "in env/containers.env is correct and pullable from this cluster. See ${CHECK_LOG}."
  FAIL_COUNT=$((FAIL_COUNT + 1))
else
  if grep -q "UV_OK" "$CHECK_LOG"; then
    ok "uv found inside ${MEGATRON_IMAGE}"
  else
    error "uv not found inside ${MEGATRON_IMAGE} — required for the baseline training/checkpoint step."
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
  if grep -q "FT_LAUNCHER_OK" "$CHECK_LOG"; then
    ok "ft_launcher is available through the synced Megatron-Bridge environment"
  else
    error "ft_launcher not found inside ${MEGATRON_IMAGE} — the simulated-fault resume step"
    error "requires it specifically (torchrun/torch.distributed.run silently disables fault"
    error "tolerance instead of erroring). Use a Megatron-Bridge image/version that ships it."
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
fi

# MEGATRON_BRIDGE_ROOT should have been populated by automatic bootstrap.
banner "Framework checkout root"
if srun --overlap --ntasks=1 bash -lc "test -f '${MEGATRON_BRIDGE_ROOT}/scripts/training/run_recipe.py'" >/dev/null 2>&1; then
  ok "MEGATRON_BRIDGE_ROOT=${MEGATRON_BRIDGE_ROOT} exists"
else
  error "MEGATRON_BRIDGE_ROOT=${MEGATRON_BRIDGE_ROOT} is missing required training files."
  FAIL_COUNT=$((FAIL_COUNT + 1))
fi

banner "Dependency check summary"
if [ "$FAIL_COUNT" -gt 0 ]; then
  record_result "$STAGE" FAIL "${FAIL_COUNT} dependency check(s) failed — see ${LOG_ROOT}"
  exit 1
fi

record_result "$STAGE" PASS "container starts with uv + ft_launcher, MEGATRON_BRIDGE_ROOT exists"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
