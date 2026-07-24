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
WARN_COUNT=0

CHECK_LOG="${LOG_ROOT}/check_deps_resiliency_${SLURM_JOB_ID:-manual}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -c '
    echo "CONTAINER_STARTED"
    command -v uv >/dev/null 2>&1 && echo "UV_OK" || echo "UV_MISSING"
    command -v ft_launcher >/dev/null 2>&1 && echo "FT_LAUNCHER_OK" || echo "FT_LAUNCHER_MISSING"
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
    ok "ft_launcher found inside ${MEGATRON_IMAGE}"
  else
    error "ft_launcher not found inside ${MEGATRON_IMAGE} — the simulated-fault resume step"
    error "requires it specifically (torchrun/torch.distributed.run silently disables fault"
    error "tolerance instead of erroring). Use a Megatron-Bridge image/version that ships it."
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
fi

# MEGATRON_BRIDGE_ROOT (env/paths.env) always has a value (default: a
# shared cache path); the question is whether it exists yet, i.e. whether
# 00_bootstrap_checkouts.slurm has been run. WARN, not FAIL -- fully
# auto-fixable and expected on a fresh setup.
banner "Framework checkout root"
if srun --overlap --ntasks=1 bash -lc "test -d '${MEGATRON_BRIDGE_ROOT}'" >/dev/null 2>&1; then
  ok "MEGATRON_BRIDGE_ROOT=${MEGATRON_BRIDGE_ROOT} exists"
else
  warn "MEGATRON_BRIDGE_ROOT=${MEGATRON_BRIDGE_ROOT} does not exist yet -- run:"
  warn "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
  warn "to clone and set it up automatically, or set MEGATRON_BRIDGE_ROOT to an existing checkout."
  WARN_COUNT=$((WARN_COUNT + 1))
fi

banner "Dependency check summary"
if [ "$FAIL_COUNT" -gt 0 ]; then
  record_result "$STAGE" FAIL "${FAIL_COUNT} dependency check(s) failed — see ${LOG_ROOT}"
  exit 1
fi

if [ "$WARN_COUNT" -gt 0 ]; then
  record_result "$STAGE" WARN "container/uv/ft_launcher OK; MEGATRON_BRIDGE_ROOT not yet bootstrapped"
else
  record_result "$STAGE" PASS "container starts with uv + ft_launcher, MEGATRON_BRIDGE_ROOT exists"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
