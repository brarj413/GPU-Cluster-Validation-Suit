#!/bin/bash
#SBATCH --job-name=val-05-check-deps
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
# STAGE 05 / TEST 0 — Container + framework checkout dependency check
#
# Runs FIRST in this stage. All three perf-tuning scripts run inside
# MEGATRON_IMAGE against MEGATRON_BRIDGE_ROOT; 02_tp_dp_comm_overlap.slurm
# additionally needs `pytest` (it runs Bridge's own unit test suite as the
# validation mechanism, per the nemo-mbridge-perf-tp-dp-comm-overlap skill).
#
# Usage:
#   SUITE_ROOT=/path/to/GPU-Cluster-Validation-Suit \
#   MEGATRON_BRIDGE_ROOT=/shared/Megatron-Bridge \
#     sbatch stages/05_performance/00_check_dependencies.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="05_performance-00_check_dependencies"
banner "Container + framework checkout dependency check — job ${SLURM_JOB_ID:-manual}"
echo " Image: ${MEGATRON_IMAGE}"

FAIL_COUNT=0
WARN_COUNT=0

CHECK_LOG="${LOG_ROOT}/check_deps_performance_${SLURM_JOB_ID:-manual}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -c '
    echo "CONTAINER_STARTED"
    command -v uv >/dev/null 2>&1 && echo "UV_OK" || echo "UV_MISSING"
    uv run python -m pytest --version >/dev/null 2>&1 && echo "PYTEST_OK" || echo "PYTEST_MISSING"
  ' 2>&1 | tee "$CHECK_LOG"

if ! grep -q "CONTAINER_STARTED" "$CHECK_LOG"; then
  error "Container image ${MEGATRON_IMAGE} did not start -- confirm the image name/tag"
  error "in env/containers.env is correct and pullable from this cluster. See ${CHECK_LOG}."
  FAIL_COUNT=$((FAIL_COUNT + 1))
else
  if grep -q "UV_OK" "$CHECK_LOG"; then
    ok "uv found inside ${MEGATRON_IMAGE}"
  else
    error "uv not found inside ${MEGATRON_IMAGE} — required by all three scripts in this stage."
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
  if grep -q "PYTEST_OK" "$CHECK_LOG"; then
    ok "pytest available inside ${MEGATRON_IMAGE}"
  else
    warn "pytest not available (or 'uv run python -m pytest' failed) inside ${MEGATRON_IMAGE} —"
    warn "02_tp_dp_comm_overlap.slurm needs it to run Bridge's comm-overlap unit test coverage."
    WARN_COUNT=$((WARN_COUNT + 1))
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
  record_result "$STAGE" WARN "container/uv OK; ${WARN_COUNT} item(s) need attention before this stage runs cleanly"
else
  record_result "$STAGE" PASS "container starts with uv + pytest, MEGATRON_BRIDGE_ROOT exists"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
