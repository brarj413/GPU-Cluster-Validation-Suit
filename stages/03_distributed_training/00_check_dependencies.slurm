#!/bin/bash
#SBATCH --job-name=val-03-check-deps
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
# STAGE 03 / TEST 0 — Container + framework checkout dependency check
#
# Runs FIRST in this stage. Every training script here runs inside
# MEGATRON_IMAGE and drives `uv run`/`uv sync` against a framework checkout
# on shared storage (MEGATRON_LM_ROOT, MEGATRON_BRIDGE_ROOT, AUTOMODEL_ROOT).
# Checks:
#   1. MEGATRON_IMAGE actually pulls and starts, and `uv` is callable inside it.
#   2. For each of the three checkout roots that IS set, the directory
#      actually exists on shared storage (a typo'd path is a common, easy
#      mistake that otherwise surfaces as a confusing `cd: no such file`
#      deep inside a training smoke test).
#   3. Roots that are NOT set are reported as a WARN, not a FAIL -- each
#      individual test script already enforces its own required env vars
#      with a clear error; this is advance notice, not a duplicate gate.
#
# Usage:
#   SUITE_ROOT=/path/to/GPU-Cluster-Validation-Suit \
#   MEGATRON_LM_ROOT=/shared/Megatron-LM \
#   MEGATRON_BRIDGE_ROOT=/shared/Megatron-Bridge \
#   AUTOMODEL_ROOT=/shared/Automodel \
#     sbatch stages/03_distributed_training/00_check_dependencies.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="03_distributed_training-00_check_dependencies"
banner "Container + framework checkout dependency check — job ${SLURM_JOB_ID:-manual}"
echo " Image: ${MEGATRON_IMAGE}"

FAIL_COUNT=0
WARN_COUNT=0

# --- Container + uv ----------------------------------------------------------
CHECK_LOG="${LOG_ROOT}/check_deps_training_${SLURM_JOB_ID:-manual}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -c '
    echo "CONTAINER_STARTED"
    command -v uv >/dev/null 2>&1 && echo "UV_OK" || echo "UV_MISSING"
  ' 2>&1 | tee "$CHECK_LOG"

if ! grep -q "CONTAINER_STARTED" "$CHECK_LOG"; then
  error "Container image ${MEGATRON_IMAGE} did not start -- confirm the image name/tag"
  error "in env/containers.env is correct and pullable from this cluster. See ${CHECK_LOG}."
  FAIL_COUNT=$((FAIL_COUNT + 1))
elif grep -q "UV_OK" "$CHECK_LOG"; then
  ok "uv found inside ${MEGATRON_IMAGE}"
else
  error "uv not found inside ${MEGATRON_IMAGE} -- every script in this stage runs 'uv run'/'uv sync';"
  error "use an image that ships uv, or install it into a custom image derived from this one."
  FAIL_COUNT=$((FAIL_COUNT + 1))
fi

# --- Framework checkout roots -------------------------------------------------
# MEGATRON_LM_ROOT / MEGATRON_BRIDGE_ROOT / AUTOMODEL_ROOT (env/paths.env)
# always have a value (default: a shared cache path under CHECKOUTS_ROOT) --
# the question is whether that path actually exists yet, i.e. whether
# 00_bootstrap_checkouts.slurm has been run. Not having bootstrapped yet is
# expected on a fresh setup and fully auto-fixable, so it's a WARN here, not
# a FAIL -- the individual test scripts are the real gate and FAIL clearly
# if you try to run them before bootstrapping.
banner "Framework checkout roots"
for var in MEGATRON_LM_ROOT MEGATRON_BRIDGE_ROOT AUTOMODEL_ROOT; do
  val="${!var}"
  if srun --overlap --ntasks=1 bash -lc "test -d '${val}'" >/dev/null 2>&1; then
    ok "${var}=${val} exists"
  else
    warn "${var}=${val} does not exist yet -- run:"
    warn "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
    warn "to clone and set it up automatically, or set ${var} to an existing checkout."
    WARN_COUNT=$((WARN_COUNT + 1))
  fi
done

banner "Dependency check summary"
if [ "$FAIL_COUNT" -gt 0 ]; then
  record_result "$STAGE" FAIL "${FAIL_COUNT} dependency check(s) failed — see ${LOG_ROOT}"
  exit 1
fi

if [ "$WARN_COUNT" -gt 0 ]; then
  record_result "$STAGE" WARN "container/uv OK; ${WARN_COUNT} checkout root(s) not yet bootstrapped"
else
  record_result "$STAGE" PASS "container starts with uv, all configured checkout roots exist"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
