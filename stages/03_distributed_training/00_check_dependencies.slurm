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
#   2. Each checkout and the exact entry files used by this stage exist.
#   3. AutoModel's release-specific entrypoint and recipe are configured.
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

if srun --overlap --ntasks=1 bash -lc 'command -v enroot' >/dev/null 2>&1; then
  ok "enroot found on the allocated node"
else
  error "enroot/Pyxis is missing; a Slurm administrator must install and configure it."
  FAIL_COUNT=$((FAIL_COUNT + 1))
fi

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
# always have a value (default: a shared cache path under CHECKOUTS_ROOT).
# Automatic bootstrap should have populated them before this checker; a
# missing checkout or entry file is therefore a hard failure.
banner "Framework checkout roots and entry files"
CHECKOUT_REQUIREMENTS=(
  "MEGATRON_LM_ROOT|${MEGATRON_LM_ROOT}|pretrain_gpt.py"
  "MEGATRON_BRIDGE_ROOT|${MEGATRON_BRIDGE_ROOT}|scripts/training/run_recipe.py"
  "AUTOMODEL_ROOT|${AUTOMODEL_ROOT}|pyproject.toml"
)
for requirement in "${CHECKOUT_REQUIREMENTS[@]}"; do
  IFS='|' read -r var val entry_file <<< "$requirement"
  if srun --overlap --ntasks=1 bash -lc "test -f '${val}/${entry_file}'" >/dev/null 2>&1; then
    ok "${var}=${val} contains ${entry_file}"
  else
    error "${var}=${val} is missing ${entry_file}; automatic bootstrap did not produce a usable checkout."
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
done

for var in AUTOMODEL_ENTRYPOINT AUTOMODEL_BASE_RECIPE; do
  val="${!var:-}"
  if [ -z "$val" ] || [ ! -f "${AUTOMODEL_ROOT}/${val}" ]; then
    error "${var} must name an existing file relative to AUTOMODEL_ROOT."
    error "AutoModel layouts differ by release, so the suite will not guess a training recipe."
    FAIL_COUNT=$((FAIL_COUNT + 1))
  else
    ok "${var}=${val}"
  fi
done

banner "Dependency check summary"
if [ "$FAIL_COUNT" -gt 0 ]; then
  record_result "$STAGE" FAIL "${FAIL_COUNT} dependency check(s) failed — see ${LOG_ROOT}"
  exit 1
fi

record_result "$STAGE" PASS "container/runtime and all framework entry files verified"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
