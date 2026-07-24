#!/bin/bash
#SBATCH --job-name=val-03-mcore-testing
#SBATCH --partition=slinky
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:45:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 03 / TEST 2 — Megatron-Core unit test suite
#
# Per the mcore-testing skill: unit tests initialize a torch.distributed
# group, so every invocation goes through `torch.distributed.run` on a
# single node (1 node x 8 GPUs — multi-node functional tests are a separate,
# heavier CI concept this suite does not attempt to reproduce). This
# validates the Megatron-Core SOFTWARE INSTALL itself — module imports,
# kernel correctness, parallelism primitives — complementing test 1's
# end-to-end training smoke test.
#
# Flaky tests are excluded via `-m "not flaky and not flaky_in_dev"` per the
# skill's marker convention, matching local development practice (not full
# CI parity, which uses tests/unit_tests/run_ci_test.sh).
#
# MEGATRON_LM_ROOT (env/paths.env) defaults to a shared cache path and is
# bootstrapped automatically -- if it doesn't exist yet, run:
#   sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
# (that runs `uv sync --extra training`; some unit tests additionally need
# `uv sync --extra dev` -- re-run it by hand inside the checkout if needed).
# Some tests need data under /opt/data (see tests/unit_tests/conftest.py) —
# supply it via MEGATRON_TEST_DATA_MOUNT or expect those specific tests to
# skip/fail outside the canonical CI container.
#
# Overridable env vars:
#   MCORE_TEST_PATH     pytest target (default: tests/unit_tests)
#   MCORE_TEST_MARKERS  pytest -m expression (default: "not flaky and not flaky_in_dev")
#
# Usage:
#   sbatch stages/03_distributed_training/02_mcore_testing_suite.slurm
#   MEGATRON_LM_ROOT=/shared/Megatron-LM sbatch \
#     stages/03_distributed_training/02_mcore_testing_suite.slurm   # use an existing checkout
# =============================================================================

set -euo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="03_distributed_training-02_mcore_testing_suite"

if [ ! -d "${MEGATRON_LM_ROOT}" ]; then
  error "MEGATRON_LM_ROOT (${MEGATRON_LM_ROOT}) does not exist. Run:"
  error "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
  error "to clone and set it up automatically, or set MEGATRON_LM_ROOT to an existing checkout."
  record_result "$STAGE" FAIL "MEGATRON_LM_ROOT (${MEGATRON_LM_ROOT}) does not exist"
  exit 1
fi

MCORE_TEST_PATH="${MCORE_TEST_PATH:-tests/unit_tests}"
MCORE_TEST_MARKERS="${MCORE_TEST_MARKERS:-not flaky and not flaky_in_dev}"
MEGATRON_TEST_DATA_MOUNT="${MEGATRON_TEST_DATA_MOUNT:-}"

EXTRA_MOUNTS=""
[ -n "$MEGATRON_TEST_DATA_MOUNT" ] && EXTRA_MOUNTS=",${MEGATRON_TEST_DATA_MOUNT}:/opt/data"

banner "Megatron-Core unit test suite — job ${SLURM_JOB_ID}"
echo " Target:  ${MCORE_TEST_PATH}"
echo " Markers: ${MCORE_TEST_MARKERS}"

LOG_PATH="${LOG_ROOT}/mcore_testing_${SLURM_JOB_ID}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_LM_ROOT}:${MEGATRON_LM_ROOT}${EXTRA_MOUNTS}" \
  bash -c '
    set -euo pipefail
    cd "'"${MEGATRON_LM_ROOT}"'"
    uv run python -m torch.distributed.run --nproc-per-node '"${GPUS_PER_NODE}"' -m pytest -q \
      "'"${MCORE_TEST_PATH}"'" -m "'"${MCORE_TEST_MARKERS}"'"
  ' 2>&1 | tee "$LOG_PATH"
RC=${PIPESTATUS[0]}

if [ "$RC" -ne 0 ]; then
  error "Megatron-Core unit tests failed (exit ${RC}) — see ${LOG_PATH}"
  record_result "$STAGE" FAIL "pytest exited ${RC} — see ${LOG_PATH}"
  exit "$RC"
fi

SUMMARY_LINE=$(grep -E '^[0-9]+ (passed|failed|error)' "$LOG_PATH" | tail -1)
record_result "$STAGE" PASS "${SUMMARY_LINE:-pytest exited 0}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
