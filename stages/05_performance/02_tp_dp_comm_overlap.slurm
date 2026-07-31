#!/bin/bash
#SBATCH --job-name=val-05-comm-overlap
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --partition=slinky
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 05 / TEST 2 — TP/DP communication overlap validation
#
# Per the nemo-mbridge-perf-tp-dp-comm-overlap skill: TP comm overlap
# (`tp_comm_overlap=True`) silently disables itself if `sequence_parallel`
# is False or Transformer Engine is unavailable — a wrong/incomplete config
# will NOT error, it will just quietly run unoverlapped. The skill's own
# recommended check is the checked-in overlap unit coverage rather than
# grepping profiler output, since Bridge's CommOverlapConfig gating logic
# (comm_overlap.py) is exactly what those tests exercise:
#   - tp_comm_overlap requires tensor_model_parallel_size >= 2 AND
#     sequence_parallel=True AND Transformer Engine present
#   - PP overlap (overlap_p2p_comm) is only auto-enabled when PP>1 AND VPP>1
#   - DP overlap (overlap_grad_reduce/overlap_param_gather) defaults on
#     whenever data_parallel_size > 1
#
# Pass criteria:
#   `pytest tests/unit_tests/training/test_comm_overlap.py -q` exits zero
#   and reports at least COMM_OVERLAP_MIN_TESTS passed (default 1 because
#   upstream releases can add or remove cases). The optional nemo_run plugin test is run too, when
#   nemo_run is importable in the container, and treated as WARN (not
#   FAIL) if skipped.
#
# MEGATRON_BRIDGE_ROOT (env/paths.env) defaults to a shared cache path and
# is bootstrapped automatically -- if it doesn't exist yet, run:
#   sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
#
# Usage:
#   sbatch stages/05_performance/02_tp_dp_comm_overlap.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="05_performance-02_tp_dp_comm_overlap"

if [ ! -d "${MEGATRON_BRIDGE_ROOT}" ]; then
  error "MEGATRON_BRIDGE_ROOT (${MEGATRON_BRIDGE_ROOT}) does not exist. Run:"
  error "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
  error "to clone and set it up automatically, or set MEGATRON_BRIDGE_ROOT to an existing checkout."
  record_result "$STAGE" FAIL "MEGATRON_BRIDGE_ROOT (${MEGATRON_BRIDGE_ROOT}) does not exist"
  exit 1
fi

WORKDIR="/opt/Megatron-Bridge"
LOG_PATH="${LOG_ROOT}/comm_overlap_${SLURM_JOB_ID}.log"
COMM_OVERLAP_MIN_TESTS="${COMM_OVERLAP_MIN_TESTS:-1}"
mkdir -p "${LOG_ROOT}"

banner "TP/DP communication overlap validation — job ${SLURM_JOB_ID}"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:${WORKDIR}" \
  bash -c "
    set -euo pipefail
    cd ${WORKDIR}
    echo '=== Required overlap unit coverage ==='
    uv run python -m pytest tests/unit_tests/training/test_comm_overlap.py -q

    echo
    echo '=== Optional: nemo_run plugin wiring (skipped cleanly if unavailable) ==='
    uv run python -m pytest tests/unit_tests/recipes/test_run_plugins.py -q || \
      echo 'OPTIONAL_TEST_NONZERO_EXIT'
  " 2>&1 | tee "$LOG_PATH"
SRUN_RC=${PIPESTATUS[0]}

REQUIRED_RESULT=$(grep -E '(^|[[:space:]])[0-9]+ passed' "$LOG_PATH" | head -1)
REQUIRED_COUNT=$(echo "$REQUIRED_RESULT" | grep -oE '[0-9]+ passed' | grep -oE '[0-9]+' | head -1)
OPTIONAL_NONZERO=$(grep -c 'OPTIONAL_TEST_NONZERO_EXIT' "$LOG_PATH" || true)

banner "Comm overlap validation summary"
echo " Required suite result: ${REQUIRED_RESULT:-not found}"
echo " Optional plugin test:  $([ "${OPTIONAL_NONZERO:-0}" -gt 0 ] && echo 'non-zero exit or skipped' || echo 'ran cleanly')"

if [ "$SRUN_RC" -ne 0 ] || [ -z "$REQUIRED_COUNT" ] ||
   [ "$REQUIRED_COUNT" -lt "$COMM_OVERLAP_MIN_TESTS" ]; then
  error "Required test command exited ${SRUN_RC}; expected at least ${COMM_OVERLAP_MIN_TESTS} passed, got: '${REQUIRED_RESULT:-none}'"
  error "This means the TP/PP/DP overlap gating logic (comm_overlap.py) is not verified —"
  error "a config that silently falls back to unoverlapped communication would not be caught."
  record_result "$STAGE" FAIL "required comm-overlap tests failed or count was below ${COMM_OVERLAP_MIN_TESTS} — see ${LOG_PATH}"
  exit 1
fi

if [ "${OPTIONAL_NONZERO:-0}" -gt 0 ]; then
  record_result "$STAGE" WARN "required suite passed (${REQUIRED_RESULT}); optional plugin test skipped/failed — see ${LOG_PATH}"
else
  record_result "$STAGE" PASS "required suite passed (${REQUIRED_RESULT}); optional plugin test ran clean"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
