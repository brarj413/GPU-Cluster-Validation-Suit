#!/bin/bash
#SBATCH --job-name=val-02-nccl-collectives
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=01:30:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 / TEST 6 — Full NCCL collectives sweep
#
# Beyond all-reduce (test 5), a multi-node training job also leans on
# all_gather (FSDP parameter gather), reduce_scatter (FSDP gradient
# scatter), alltoall (MoE expert routing), broadcast (parameter/checkpoint
# sync), and sendrecv (pipeline-parallel point-to-point) — each exercises
# the fabric differently and a fault isolated to one collective can hide
# from the others. Runs every op in NCCL_OPS across the whole allocation
# and reports pass/fail per op independently.
#
# Usage:
#   sbatch --nodes=<N> stages/02_network/06_nccl_collectives_sweep.slurm
#   NCCL_OPS="allgather,reduce_scatter" sbatch ...   # subset of ops
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-06_nccl_collectives_sweep"
# Op names must match /workspace/microbenchmarks/nccl_tests.sh --op <name>'s
# own vocabulary exactly (confirmed via its usage output): reduce_scatter
# has an underscore, unlike allgather/alltoall/broadcast/sendrecv which don't.
NCCL_OPS="${NCCL_OPS:-allgather,reduce_scatter,alltoall,broadcast,sendrecv}"
NCCL_MIN_SIZE="${NCCL_MIN_SIZE:-8M}"
NCCL_MAX_SIZE="${NCCL_MAX_SIZE:-2G}"

banner "NCCL collectives sweep — job ${SLURM_JOB_ID}"
echo " Ops:            ${NCCL_OPS}"
echo " Message range:  ${NCCL_MIN_SIZE} .. ${NCCL_MAX_SIZE}"

RESULTS_DIR="${LOG_ROOT}/nccl_collectives/run-${SLURM_JOB_ID}"
mkdir -p "${RESULTS_DIR}"

IFS=',' read -ra OPS <<< "$NCCL_OPS"
FAIL_OPS=()
PASS_OPS=()

for op in "${OPS[@]}"; do
  op="${op// /}"
  LOG_PATH="${RESULTS_DIR}/${op}.log"
  banner "NCCL op: ${op}"

  srun \
    --mpi=pmix \
    --container-image="${IB_BENCHMARK_IMAGE}" \
    --container-name="${IB_BENCHMARK_CONTAINER_NAME}" \
    --container-mounts="${CONTAINER_MOUNTS}" \
    --container-workdir=/workspace \
    bash -lc "
      set -euo pipefail
      echo '===== NODE '\$(hostname)' — op ${op} ====='
      /workspace/microbenchmarks/nccl_tests.sh \
        --op ${op} \
        --test-params '-b ${NCCL_MIN_SIZE} -e ${NCCL_MAX_SIZE} -f 2 -g ${GPUS_PER_NODE}'
    " 2>&1 | tee "$LOG_PATH"
  RC=${PIPESTATUS[0]}

  if [ "$RC" -eq 0 ] && ! grep -qi 'error\|fail' "$LOG_PATH"; then
    ok "${op}: PASSED"
    PASS_OPS+=("$op")
  else
    error "${op}: FAILED (exit ${RC}) — see ${LOG_PATH}"
    FAIL_OPS+=("$op")
  fi
done

banner "NCCL collectives sweep summary"
echo "Passed: ${PASS_OPS[*]:-none}"
echo "Failed: ${FAIL_OPS[*]:-none}"

if [ "${#FAIL_OPS[@]}" -gt 0 ]; then
  record_result "$STAGE" FAIL "failed ops: ${FAIL_OPS[*]} — see ${RESULTS_DIR}"
  exit 1
fi

record_result "$STAGE" PASS "all ${#PASS_OPS[@]} ops passed: ${PASS_OPS[*]}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
