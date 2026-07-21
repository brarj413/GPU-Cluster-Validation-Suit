#!/bin/bash
#SBATCH --job-name=val-02-nccl-allreduce
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 / TEST 5 — NCCL all-reduce bandwidth sweep over IB
#
# Runs nccl-tests' all_reduce_perf (via the HPC Benchmarks container's
# nccl_tests.sh wrapper) across the whole allocation, sweeping message sizes
# from NCCL_MIN_SIZE to NCCL_MAX_SIZE. This is the collective most training
# jobs are bottlenecked on (gradient all-reduce in DP/FSDP), so its
# measured busbw is the most directly actionable number in this suite.
#
# NOTE: this uses `srun --mpi=pmix`, which requires OpenMPI wired to Slurm's
# PMIx inside the container image. If your container does NOT have that
# (confirm: OMPI_COMM_WORLD_RANK/SIZE not populated even with --mpi=pmix),
# switch to a torch.distributed env:// launcher instead — see
# common/00_common.sh's torch_dist_env() and 01_compute/01_gpu_connectivity.slurm
# for that pattern.
#
# Usage:
#   sbatch --nodes=<N> stages/02_network/05_nccl_allreduce.slurm
# =============================================================================

set -euo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-05_nccl_allreduce"
NCCL_MIN_SIZE="${NCCL_MIN_SIZE:-512M}"
NCCL_MAX_SIZE="${NCCL_MAX_SIZE:-16G}"
NCCL_BUSBW_THRESHOLD_GBPS="${NCCL_BUSBW_THRESHOLD_GBPS:-0}"  # 0 = report only, no gate

banner "NCCL all-reduce sweep — job ${SLURM_JOB_ID}"
echo "Nodes:"
scontrol show hostnames "$SLURM_JOB_NODELIST"
echo " Message range: ${NCCL_MIN_SIZE} .. ${NCCL_MAX_SIZE}"

LOG_PATH="${LOG_ROOT}/nccl_allreduce_${SLURM_JOB_ID}.log"
mkdir -p "${LOG_ROOT}"

set +e
srun \
  --mpi=pmix \
  --container-image="${IB_BENCHMARK_IMAGE}" \
  --container-name="${IB_BENCHMARK_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  --container-workdir=/workspace \
  bash -lc '
    set -euo pipefail
    echo "===== NODE $(hostname) ====="
    /workspace/microbenchmarks/nccl_tests.sh \
      --op allreduce \
      --test-params "-b '"${NCCL_MIN_SIZE}"' -e '"${NCCL_MAX_SIZE}"' -f 2 -g '"${GPUS_PER_NODE}"'"
  ' 2>&1 | tee "$LOG_PATH"
RC=${PIPESTATUS[0]}
set -e

if [ "$RC" -ne 0 ]; then
  record_result "$STAGE" FAIL "nccl_tests.sh exited ${RC} — see ${LOG_PATH}"
  exit "$RC"
fi

# Busbw is the last "avg bus bandwidth" style column nccl-tests prints per
# message size; take the largest-message-size line as the headline number.
PEAK_BUSBW=$(grep -E '^\s*[0-9]+' "$LOG_PATH" | tail -1 | awk '{print $(NF-1)}')

if [ -n "${PEAK_BUSBW:-}" ] && [ "$NCCL_BUSBW_THRESHOLD_GBPS" != "0" ] \
  && ! awk -v bw="$PEAK_BUSBW" -v t="$NCCL_BUSBW_THRESHOLD_GBPS" 'BEGIN{exit !(bw>=t)}'; then
  record_result "$STAGE" FAIL "peak busbw ${PEAK_BUSBW} GB/s below threshold ${NCCL_BUSBW_THRESHOLD_GBPS} GB/s"
  exit 1
fi

record_result "$STAGE" PASS "peak busbw ${PEAK_BUSBW:-unknown} GB/s — see ${LOG_PATH}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
