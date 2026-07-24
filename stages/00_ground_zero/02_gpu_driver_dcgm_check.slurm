#!/bin/bash
#SBATCH --job-name=val-00-driver-dcgm
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 00 / TEST 2 — Driver version consistency + DCGM diagnostic
#
# Two checks, both read-only:
#   1. Every node in the allocation reports the SAME driver version. A mixed
#      driver fleet is a common, hard-to-debug cause of NCCL/CUDA version
#      mismatches during multi-node training.
#   2. If `dcgmi` is present, run `dcgmi diag -r 1` (the fast Level-1 DCGM
#      diagnostic: basic GPU health, no sustained stress) on every node. This
#      is a per-GPU check — it does NOT validate the NVLink/NVSwitch fabric
#      linking GPUs together (see 03_fabric_manager_check.slurm for that).
#
# Usage:
#   SUITE_ROOT=/path/to/NVIDIA-Validation-Suit sbatch --nodes=<N> \
#     stages/00_ground_zero/02_gpu_driver_dcgm_check.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="00_ground_zero-02_gpu_driver_dcgm_check"
banner "Driver version consistency + DCGM Level-1 diag — job ${SLURM_JOB_ID:-manual}"
echo " Nodes: ${SLURM_JOB_NODELIST:-?}"

REPORT="${LOG_ROOT}/driver_dcgm_${SLURM_JOB_ID:-manual}.tsv"
mkdir -p "${LOG_ROOT}"
echo -e "node\tdriver_version\tdcgm_present\tdcgm_diag_result" > "${REPORT}"

srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 bash -lc '
  HOST=$(hostname -s)
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  [ -z "$DRIVER" ] && DRIVER="MISSING"

  if command -v dcgmi >/dev/null 2>&1; then
    DCGM_PRESENT="yes"
    # -r 1 = Level-1 (quick, non-disruptive): does not run the sustained
    # stress tests that would collide with another job on a shared node.
    if DIAG_OUT=$(timeout 120 dcgmi diag -r 1 2>&1); then
      if echo "$DIAG_OUT" | grep -qi "Fail"; then
        DIAG_RESULT="FAIL"
      else
        DIAG_RESULT="PASS"
      fi
    else
      DIAG_RESULT="ERROR"
    fi
  else
    DCGM_PRESENT="no"
    DIAG_RESULT="skipped"
  fi

  echo -e "${HOST}\t${DRIVER}\t${DCGM_PRESENT}\t${DIAG_RESULT}"
' | tee -a "${REPORT}"

banner "Driver/DCGM summary"
column -t -s $'\t' "${REPORT}" || cat "${REPORT}"

UNIQUE_DRIVERS=$(awk -F'\t' 'NR>1 {print $2}' "${REPORT}" | sort -u | wc -l)
DCGM_FAILS=$(awk -F'\t' 'NR>1 && $4=="FAIL"' "${REPORT}" | wc -l)

FAILED=0
if [ "$UNIQUE_DRIVERS" -gt 1 ]; then
  error "Driver version mismatch across the fleet ($UNIQUE_DRIVERS distinct versions found):"
  awk -F'\t' 'NR>1 {print $1, $2}' "${REPORT}"
  FAILED=1
fi
if [ "$DCGM_FAILS" -gt 0 ]; then
  error "$DCGM_FAILS node(s) failed dcgmi diag -r 1 — see per-node output above."
  FAILED=1
fi

if [ "$FAILED" -eq 1 ]; then
  record_result "$STAGE" FAIL "driver_versions=${UNIQUE_DRIVERS} dcgm_fails=${DCGM_FAILS}"
  exit 1
fi

record_result "$STAGE" PASS "single driver version, 0 DCGM Level-1 failures"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
