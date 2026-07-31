#!/bin/bash
#SBATCH --job-name=val-01-gemm-fleet-wide
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 01 / TEST 3 — GEMM health check across every GPU in the allocation
#
# One rank per GPU. Each rank pins itself to its local GPU and measures
# sustained matmul throughput across tf32/fp16/bf16. A GPU that is thermally
# throttled, clock-capped, or sitting on a degraded PCIe link shows up here
# as an outlier long before it shows up as "training got slower".
#
# Usage:
#   SUITE_ROOT=/path/to/NVIDIA-Validation-Suit sbatch --nodes=<N> \
#     stages/01_compute/03_gemm_fleet_wide.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="01_compute-03_gemm_fleet_wide"
LOGDIR="${LOG_ROOT}/gemm"
mkdir -p "${LOGDIR}"
RESULTS="${LOGDIR}/gemm-${SLURM_JOB_ID}.tsv"

banner "GEMM fleet-wide sweep — job ${SLURM_JOB_ID}"
echo " Nodes:     ${SLURM_NNODES} ($(( SLURM_NNODES * GPUS_PER_NODE )) GPUs)"
echo " Node list: ${SLURM_JOB_NODELIST}"
echo " Results:   ${RESULTS}"

srun --ntasks=$(( SLURM_NNODES * GPUS_PER_NODE )) --ntasks-per-node="${GPUS_PER_NODE}" \
  --container-image="${COMPUTE_PREFLIGHT_IMAGE}" \
  --container-name="${COMPUTE_PREFLIGHT_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${SUITE_ROOT}:${SUITE_ROOT}" \
  bash -c "
    export CUDA_VISIBLE_DEVICES=\${SLURM_LOCALID}
    HOST=\$(hostname -s)
    TAG=\"\${HOST}:gpu\${SLURM_LOCALID}\"

    python3 - <<'PY' 2>&1 | sed \"s|^|[\${TAG}] |\"
import os, time, torch

dev = torch.device('cuda:0')
name = torch.cuda.get_device_name(dev)
N, WARMUP, ITERS = 8192, 10, 50
flop = 2.0 * N * N * N

for label, dtype in (('tf32', torch.float32), ('fp16', torch.float16), ('bf16', torch.bfloat16)):
    torch.backends.cuda.matmul.allow_tf32 = (label == 'tf32')
    a = torch.randn(N, N, device=dev, dtype=dtype)
    b = torch.randn(N, N, device=dev, dtype=dtype)
    for _ in range(WARMUP):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        a @ b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tflops = flop * ITERS / dt / 1e12
    print(f'RESULT {label} N={N} {tflops:8.1f} TFLOP/s  {name}')
    del a, b
    torch.cuda.empty_cache()

import subprocess, sys
sys.stdout.flush()
smi = subprocess.run(
    ['nvidia-smi', '-i', os.environ.get('SLURM_LOCALID', '0'),
     '--query-gpu=clocks.current.sm,clocks.max.sm,power.draw,power.limit,'
     'temperature.gpu,clocks_throttle_reasons.active',
     '--format=csv,noheader'],
    capture_output=True, text=True, check=False)
for line in smi.stdout.strip().splitlines():
    print(f'SMI {line}')
PY
  " 2>&1 | tee "${LOGDIR}/raw-${SLURM_JOB_ID}.log"
SRUN_RC=${PIPESTATUS[0]}

if [ "$SRUN_RC" -ne 0 ]; then
  record_result "$STAGE" FAIL "fleet GEMM srun exited ${SRUN_RC} — see ${LOGDIR}/raw-${SLURM_JOB_ID}.log"
  exit "$SRUN_RC"
fi

banner "GEMM summary (bf16)"
grep 'RESULT bf16' "${LOGDIR}/raw-${SLURM_JOB_ID}.log" \
  | sed -E 's/^\[([^]]+)\].*RESULT bf16 [^ ]+ +([0-9.]+) TFLOP.*/\1\t\2/' \
  | sort -k2 -n > "${RESULTS}" || true

if [ -s "${RESULTS}" ]; then
  MEDIAN=$(awk '{print $2}' "${RESULTS}" | sort -n | awk '{v[NR]=$1} END {print v[int(NR/2)+1]}')
  echo "Fleet median: ${MEDIAN} TFLOP/s over $(wc -l < "${RESULTS}") GPUs"
  echo ""
  echo "Slowest 10 GPUs:"
  head -10 "${RESULTS}"
  echo ""
  echo "Outliers (>10% below median):"
  OUTLIER_COUNT_FILE="${LOGDIR}/gemm_outlier_count-${SLURM_JOB_ID}"
  OUTLIERS=$(awk -v m="${MEDIAN}" '
    $2 < 0.9 * m { n++; printf "  %-24s %8.1f TFLOP/s  (%.0f%% of median)\n", $1, $2, 100*$2/m }
    END { if (!n) print "  none"; print n+0 > "'"${OUTLIER_COUNT_FILE}"'" }' "${RESULTS}")
  echo "$OUTLIERS"
  OUTLIER_COUNT=$(cat "${OUTLIER_COUNT_FILE}" 2>/dev/null || echo 0)
  rm -f "${OUTLIER_COUNT_FILE}"
else
  echo "No RESULT lines parsed — check ${LOGDIR}/raw-${SLURM_JOB_ID}.log"
  OUTLIER_COUNT=-1
fi

if [ "${OUTLIER_COUNT}" = "-1" ]; then
  record_result "$STAGE" FAIL "no GEMM results parsed — see ${LOGDIR}/raw-${SLURM_JOB_ID}.log"
  exit 1
elif [ "${OUTLIER_COUNT}" -gt 0 ]; then
  record_result "$STAGE" WARN "${OUTLIER_COUNT} GPU(s) >10% below fleet median — see ${RESULTS}"
else
  record_result "$STAGE" PASS "0 outliers, fleet median ${MEDIAN:-?} TFLOP/s bf16"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
