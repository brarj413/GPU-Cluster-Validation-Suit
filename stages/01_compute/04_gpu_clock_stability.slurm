#!/bin/bash
#SBATCH --job-name=val-01-gpu-clock-stability
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 01 / TEST 4 — GPU clock/thermal stability under SUSTAINED load
#
# 03_gemm_fleet_wide only samples nvidia-smi ONCE, at the end of a ~50-
# iteration (a few seconds) matmul burst — that catches "is this GPU capped
# right now" but not "does this GPU's clock degrade over sustained load".
# This script runs a continuous matmul loop for SUSTAINED_SECONDS wall-clock
# time per GPU, while a background nvidia-smi sampler logs clocks/temp/
# power/throttle-reasons once per second for the whole duration. Afterward
# it flags any GPU whose steady-state clock is a fleet-relative outlier or
# shows a real hardware-level throttle bit — read-only diagnosis, not a
# pass/fail gate on absolute numbers.
#
# Usage:
#   sbatch --nodes=<N> stages/01_compute/04_gpu_clock_stability.slurm
#   SUSTAINED_SECONDS=600 sbatch ...   # longer soak
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="01_compute-04_gpu_clock_stability"
SUSTAINED_SECONDS="${SUSTAINED_SECONDS:-330}"
CLOCK_FLOOR_MHZ="${CLOCK_FLOOR_MHZ:-1200}"
STEADY_POWER_W="${STEADY_POWER_W:-300}"

LOGDIR="${LOG_ROOT}/clock_stability"
RUNDIR="${LOGDIR}/run-${SLURM_JOB_ID}"
mkdir -p "${RUNDIR}"

banner "GPU clock/thermal stability under sustained load — job ${SLURM_JOB_ID}"
echo " Nodes:            ${SLURM_NNODES} ($(( SLURM_NNODES * GPUS_PER_NODE )) GPUs)"
echo " Sustained load:   ${SUSTAINED_SECONDS}s per GPU"
echo " Clock floor flag: ${CLOCK_FLOOR_MHZ} MHz"
echo " Per-GPU CSVs:     ${RUNDIR}/<host>_gpu<N>.csv"

srun --ntasks=$(( SLURM_NNODES * GPUS_PER_NODE )) --ntasks-per-node="${GPUS_PER_NODE}" \
  --container-image="${COMPUTE_PREFLIGHT_IMAGE}" \
  --container-name="${COMPUTE_PREFLIGHT_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${SUITE_ROOT}:${SUITE_ROOT},${RUNDIR}:${RUNDIR}" \
  bash -c "
    export CUDA_VISIBLE_DEVICES=\${SLURM_LOCALID}
    HOST=\$(hostname -s)
    GPU_IDX=\${SLURM_LOCALID}
    TAG=\"\${HOST}:gpu\${GPU_IDX}\"
    CSV=\"${RUNDIR}/\${HOST}_gpu\${GPU_IDX}.csv\"

    echo \"timestamp,clock_sm_mhz,clock_max_sm_mhz,temp_c,power_w,power_limit_w,throttle_reasons\" > \"\${CSV}\"

    (
      END=\$((\$(date +%s) + ${SUSTAINED_SECONDS} + 10))
      while [ \$(date +%s) -lt \"\$END\" ]; do
        nvidia-smi -i \"\${GPU_IDX}\" \
          --query-gpu=timestamp,clocks.current.sm,clocks.max.sm,temperature.gpu,power.draw,power.limit,clocks_throttle_reasons.active \
          --format=csv,noheader >> \"\${CSV}\" 2>/dev/null
        sleep 1
      done
    ) &
    SAMPLER_PID=\$!

    python3 - <<PY 2>&1 | sed \"s|^|[\${TAG}] |\"
import time, torch

dev = torch.device('cuda:0')
name = torch.cuda.get_device_name(dev)
N = 8192
a = torch.randn(N, N, device=dev, dtype=torch.bfloat16)
b = torch.randn(N, N, device=dev, dtype=torch.bfloat16)

end = time.time() + ${SUSTAINED_SECONDS}
iters = 0
flop = 2.0 * N * N * N
t_start = time.time()
while time.time() < end:
    a @ b
    iters += 1
    if iters % 200 == 0:
        torch.cuda.synchronize()
torch.cuda.synchronize()
elapsed = time.time() - t_start
tflops = flop * iters / elapsed / 1e12
print(f'RESULT sustained_bf16 iters={iters} elapsed={elapsed:.1f}s avg_tflops={tflops:.1f} {name}')
PY

    wait \"\${SAMPLER_PID}\" 2>/dev/null || true
  " 2>&1 | tee "${RUNDIR}/raw-${SLURM_JOB_ID}.log"
SRUN_RC=${PIPESTATUS[0]}

if [ "$SRUN_RC" -ne 0 ]; then
  record_result "$STAGE" FAIL "sustained-load srun exited ${SRUN_RC} — see ${RUNDIR}/raw-${SLURM_JOB_ID}.log"
  exit "$SRUN_RC"
fi

# ── Analyze: steady-state (post-ramp-up) clock stats + real throttle bits ───
# Steady state = once power draw first crosses STEADY_POWER_W — the first
# few seconds are CUDA context init / kernel launch, still at idle clock and
# would otherwise look identical to a real fault. SW Power Cap (0x4) alone
# is normal/expected for a GPU pinned near its power limit under sustained
# full load. Only HW Thermal Slowdown (0x40), HW Slowdown (0x8), HW Power
# Brake (0x80), or a steady-state clock far below the fleet's own median
# indicate an actual fault; SW Thermal Slowdown (0x20) is tracked as a
# separate, milder "watch" tier.
banner "Clock stability summary"
REPORT="${RUNDIR}/summary.tsv"

RESULT_FILE="${RUNDIR}/result.txt"
python3 - "${RUNDIR}" "${REPORT}" "${STEADY_POWER_W}" "${RESULT_FILE}" <<'PYEOF'
import csv as csvmod
import glob
import os
import sys

rundir, report_path, steady_w, result_file = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]

HW_MASK = 0x8 | 0x40 | 0x80
SW_THERMAL_BIT = 0x20

rows = []
for csv_path in sorted(glob.glob(os.path.join(rundir, "*.csv"))):
    gpu_name = os.path.basename(csv_path)[:-4]
    in_steady = False
    clocks, maxclk, hw_hits, thermal_hits = [], 0, 0, 0
    with open(csv_path) as f:
        for rec in csvmod.reader(f):
            if not rec or rec[0] == "timestamp":
                continue
            try:
                clk = int(rec[1].strip().replace(" MHz", ""))
                mx = int(rec[2].strip().replace(" MHz", ""))
                pw = float(rec[4].strip().replace(" W", ""))
                reasons = int(rec[6].strip(), 16)
            except (ValueError, IndexError):
                continue
            if not in_steady:
                if pw >= steady_w:
                    in_steady = True
                else:
                    continue
            clocks.append(clk)
            maxclk = max(maxclk, mx)
            if reasons & HW_MASK:
                hw_hits += 1
            if reasons & SW_THERMAL_BIT:
                thermal_hits += 1
    if clocks:
        rows.append((gpu_name, min(clocks), round(sum(clocks) / len(clocks)), maxclk, len(clocks), hw_hits, thermal_hits))
    else:
        rows.append((gpu_name, None, None, None, 0, 0, 0))

with open(report_path, "w") as f:
    f.write("gpu\tsteady_min_mhz\tsteady_mean_mhz\tmax_mhz\tsamples\thw_throttle_hits\tsw_thermal_hits\n")
    for r in rows:
        f.write("\t".join("-" if v is None else str(v) for v in r) + "\n")

print("Per-GPU steady-state clock stats (startup ramp excluded, sorted by min clock, worst first):")
print(f"{'GPU':<32}{'STEADY_MIN_MHZ':>16}{'STEADY_MEAN_MHZ':>17}{'MAX_MHZ':>10}{'SAMPLES':>9}{'HW_HITS':>9}{'SW_THERMAL_HITS':>17}")
for r in sorted(rows, key=lambda r: (r[1] is None, r[1] if r[1] is not None else 0)):
    gpu, mn, mean, mx, n, hw, thermal = r
    print(f"{gpu:<32}{'-' if mn is None else mn:>16}{'-' if mean is None else mean:>17}{'-' if mx is None else mx:>10}{n:>9}{hw:>9}{thermal:>17}")

means = [r[2] for r in rows if r[2] is not None]
median = sorted(means)[len(means) // 2] if means else None

print()
print("Fleet-relative outliers (steady-state mean clock >15% below fleet median):")
any_critical = False
if median:
    for gpu, mn, mean, mx, n, hw, thermal in rows:
        if mean is not None and mean < 0.85 * median:
            print(f"  {gpu}: steady mean {mean}MHz vs fleet median {median}MHz ({100*mean/median:.0f}%)")
            any_critical = True
    print(f"  (fleet median steady-state clock: {median} MHz)")
else:
    print("  no data parsed")
if not any_critical:
    print("  none")

print()
print("GPUs with real HW-level throttle bits set (HW Slowdown / HW Thermal / HW Power Brake) at any point:")
hw_found = False
for gpu, mn, mean, mx, n, hw, thermal in rows:
    if hw:
        print(f"  {gpu}: {hw} sample(s) with a HW throttle bit set — needs hardware attention regardless of relative comparison")
        hw_found = True
if not hw_found:
    print("  none")

print()
print("GPUs with SW Thermal Slowdown (0x20) at any point, not already listed above (watch, not confirmed critical):")
thermal_found = False
for gpu, mn, mean, mx, n, hw, thermal in rows:
    if thermal and not hw and not (median and mean is not None and mean < 0.85 * median):
        print(f"  {gpu}: {thermal}/{n} sample(s) with SW Thermal Slowdown set — real temperature signal, milder than the categories above")
        thermal_found = True
if not thermal_found:
    print("  none")

print()
if any_critical or hw_found:
    verdict = "CRITICAL"
elif thermal_found:
    verdict = "WATCH"
elif means:
    verdict = "OK"
else:
    verdict = "UNKNOWN"
print(f"RESULT: {verdict}")
print(f"Full per-GPU CSVs (1Hz time series): {rundir}/")
with open(result_file, "w") as f:
    f.write(verdict + "\n")
PYEOF

RESULT_WORD=$(cat "${RESULT_FILE}" 2>/dev/null || echo UNKNOWN)

case "$RESULT_WORD" in
  CRITICAL) record_result "$STAGE" FAIL "clock/thermal fault detected — see ${REPORT}"; EXIT_CODE=1 ;;
  WATCH)    record_result "$STAGE" WARN "SW thermal signal on some GPUs — see ${REPORT}"; EXIT_CODE=0 ;;
  OK)       record_result "$STAGE" PASS "all GPUs stable under sustained load"; EXIT_CODE=0 ;;
  *)        record_result "$STAGE" FAIL "could not classify result — see ${REPORT}"; EXIT_CODE=1 ;;
esac

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
exit "$EXIT_CODE"
