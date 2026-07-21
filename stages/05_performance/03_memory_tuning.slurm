#!/bin/bash
#SBATCH --job-name=val-05-memory-tuning
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:20:00
#SBATCH --partition=slinky
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 05 / TEST 3 — GPU memory tuning validation
#
# Per the nemo-mbridge-perf-memory-tuning skill: OOM during training is
# often FRAGMENTATION, not insufficient capacity, and the single highest-
# value fix is `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — zero
# throughput cost, fixes most borderline OOM without any model/parallelism
# change. This stage:
#
#   1. Confirms that env var is actually set for the training process
#      (not just exported somewhere and silently unused).
#   2. Runs a short training recipe while sampling nvidia-smi memory.used
#      per GPU at 1Hz (same sampling pattern as
#      01_compute/04_gpu_clock_stability.slurm) to get REAL peak memory,
#      not the theoretical estimator (which explicitly does not include
#      allocator fragmentation, CUDA/NCCL workspace, or CUDA graph buffers).
#   3. Classifies the result: FAIL on an actual CUDA OOM in the logs, WARN
#      if peak memory.used on any GPU exceeds MEM_WARN_PCT of that GPU's
#      total (headroom risk before a real, longer training run), else PASS.
#
# Per the skill's pitfalls: this does NOT bump TP as a memory fix (doubling
# TP costs ~28% throughput on a 70B-class model) — if this stage WARNs or
# FAILs, the first thing to try is confirming expandable_segments is set,
# not resizing parallelism.
#
# Required env vars (no defaults — must be set before sbatch):
#   MEGATRON_BRIDGE_ROOT   Path to a Megatron-Bridge checkout on shared storage.
#   MBRIDGE_RECIPE         Recipe name for run_recipe.py --recipe <name>.
#
# Overridable env vars:
#   MEM_WARN_PCT   Peak memory.used / memory.total ratio that triggers a
#                  WARN verdict (default 0.90 — 90%)
#   MBRIDGE_TRAIN_ITERS  Iterations for the sampled run (default 10)
#
# Usage:
#   MEGATRON_BRIDGE_ROOT=/shared/Megatron-Bridge MBRIDGE_RECIPE=<recipe> \
#     sbatch stages/05_performance/03_memory_tuning.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="05_performance-03_memory_tuning"

if [ -z "${MEGATRON_BRIDGE_ROOT:-}" ]; then
  error "MEGATRON_BRIDGE_ROOT is required (path to a Megatron-Bridge checkout on shared storage)."
  record_result "$STAGE" FAIL "MEGATRON_BRIDGE_ROOT not set"
  exit 1
fi
if [ -z "${MBRIDGE_RECIPE:-}" ]; then
  error "MBRIDGE_RECIPE is required — pick the smallest/fastest recipe your Megatron-Bridge checkout ships."
  record_result "$STAGE" FAIL "MBRIDGE_RECIPE not set"
  exit 1
fi

MEM_WARN_PCT="${MEM_WARN_PCT:-0.90}"
MBRIDGE_TRAIN_ITERS="${MBRIDGE_TRAIN_ITERS:-10}"
WORKDIR="/opt/Megatron-Bridge"
RUNDIR="${LOG_ROOT}/memory_tuning/run-${SLURM_JOB_ID}"
mkdir -p "$RUNDIR"

banner "GPU memory tuning validation — job ${SLURM_JOB_ID}"
echo " expandable_segments check + ${MBRIDGE_TRAIN_ITERS}-iteration sampled run"
echo " WARN threshold: ${MEM_WARN_PCT} of per-GPU memory.total"

TRAIN_LOG="${RUNDIR}/train.log"

# Written to a script file (rather than inlined as a `bash -c "..."` string)
# so the sampler loop's own quoting doesn't have to fight the outer shell's
# escaping — this payload runs inside the container, referencing only
# environment variables exported below, which pyxis/enroot forward through.
export WORKDIR MBRIDGE_RECIPE MBRIDGE_TRAIN_ITERS RUNDIR GPUS_PER_NODE

TRAIN_SCRIPT="${RUNDIR}/train_and_sample.sh"
cat > "$TRAIN_SCRIPT" <<'INNEREOF'
#!/bin/bash
set -euo pipefail
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=0

echo "PYTORCH_CUDA_ALLOC_CONF as seen by the training process: $PYTORCH_CUDA_ALLOC_CONF"

for i in $(seq 0 $((GPUS_PER_NODE - 1))); do
  echo "timestamp,gpu,mem_used_mib,mem_total_mib" > "${RUNDIR}/gpu${i}.csv"
done

# Background per-GPU memory sampler, 1Hz, for the duration of the run.
(
  while true; do
    nvidia-smi --query-gpu=index,timestamp,memory.used,memory.total --format=csv,noheader,nounits \
      | while IFS=',' read -r idx ts used total; do
          idx=$(echo "$idx" | tr -d ' ')
          echo "${ts},${idx},${used},${total}" >> "${RUNDIR}/gpu${idx}.csv"
        done
    sleep 1
  done
) &
SAMPLER_PID=$!
trap 'kill $SAMPLER_PID 2>/dev/null || true' EXIT

cd "$WORKDIR"
uv run python -m torch.distributed.run --nproc_per_node="${GPUS_PER_NODE}" \
  scripts/training/run_recipe.py --recipe "${MBRIDGE_RECIPE}" \
  train.train_iters="${MBRIDGE_TRAIN_ITERS}" \
  checkpoint.save_interval=0
INNEREOF
chmod +x "$TRAIN_SCRIPT"

srun --ntasks=1 --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:${WORKDIR},${RUNDIR}:${RUNDIR}" \
  bash "$TRAIN_SCRIPT" 2>&1 | tee "$TRAIN_LOG"
TRAIN_RC=${PIPESTATUS[0]}

banner "Memory tuning summary"

OOM_HIT=$(grep -ci 'CUDA out of memory\|OutOfMemoryError' "$TRAIN_LOG" || true)
if [ "${OOM_HIT:-0}" -gt 0 ]; then
  error "CUDA OOM detected in training output. Per the skill: try"
  error "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FIRST (fragmentation is the most"
  error "common cause) before resizing parallelism — TP increases cost throughput severely."
  record_result "$STAGE" FAIL "CUDA OOM detected — see ${TRAIN_LOG}"
  exit 1
fi

if [ "$TRAIN_RC" -ne 0 ]; then
  error "Training exited ${TRAIN_RC} for a reason other than OOM — see ${TRAIN_LOG}"
  record_result "$STAGE" FAIL "training exited ${TRAIN_RC} (non-OOM) — see ${TRAIN_LOG}"
  exit 1
fi

REPORT="${RUNDIR}/summary.tsv"
echo -e "gpu\tpeak_used_mib\ttotal_mib\tpeak_pct" > "$REPORT"
WORST_PCT="0"
for csv in "${RUNDIR}"/gpu*.csv; do
  [ -f "$csv" ] || continue
  gpu=$(basename "$csv" .csv)
  read -r peak_used total_mib <<< "$(awk -F',' 'NR>1 {if($3>max)max=$3; total=$4} END{print max+0, total+0}' "$csv")"
  if [ "${total_mib:-0}" -gt 0 ]; then
    pct=$(awk -v u="$peak_used" -v t="$total_mib" 'BEGIN{printf "%.3f", u/t}')
  else
    pct="0"
  fi
  echo -e "${gpu}\t${peak_used:-0}\t${total_mib:-0}\t${pct}" >> "$REPORT"
  if awk -v p="$pct" -v w="$WORST_PCT" 'BEGIN{exit !(p>w)}'; then WORST_PCT="$pct"; fi
done

column -t -s $'\t' "$REPORT" || cat "$REPORT"
echo " Worst per-GPU peak memory utilization: ${WORST_PCT}"

if awk -v p="$WORST_PCT" -v w="$MEM_WARN_PCT" 'BEGIN{exit !(p>=w)}'; then
  warn "Peak memory utilization ${WORST_PCT} >= WARN threshold ${MEM_WARN_PCT} — limited headroom"
  warn "before a real (longer/larger-batch) training run. Confirm expandable_segments is set"
  warn "before considering parallelism changes."
  record_result "$STAGE" WARN "peak mem util ${WORST_PCT} >= ${MEM_WARN_PCT} — see ${REPORT}"
else
  record_result "$STAGE" PASS "peak mem util ${WORST_PCT} < ${MEM_WARN_PCT}, no OOM — see ${REPORT}"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
