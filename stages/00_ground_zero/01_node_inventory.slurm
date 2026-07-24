#!/bin/bash
#SBATCH --job-name=val-00-node-inventory
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory (Slurm cannot expand $SUITE_ROOT in an #SBATCH directive) — run
# `sbatch` from SUITE_ROOT, or override with an absolute --output/--error.

# =============================================================================
# STAGE 00 / TEST 1 — Node inventory
#
# The absolute floor of "ground zero": confirm every allocated node is
# reachable, boots the expected kernel, sees the expected GPU count/model,
# and reports a driver version — all read-only, no CUDA/NCCL involved. Every
# later stage assumes this passes; a node that fails here should be excluded
# (--exclude=<node>) before anything else in this suite is run against it.
#
# Usage:
#   SUITE_ROOT=/path/to/NVIDIA-Validation-Suit sbatch --nodes=<N> \
#     --partition=<partition> stages/00_ground_zero/01_node_inventory.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="00_ground_zero-01_node_inventory"
banner "Node inventory — job ${SLURM_JOB_ID:-manual}"
echo " Nodes:     ${SLURM_NNODES:-?} (expected ${GPUS_PER_NODE} GPUs/node)"
echo " Node list: ${SLURM_JOB_NODELIST:-?}"

REPORT="${LOG_ROOT}/node_inventory_${SLURM_JOB_ID:-manual}.tsv"
mkdir -p "${LOG_ROOT}"
echo -e "node\thostname\tkernel\tos\tdriver_version\tgpu_count\tgpu_model" > "${REPORT}"

srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 bash -lc '
  HOST=$(hostname -s)
  KERNEL=$(uname -r)
  OS=$( (grep -m1 PRETTY_NAME /etc/os-release 2>/dev/null || echo "PRETTY_NAME=unknown") | cut -d= -f2 | tr -d \")
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  [ -z "$DRIVER" ] && DRIVER="MISSING"
  NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
  MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
  [ -z "$MODEL" ] && MODEL="unknown"
  echo -e "${SLURM_NODEID:-?}\t${HOST}\t${KERNEL}\t${OS}\t${DRIVER}\t${NGPU}\t${MODEL}"
' | tee -a "${REPORT}"

banner "Node inventory summary"
column -t -s $'\t' "${REPORT}" || cat "${REPORT}"

# Flag: any node with 0 GPUs, a "MISSING" driver, or a GPU count that doesn't
# match GPUS_PER_NODE.
BAD=$(awk -F'\t' -v want="${GPUS_PER_NODE}" 'NR>1 && ($5=="MISSING" || $6+0==0 || $6+0!=want) {print}' "${REPORT}")

if [ -n "$BAD" ]; then
  error "Nodes with missing driver or unexpected GPU count:"
  echo "$BAD" | column -t -s $'\t'
  record_result "$STAGE" FAIL "nodes with bad inventory: $(echo "$BAD" | wc -l)"
  exit 1
fi

record_result "$STAGE" PASS "${SLURM_NNODES:-1} nodes, all report ${GPUS_PER_NODE} GPUs and a driver version"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
