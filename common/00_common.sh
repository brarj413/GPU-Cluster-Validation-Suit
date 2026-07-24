#!/bin/bash
# =============================================================================
# common/00_common.sh — shared helpers for every stage in this suite.
#
# Sourced BOTH on the host (by sbatch scripts) and inside containers (by
# srun payloads) — must live on shared storage visible identically from
# login and compute nodes, and must contain no side effects beyond
# variable/function definitions plus sourcing env/*.env.
#
# Every calling script MUST set SUITE_ROOT before sourcing this file:
#   SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
#   source "${SUITE_ROOT}/common/00_common.sh"
#
# NOTE: not `dirname "${BASH_SOURCE[0]}"` — Slurm copies the submitted script
# to an ephemeral spool dir on the compute node before running it, so
# BASH_SOURCE[0] resolves there, not to this suite's real location on shared
# storage. SUITE_ROOT must be passed in explicitly instead.
# =============================================================================

if [ -z "${SUITE_ROOT:-}" ]; then
  echo "FATAL: SUITE_ROOT is not set. Export SUITE_ROOT=/path/to/NVIDIA-Validation-Suit before sourcing common/00_common.sh" >&2
  return 1 2>/dev/null || exit 1
fi

# --- Load env files (order matters: cluster -> containers -> nccl -> paths) -
source "${SUITE_ROOT}/env/cluster.env"
source "${SUITE_ROOT}/env/containers.env"
source "${SUITE_ROOT}/env/nccl.env"
source "${SUITE_ROOT}/env/paths.env"

# --- Logging helpers ----------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

log()   { echo -e "${CYAN}[$(date '+%H:%M:%S')]${NC} $*"; }
ok()    { echo -e "${GREEN}[$(date '+%H:%M:%S')] PASS${NC} $*"; }
warn()  { echo -e "${YELLOW}[$(date '+%H:%M:%S')] WARN${NC} $*"; }
error() { echo -e "${RED}[$(date '+%H:%M:%S')] FAIL${NC} $*"; }

banner() {
  echo ""
  echo "======================================================================"
  echo " $*"
  echo "======================================================================"
}

# --- Binary discovery ---------------------------------------------------------
# /mnt (and any large parallel filesystem mount) is pruned: binaries live in
# the container image, and letting many ranks recursively walk a shared
# filesystem generates a metadata storm against the same fabric these
# benchmarks are measuring. /proc and /sys are pruned as large synthetic
# trees that never contain what we want.
find_bin() {
  local name path
  for name in "$@"; do
    path=$(find / \( -path /mnt -o -path /proc -o -path /sys \) -prune \
             -o -name "$name" -type f -print 2>/dev/null | head -1)
    [ -n "$path" ] && { echo "$path"; return 0; }
  done
  return 1
}

# Largest power of two <= $1 (some collective benchmarks require a
# power-of-two rank count).
pow2_floor() {
  local n=$1 p=1
  while [ $(( p * 2 )) -le "$n" ]; do p=$(( p * 2 )); done
  echo "$p"
}

# --- Known gotcha: RLIMIT_MEMLOCK ---------------------------------------------
# A low RLIMIT_MEMLOCK causes `ibv_create_cq: Cannot allocate memory` crashes
# at large rank counts once RDMA registration needs more pinned memory than
# the limit allows. This is a host/Slurm-level fix (ulimit / Slurm's
# PropagateResourceLimits), not something a test script can fix for itself —
# but every large-scale script in this suite should check and warn loudly
# rather than fail deep into a run with a confusing NCCL/ibverbs error.
check_memlock() {
  local lim
  lim=$(ulimit -l 2>/dev/null || echo unknown)
  if [ "$lim" != "unlimited" ] && [ "$lim" != "unknown" ] && [ "$lim" -lt 1048576 ] 2>/dev/null; then
    warn "RLIMIT_MEMLOCK=${lim}KB on $(hostname) — too low for large-scale RDMA registration."
    warn "This WILL cause 'ibv_create_cq: Cannot allocate memory' crashes at high rank counts."
    warn "Fix at the host/Slurm level (ulimit -l unlimited or PropagateResourceLimits); this"
    warn "script cannot raise it for you. Continuing anyway."
  fi
}

# --- torch.distributed (env://) bootstrap ------------------------------------
# Bootstraps rendezvous over plain TCP using Slurm env vars directly. Prefer
# this over `srun --mpi=pmix` + MPI-launched binaries on clusters where
# OpenMPI is not wired to Slurm's PMIx inside the training container — env://
# sidesteps that dependency entirely.
torch_dist_env() {
  export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)}"
  export MASTER_PORT="${MASTER_PORT:-29500}"
}

# --- GPU-NIC pairing auto-detection ------------------------------------------
# Used by the DOCA GPUNetIO scripts as a DEFAULT for DOCA_GPU_PCI_ADDR when
# it isn't set: finds a GPU on the SAME PCIe NUMA node as the given IB
# device, on a specific node. Echoes the GPU's PCI bus ID in nvidia-smi's own
# format (e.g. 0000:CA:00.0) on success; prints nothing and returns non-zero
# if no NUMA-matched GPU was found. GPU-NIC pairing is a real hardware
# precondition (per the doca-gpunetio-ib-write-bw/lat skills) -- this is a
# best-effort default for the common case, not a substitute for the operator
# confirming the pairing on an unusual topology. Treat an empty result as
# "ask the operator", never silently fall back to an unpaired GPU.
detect_gpu_pci_for_ib_device() {
  local node="$1" ib_device="$2"
  local payload="${LOG_ROOT}/detect_gpu_pairing_$$.sh"
  mkdir -p "${LOG_ROOT}"
  cat > "$payload" <<'INNEREOF'
#!/bin/bash
IB_DEVICE="$1"
IB_NUMA=$(cat "/sys/class/infiniband/${IB_DEVICE}/device/numa_node" 2>/dev/null)
[ -z "$IB_NUMA" ] && exit 1
# Process substitution (not a pipe) so `exit` inside the loop actually exits
# this script -- piping into `while read` runs the loop in a subshell, where
# `exit` only ends that subshell and execution would fall through to the
# unconditional `exit 1` below regardless of whether a match was found.
while read -r busid; do
  busid=$(echo "$busid" | tr -d ' \r')
  bdf=$(echo "$busid" | tr 'A-Z' 'a-z' | grep -oE '[0-9a-f]+:[0-9a-f]+\.[0-9]+$')
  [ -z "$bdf" ] && continue
  sys_path=$(ls -d /sys/bus/pci/devices/*"${bdf}" 2>/dev/null | head -1)
  [ -z "$sys_path" ] && continue
  gpu_numa=$(cat "${sys_path}/numa_node" 2>/dev/null)
  if [ -n "$gpu_numa" ] && [ "$gpu_numa" = "$IB_NUMA" ]; then
    echo "$busid"
    exit 0
  fi
done < <(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null)
exit 1
INNEREOF
  chmod +x "$payload"
  srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" bash -l "$payload" "$ib_device" 2>/dev/null
  local rc=$?
  rm -f "$payload"
  return $rc
}

# --- Stage result tracking ----------------------------------------------------
# Every stage script calls record_result at the end so run_all.sh can gate on
# whether to proceed to the next stage. STATUS must be PASS, FAIL, or WARN.
record_result() {
  local stage="$1" status="$2" detail="${3:-}"
  mkdir -p "${LOG_ROOT}"
  printf '%s\t%s\t%s\t%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$status" "${SLURM_JOB_ID:-manual}" "$detail" \
    > "${LOG_ROOT}/${stage}.status"
  case "$status" in
    PASS) ok   "record_result: ${stage} -> PASS ${detail}" ;;
    WARN) warn "record_result: ${stage} -> WARN ${detail}" ;;
    *)    error "record_result: ${stage} -> ${status} ${detail}" ;;
  esac
}

mkdir -p "${LOG_ROOT}" 2>/dev/null || true
