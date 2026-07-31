#!/bin/bash
#SBATCH --job-name=val-02-install-deps
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 — Install missing host dependencies (perftest, infiniband-diags,
# the ibv_devinfo provider, kmod)
#
# Invoked automatically by run_all.sh unless --no-auto-install is passed.
# It can also be submitted explicitly:
#
#   sbatch --nodes=<N> stages/02_network/00_install_dependencies.slurm
#   # then re-run the check:
#   sbatch --nodes=<N> stages/02_network/00_check_dependencies.slurm
#
# Installs each package INDIVIDUALLY (not as one atomic transaction), via the
# node's own package manager (apt/dnf/yum auto-detected), so one package name
# that doesn't exist on your distro/repo doesn't sink the others:
#   - perftest              -> provides ib_write_bw, ib_write_lat (01, 02)
#   - infiniband-diags      -> provides ibstat, ibdev2netdev
#   - rdma-core / libibverbs-utils (both attempted) -> provides ibv_devinfo;
#     the package name varies by distro/version, hence trying both
#   - kmod                  -> provides lsmod, used by 07's GPUDirect RDMA
#     kernel-module probe (without it that probe misreports "not loaded"
#     when it actually means "can't check" -- see 07's own header comment)
#
# Does NOT touch dcgmi (datacenter-gpu-manager) or nvidia-fabricmanager --
# both must match your installed NVIDIA driver's major version, and
# installing the wrong one is a real way to break a working node. Those stay
# print-only guidance from 00_check_dependencies.slurm; install them
# deliberately, by hand, after confirming your driver version.
#
# Idempotent: already-installed packages are a no-op.
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-00_install_dependencies"
banner "Installing network stage host dependencies — job ${SLURM_JOB_ID:-manual}"
echo " Nodes: ${SLURM_JOB_NODELIST:-?}"

mkdir -p "${LOG_ROOT}"
srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 \
  bash -l "${SUITE_ROOT}/common/install_host_dependencies.sh" \
  "ib_write_bw|perftest|yes|InfiniBand bandwidth test" \
  "ib_write_lat|perftest|yes|InfiniBand latency test" \
  "ibstat|infiniband-diags|yes|InfiniBand discovery" \
  "ibdev2netdev|infiniband-diags|yes|RDMA-to-network mapping" \
  "ibv_devinfo|rdma-core,libibverbs-utils,ibverbs-utils|no|RDMA diagnostics" \
  "lsmod|kmod|no|GPUDirect module diagnostics" \
  "python3|python3|yes|Dynamo interconnect validation" \
  "pkill|procps,procps-ng|yes|perftest server cleanup" \
  "timeout|coreutils|yes|bounded network commands" \
  "ip|iproute2,iproute|yes|network-interface discovery"
RC=$?

banner "Install summary"
if [ "$RC" -ne 0 ]; then
  error "A required binary is still missing on at least one node — see output above."
  record_result "$STAGE" FAIL "one or more required binaries still missing — see job log"
  exit 1
fi

ok "All safe required network host tools are present on every node."
record_result "$STAGE" PASS "required network tools installed and verified on every node"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
