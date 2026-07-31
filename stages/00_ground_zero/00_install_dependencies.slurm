#!/bin/bash
#SBATCH --job-name=val-00-install-deps
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 00 — Install missing host dependencies (infiniband-diags, the
# ibv_devinfo provider, kmod)
#
# Invoked automatically by run_all.sh unless --no-auto-install is passed.
# It can also be submitted explicitly on every node that needs repair:
#
#   sbatch --nodes=<N> stages/00_ground_zero/00_install_dependencies.slurm
#   # then re-run the check:
#   sbatch --nodes=<N> stages/00_ground_zero/00_check_dependencies.slurm
#
# Only missing tools are installed. The shared installer supports apt/dnf/yum
# and requires root or passwordless sudo.
#
# Deliberately does NOT install datacenter-gpu-manager (dcgmi) or
# nvidia-fabricmanager here -- both must match your installed NVIDIA driver's
# major version, and NVIDIA ships them from a separate CUDA/DCGM repo that
# isn't configured by default on most base images. Installing the wrong
# version is a real way to break a node that was working fine. This script
# prints the exact commands to run by hand instead of guessing a version.
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="00_ground_zero-00_install_dependencies"
banner "Installing ground-zero host dependencies — job ${SLURM_JOB_ID:-manual}"
echo " Nodes: ${SLURM_JOB_NODELIST:-?}"

mkdir -p "${LOG_ROOT}"
srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 \
  bash -l "${SUITE_ROOT}/common/install_host_dependencies.sh" \
  "ibstat|infiniband-diags|yes|InfiniBand discovery and link validation" \
  "ibv_devinfo|rdma-core,libibverbs-utils,ibverbs-utils|no|RDMA device diagnostics" \
  "timeout|coreutils|yes|bounded hardware commands" \
  "grep|grep|yes|result validation" \
  "ip|iproute2,iproute|yes|bootstrap network-interface discovery" \
  "column|util-linux|no|human-readable reports"
RC=$?

banner "dcgmi / nvidia-fabricmanager — manual install guidance (not run automatically)"
cat <<'EOF'
These are driver-version-sensitive; confirm your driver version first, then
install the matching package by hand on each affected node:

  nvidia-smi --query-gpu=driver_version --format=csv,noheader
  # Debian/Ubuntu (NVIDIA's cuda-keyring repo must already be configured):
  sudo apt-get install -y datacenter-gpu-manager
  sudo apt-get install -y nvidia-fabricmanager-<driver-major-version>
  # RHEL/Rocky (NVIDIA's cuda repo must already be configured):
  sudo dnf install -y datacenter-gpu-manager
  sudo dnf install -y nvidia-fabric-manager-<driver-major-version>
  # Enable the Fabric Manager service afterward:
  sudo systemctl enable --now nvidia-fabricmanager
EOF

banner "Install summary"
if [ "$RC" -ne 0 ]; then
  error "One or more safe required host tools are still missing."
  record_result "$STAGE" FAIL "host dependency installation failed on one or more nodes — see job log"
  exit 1
fi

ok "All safe required host tools are present on every node."
record_result "$STAGE" PASS "safe host dependencies installed/verified (driver-coupled components remain manual)"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
