#!/bin/bash
#SBATCH --job-name=val-00-install-deps
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:15:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 00 — Install missing host dependencies (infiniband-diags, the
# ibv_devinfo provider, kmod)
#
# OPT-IN remediation script, NOT run automatically by run_all.sh or
# 00_check_dependencies.slurm — those only diagnose and print an install
# hint. Run this explicitly, on every node that's missing the tools:
#
#   sbatch --nodes=<N> stages/00_ground_zero/00_install_dependencies.slurm
#   # then re-run the check:
#   sbatch --nodes=<N> stages/00_ground_zero/00_check_dependencies.slurm
#
# Installs each package INDIVIDUALLY (not as one atomic transaction), via the
# node's own package manager (apt/dnf/yum auto-detected), so one package name
# that doesn't exist on your distro/repo doesn't sink the others:
#   - infiniband-diags      -> provides ibstat (used by 04_ib_port_link_check.slurm)
#   - rdma-core / libibverbs-utils (both attempted) -> provides ibv_devinfo;
#     the package name varies by distro/version, hence trying both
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

PAYLOAD_SCRIPT="${LOG_ROOT}/install_deps_ground_zero_payload.sh"
mkdir -p "${LOG_ROOT}"
cat > "$PAYLOAD_SCRIPT" <<'INNEREOF'
#!/bin/bash
set -uo pipefail
HOST=$(hostname -s)

if command -v apt-get >/dev/null 2>&1; then
  PKG_MGR=apt
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq || true
elif command -v dnf >/dev/null 2>&1; then
  PKG_MGR=dnf
elif command -v yum >/dev/null 2>&1; then
  PKG_MGR=yum
else
  echo "[${HOST}] FATAL: no supported package manager (apt-get/dnf/yum) found." >&2
  exit 2
fi
echo "[${HOST}] package manager: ${PKG_MGR}"

# Installs one package at a time so a name that doesn't exist on this
# distro/repo (e.g. libibverbs-utils vs rdma-core) only skips that one
# candidate instead of aborting the whole run.
install_pkg() {
  local pkg="$1"
  echo "[${HOST}] installing: ${pkg}"
  case "$PKG_MGR" in
    apt) apt-get install -y -qq "$pkg" ;;
    dnf) dnf install -y -q "$pkg" ;;
    yum) yum install -y -q "$pkg" ;;
  esac
  if [ $? -eq 0 ]; then
    echo "[${HOST}]   ${pkg}: install OK"
  else
    echo "[${HOST}]   ${pkg}: install failed/not found in repo -- continuing" >&2
  fi
}

install_pkg infiniband-diags
# ibv_devinfo's package name varies by distro/version; try both, ignore
# whichever one doesn't exist on this system.
install_pkg rdma-core
install_pkg libibverbs-utils

echo "[${HOST}] verifying binaries are now on PATH..."
FAIL=0
if command -v ibstat >/dev/null 2>&1; then
  echo "[${HOST}]   ibstat: OK"
else
  echo "[${HOST}]   ibstat: STILL MISSING (required)" >&2
  FAIL=1
fi
if command -v ibv_devinfo >/dev/null 2>&1; then
  echo "[${HOST}]   ibv_devinfo: OK"
else
  echo "[${HOST}]   ibv_devinfo: still missing (optional -- neither package name matched on this distro; install by hand if needed)" >&2
fi
exit "$FAIL"
INNEREOF
chmod +x "$PAYLOAD_SCRIPT"

srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 bash -l "$PAYLOAD_SCRIPT"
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
  error "ibstat is still missing on at least one node."
  record_result "$STAGE" FAIL "ibstat install failed on one or more nodes — see job log"
  exit 1
fi

ok "ibstat confirmed present on every node."
record_result "$STAGE" PASS "ibstat installed and verified on every node (dcgmi/fabricmanager: manual, see log)"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
