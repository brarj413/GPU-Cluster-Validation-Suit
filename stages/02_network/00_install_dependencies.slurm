#!/bin/bash
#SBATCH --job-name=val-02-install-deps
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 — Install missing host dependencies (perftest, infiniband-diags,
# the ibv_devinfo provider, kmod)
#
# OPT-IN remediation script, NOT run automatically by run_all.sh or
# 00_check_dependencies.slurm — those only diagnose and print an install
# hint. Run this explicitly, on every node that's missing the tools, when
# you actually want them installed:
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

PAYLOAD_SCRIPT="${LOG_ROOT}/install_deps_network_payload.sh"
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

# Required for this stage's tests.
install_pkg perftest
install_pkg infiniband-diags
# ibv_devinfo's package name varies by distro/version; try both, ignore
# whichever one doesn't exist on this system.
install_pkg rdma-core
install_pkg libibverbs-utils
# lsmod, used by 07_dynamo_interconnect_check.slurm's kernel-module probe.
install_pkg kmod

echo "[${HOST}] verifying binaries are now on PATH..."
FAIL=0
for bin in ib_write_bw ib_write_lat ibstat ibdev2netdev; do
  if command -v "$bin" >/dev/null 2>&1; then
    echo "[${HOST}]   ${bin}: OK"
  else
    echo "[${HOST}]   ${bin}: STILL MISSING (required)" >&2
    FAIL=1
  fi
done
for bin in ibv_devinfo lsmod; do
  if command -v "$bin" >/dev/null 2>&1; then
    echo "[${HOST}]   ${bin}: OK"
  else
    echo "[${HOST}]   ${bin}: still missing (optional -- neither package name matched on this distro; install by hand if needed)" >&2
  fi
done
exit "$FAIL"
INNEREOF
chmod +x "$PAYLOAD_SCRIPT"

srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 bash -l "$PAYLOAD_SCRIPT"
RC=$?

banner "Install summary"
if [ "$RC" -ne 0 ]; then
  error "A required binary is still missing on at least one node — see output above."
  record_result "$STAGE" FAIL "one or more required binaries still missing — see job log"
  exit 1
fi

ok "Required binaries (ib_write_bw, ib_write_lat, ibstat, ibdev2netdev) confirmed present on every node."
record_result "$STAGE" PASS "required network tools installed and verified on every node"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
